"""Retrieval service: latest-version resolution + tenant-scoped hybrid search.

Two invariants enforced here:
1. LATEST VERSIONS ONLY — chunks are searched only across the newest
   `available` version of each document. Stale uploads mid-security/ingestion
   are unreachable.
2. TENANT SCOPING — organization filter is unconditional; a workspace
   conversation sees that workspace's documents PLUS org-global documents
   (workspace_id IS NULL). Cross-org leakage is impossible by construction.

Hybrid retrieval: semantic vector search (pgvector cosine distance) fused
with lexical keyword search (Postgres full-text over a generated `search_tsv`
column, GIN-indexed) via Reciprocal Rank Fusion — exact terms (error codes,
clause numbers, product names) that embed poorly now rank, and the union
covers queries where either signal alone fails.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

from sqlalchemy import text

logger = logging.getLogger("app.ai.rag.retrieval")

# Reciprocal Rank Fusion constant (standard k=60): dampens the influence of
# the top single hits so both rankings contribute meaningfully.
_RRF_K = 60


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    version_id: str
    document_name: str
    content: str
    distance: float
    pages: list[int]
    source_engine: str | None = None
    # Hybrid retrieval: lexical match strength when the chunk was surfaced by
    # keyword search (None = vector-only match).
    text_score: float | None = None

    def to_citation(self, source_no: int) -> dict:
        return {
            "source_no": source_no,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "version_id": self.version_id,
            "pages": self.pages,
            "chunk_ids": [self.chunk_id],
            "source_engine": self.source_engine,
        }

    def to_source_block(self, source_no: int) -> str:
        """Numbered source block for the model. The chunk id is part of the
        block: answers reference evidence BY ID, and the id is what the
        answer contract validates — the model can never cite what it was
        not given."""
        pages = f" (pages {', '.join(str(p) for p in self.pages)})" if self.pages else ""
        return (
            f"[{source_no}] (id: {self.chunk_id}) "
            f"{self.document_name}{pages}:\n{self.content}"
        )


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.chunks


class RetrievalService:
    def __init__(self, db_session_factory) -> None:
        """db_session_factory: callable returning a SQLAlchemy session (context-managed by caller)."""
        self.db_session_factory = db_session_factory

    @staticmethod
    def _latest_versions_cte(document_ids: list[uuid.UUID] | None) -> str:
        document_filter = "AND d.id = ANY(:document_ids)" if document_ids is not None else ""
        # Explicit NULL-workspace policy (one choice, implemented everywhere):
        # a GLOBAL conversation (ws_id NULL) sees ORG-GLOBAL documents only;
        # a workspace conversation sees that workspace PLUS org-global. The
        # old `(:ws_id::uuid IS NULL OR ...)` shortcut disabled workspace
        # filtering entirely for global conversations.
        #
        # NOTE: the NULL test must use CAST(:ws_id AS uuid) — SQLAlchemy's
        # text() leaves a bind immediately followed by a `::` cast UNBOUND
        # (raw SQL), which Postgres rejects with a syntax error.
        return f"""
            latest_versions AS (
                SELECT DISTINCT ON (d.id)
                       d.id AS document_id,
                       d.document_name,
                       d."workspaceId" AS workspace_id,
                       dv."versionId" AS version_id,
                       dv."mediaType"::text AS media_type,
                       dv."createdAt" AS version_created_at
                FROM documents d
                JOIN document_versions dv ON dv."documentId" = d.id
                WHERE d."organizationId" = :org_id
                  AND (
                      d."workspaceId" IS NULL
                      OR (CAST(:ws_id AS uuid) IS NOT NULL AND d."workspaceId" = :ws_id)
                  )
                  AND dv.status = 'available'
                  {document_filter}
                ORDER BY d.id, dv."createdAt" DESC, dv."versionId" DESC
            )
        """

    @staticmethod
    def _latest_versions_params(
        organization_id: uuid.UUID,
        workspace_id: uuid.UUID | None,
        document_ids: list[uuid.UUID] | None,
    ) -> dict:
        params = {
            "org_id": str(organization_id),
            "ws_id": str(workspace_id) if workspace_id else None,
        }
        if document_ids is not None:
            params["document_ids"] = document_ids
        return params

    def resolve_latest_available_versions(self, organization_id: uuid.UUID) -> dict[str, str]:
        """document_id -> latest version_id with status='available'."""
        with self.db_session_factory() as db:
            rows = db.execute(text("""
                SELECT DISTINCT ON (dv."documentId")
                       dv."documentId" AS document_id,
                       dv."versionId" AS version_id
                FROM document_versions dv
                WHERE dv."documentId" IN (
                    SELECT d.id FROM documents d
                    WHERE d."organizationId" = :org_id
                )
                  AND dv.status = 'available'
                ORDER BY dv."documentId", dv."createdAt" DESC, dv."versionId" DESC
            """), {"org_id": str(organization_id)}).all()
        return {str(row.document_id): str(row.version_id) for row in rows}

    def list_available_documents(
        self,
        *,
        organization_id: uuid.UUID,
        workspace_id: uuid.UUID | None,
        document_ids: list[uuid.UUID] | None = None,
    ) -> list[dict]:
        """Concise summaries of every document the conversation scope can search.

        Scope mirrors search() exactly: workspace conversations see that
        workspace's documents PLUS org-global ones; global conversations see
        org-global only. Only latest 'available' versions are listed (the
        same versions retrieval can actually search).
        """
        latest_cte = self._latest_versions_cte(document_ids)
        params = self._latest_versions_params(organization_id, workspace_id, document_ids)
        with self.db_session_factory() as db:
            rows = db.execute(text(f"""
                WITH {latest_cte}
                SELECT lv.document_id,
                       lv.document_name,
                       lv.media_type,
                       lv.version_created_at,
                       COUNT(c.chunk_id) AS chunk_count,
                       (SELECT c2.content FROM document_chunks c2
                        WHERE c2.version_id = lv.version_id
                        ORDER BY c2.chunk_index, c2.chunk_id LIMIT 1) AS first_chunk
                FROM latest_versions lv
                LEFT JOIN document_chunks c ON c.version_id = lv.version_id
                GROUP BY lv.document_id, lv.document_name, lv.media_type,
                         lv.version_created_at, lv.version_id
                ORDER BY lv.document_name ASC, lv.document_id ASC
            """), params).mappings().all()

        out: list[dict] = []
        for row in rows:
            first = str(row["first_chunk"] or "").strip()
            if first and first.lower().startswith("figure:"):
                # Figure-caption chunk — skip to the first real content chunk.
                first = ""
            about = first[:220].replace("\n", " ") if first else ""
            out.append({
                "document_id": str(row["document_id"]),
                "document_name": str(row["document_name"] or "unknown"),
                "media_type": str(row["media_type"] or "unknown"),
                "ingested_at": row["version_created_at"].isoformat() if row["version_created_at"] else None,
                "chunk_count": int(row["chunk_count"] or 0),
                "about": about,
            })
        return out

    def search(
        self,
        *,
        query_embedding: list[float],
        organization_id: uuid.UUID,
        workspace_id: uuid.UUID | None,
        top_k: int,
        max_per_doc: int,
        max_distance: float,
        document_ids: list[uuid.UUID] | None = None,
        min_chunk_chars: int = 0,
        keyword_query: str | None = None,
    ) -> RetrievalResult:
        """Hybrid search scoped to latest available versions of eligible documents.

        Vector ranking is fused with lexical full-text ranking via RRF when
        `keyword_query` is provided. The max_distance gate applies to vector
        matches only — a lexical hit is valid evidence regardless of its
        embedding distance.

        min_chunk_chars: noise floor — chunks shorter than this are excluded
        (figure placeholder captions, table-header fragments, page refs embed
        near-identically and otherwise crowd out real content)."""
        top_k = max(1, min(int(top_k), 50))
        max_per_doc = max(1, int(max_per_doc))
        vector_literal = "[" + ",".join(f"{v:.7f}" for v in query_embedding) + "]"
        latest_cte = self._latest_versions_cte(document_ids)
        common_params = self._latest_versions_params(
            organization_id, workspace_id, document_ids
        )
        common_params["query_vec"] = vector_literal
        common_params["max_distance"] = max_distance
        common_params["per_doc"] = max_per_doc
        common_params["top_k"] = top_k
        common_params["min_chars"] = max(0, int(min_chunk_chars))

        with self.db_session_factory() as db:
            vector_rows = db.execute(text(f"""
                WITH {latest_cte},
                scoped AS (
                    SELECT c.chunk_id, c.document_id, c.version_id, c.content,
                           c.metadata_json, c.source_engine,
                           d.document_name,
                           c.embedding <=> CAST(:query_vec AS vector) AS distance,
                           ROW_NUMBER() OVER (
                               PARTITION BY c.document_id
                               ORDER BY c.embedding <=> CAST(:query_vec AS vector),
                                        c.chunk_id
                           ) AS doc_rank
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    JOIN latest_versions lv ON lv.version_id = c.version_id
                    WHERE c.organization_id = :org_id
                      AND (
                          c.workspace_id IS NULL
                          OR (CAST(:ws_id AS uuid) IS NOT NULL AND c.workspace_id = :ws_id)
                      )
                      -- Filter BEFORE ranking: short chunks must not consume
                      -- per-document rank slots that relevant longer chunks
                      -- below them in the ordering would otherwise lose.
                      AND length(c.content) >= :min_chars
                )
                SELECT chunk_id, document_id, version_id, content, metadata_json,
                       source_engine, document_name, distance
                FROM scoped
                WHERE distance <= :max_distance AND doc_rank <= :per_doc
                ORDER BY distance ASC, chunk_id ASC
                LIMIT :top_k
            """), common_params).mappings().all()

            keyword_rows = []
            if keyword_query and keyword_query.strip():
                try:
                    keyword_rows = db.execute(text(f"""
                        WITH {latest_cte},
                        scoped AS (
                            SELECT c.chunk_id, c.document_id, c.version_id, c.content,
                                   c.metadata_json, c.source_engine,
                                   d.document_name,
                                   ts_rank(c.search_tsv,
                                           websearch_to_tsquery('english', :kw)) AS text_score,
                                   ROW_NUMBER() OVER (
                                       PARTITION BY c.document_id
                                       ORDER BY ts_rank(c.search_tsv,
                                                        websearch_to_tsquery('english', :kw)) DESC,
                                                c.chunk_id
                                   ) AS doc_rank
                            FROM document_chunks c
                            JOIN documents d ON d.id = c.document_id
                            JOIN latest_versions lv ON lv.version_id = c.version_id
                            WHERE c.organization_id = :org_id
                              AND (
                                  c.workspace_id IS NULL
                                  OR (CAST(:ws_id AS uuid) IS NOT NULL AND c.workspace_id = :ws_id)
                              )
                              AND c.search_tsv @@ websearch_to_tsquery('english', :kw)
                              AND length(c.content) >= :min_chars
                        )
                        SELECT chunk_id, document_id, version_id, content, metadata_json,
                               source_engine, document_name, text_score
                        FROM scoped
                        WHERE doc_rank <= :per_doc
                        ORDER BY text_score DESC, chunk_id ASC
                        LIMIT :top_k
                    """), {
                        **common_params,
                        "kw": keyword_query.strip(),
                    }).mappings().all()
                except Exception as exc:
                    # Degradation: a missing search_tsv column (migration not
                    # applied yet) must never kill retrieval — fall back to
                    # vector-only and surface the cause.
                    logger.warning("Keyword search unavailable (%s); vector-only", exc)

        # Reciprocal Rank Fusion over the two rankings (both already capped
        # per document). Vector matches keep their distance; keyword-only
        # matches carry a neutral distance (1.0) plus their lexical score.
        if keyword_rows:
            rrf: dict[str, float] = {}
            by_id: dict[str, tuple[object, bool]] = {}
            for rank, row in enumerate(vector_rows):
                cid = str(row["chunk_id"])
                rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (_RRF_K + rank + 1)
                by_id[cid] = (row, True)
            for rank, row in enumerate(keyword_rows):
                cid = str(row["chunk_id"])
                rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (_RRF_K + rank + 1)
                if cid not in by_id:
                    by_id[cid] = (row, False)
            fused_ids = [
                cid for cid, _ in sorted(
                    rrf.items(), key=lambda item: (-item[1], item[0])
                )[:top_k]
            ]
        else:
            fused_ids = [str(row["chunk_id"]) for row in vector_rows]
            by_id = {str(row["chunk_id"]): (row, True) for row in vector_rows}

        chunks: list[RetrievedChunk] = []
        for cid in fused_ids:
            row, from_vector = by_id[cid]
            metadata = row["metadata_json"] or {}
            chunks.append(RetrievedChunk(
                chunk_id=cid,
                document_id=str(row["document_id"]),
                version_id=str(row["version_id"]),
                document_name=str(row["document_name"] or "unknown"),
                content=row["content"],
                distance=float(row["distance"]) if from_vector else 1.0,
                pages=[int(p) for p in metadata.get("source_pages", []) if isinstance(p, (int, str))],
                source_engine=row["source_engine"],
                text_score=(float(row["text_score"]) if not from_vector else None),
            ))
        logger.info(
            "Retrieval: org=%s workspace=%s top_k=%d → %d chunks "
            "(vector=%d keyword=%d)",
            organization_id, workspace_id, top_k, len(chunks),
            len(vector_rows), len(keyword_rows),
        )
        return RetrievalResult(chunks=chunks)
