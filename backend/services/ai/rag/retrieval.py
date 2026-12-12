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
import math
import re
import uuid
from dataclasses import dataclass, field

from sqlalchemy import text

logger = logging.getLogger("app.ai.rag.retrieval")

# Reciprocal Rank Fusion constant (standard k=60): dampens the influence of
# the top single hits so both rankings contribute meaningfully.
_RRF_K = 60
# Inventory pagination is bounded in SQL: a huge workspace can never turn a
# tool call into an unbounded table read.
MAX_INVENTORY_PAGE_SIZE = 200

_RERANK_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class RetrievalScope:
    """Tenant/workspace/document scope for one retrieval request."""

    organization_id: uuid.UUID
    workspace_id: uuid.UUID | None = None
    document_ids: tuple[uuid.UUID, ...] | None = None


@dataclass(frozen=True)
class RetrievalFilters:
    """Deterministic metadata filters applied inside the retrieval SQL."""

    media_types: tuple[str, ...] = ()
    source_engines: tuple[str, ...] = ()
    chunk_types: tuple[str, ...] = ()
    min_chunk_chars: int = 0


@dataclass(frozen=True)
class ScorePolicy:
    """How the two rankings are combined.

    ``rrf`` fuses vector and lexical rankings by reciprocal rank. Reranking
    is a local, bounded second pass over the fused candidates and is off
    unless a measured recall/nDCG improvement justifies its latency.
    """

    fusion: str = "rrf"
    rrf_k: int = _RRF_K
    rerank: bool = False
    rerank_top_n: int = 20
    rerank_weight: float = 0.25


@dataclass(frozen=True)
class RetrievalRequest:
    """One retrieval operation, independent of its caller path."""

    scope: RetrievalScope
    query: str
    query_embedding: tuple[float, ...]
    filters: RetrievalFilters = field(default_factory=RetrievalFilters)
    top_k: int = 10
    per_doc: int = 4
    max_distance: float = 0.85
    score_policy: ScorePolicy = field(default_factory=ScorePolicy)


@dataclass(frozen=True)
class RetrievedEvidence:
    """The signal-level evidence record for one retrieved chunk."""

    chunk_id: str
    vector_distance: float | None
    text_score: float | None
    rrf_score: float | None
    metadata: dict


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    version_id: str
    document_name: str
    content: str
    # Real vector distance when the chunk was surfaced by the vector ranking;
    # None for a keyword-only hit (never a fabricated neutral value).
    distance: float | None
    pages: list[int]
    source_engine: str | None = None
    # Hybrid retrieval: lexical match strength when the chunk was surfaced by
    # keyword search (None = vector-only match).
    text_score: float | None = None
    # Fused rank score (RRF by default).
    rrf_score: float | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def vector_distance(self) -> float | None:
        return self.distance

    def to_evidence(self) -> RetrievedEvidence:
        return RetrievedEvidence(
            chunk_id=self.chunk_id,
            vector_distance=self.distance,
            text_score=self.text_score,
            rrf_score=self.rrf_score,
            metadata=dict(self.metadata or {}),
        )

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


def _tokens(value: str) -> set[str]:
    return set(_RERANK_TOKEN_RE.findall((value or "").lower()))


def lexical_overlap(query: str, text: str) -> float:
    """Bounded, deterministic query/chunk overlap used by the local reranker.

    IDF-free and O(tokens): no model call, no network, no unbounded work.
    """
    query_tokens = _tokens(query)
    if not query_tokens:
        return 0.0
    chunk_tokens = _tokens(text)
    if not chunk_tokens:
        return 0.0
    overlap = len(query_tokens & chunk_tokens)
    return overlap / math.sqrt(len(chunk_tokens))


def rerank_chunks(
    chunks: list[RetrievedChunk],
    *,
    query: str,
    top_n: int,
    weight: float,
) -> list[RetrievedChunk]:
    """Rerank at most ``top_n`` fused candidates with local lexical overlap.

    The rest of the list keeps its fused order. This is intentionally a
    bounded local reranker: adding another general LLM call would cost more
    latency than the measured gain is worth.
    """
    if not chunks or top_n <= 0:
        return chunks
    bounded_n = min(int(top_n), len(chunks))
    head = chunks[:bounded_n]
    tail = chunks[bounded_n:]
    max_rrf = max((chunk.rrf_score or 0.0) for chunk in head) or 1.0
    max_lexical = max(lexical_overlap(query, chunk.content) for chunk in head) or 1.0
    weight = min(max(float(weight), 0.0), 1.0)

    def score(chunk: RetrievedChunk) -> tuple[float, str]:
        rrf_norm = (chunk.rrf_score or 0.0) / max_rrf
        lexical_norm = lexical_overlap(query, chunk.content) / max_lexical
        return ((1.0 - weight) * rrf_norm + weight * lexical_norm, chunk.chunk_id)

    return sorted(head, key=lambda chunk: (-score(chunk)[0], score(chunk)[1])) + tail


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of relevant ids present in the top-k ranking."""
    if not relevant_ids:
        return 1.0
    return len(set(ranked_ids[: max(0, k)]) & relevant_ids) / len(relevant_ids)


def ndcg_at_k(
    ranked_ids: list[str],
    relevance: dict[str, float],
    k: int,
) -> float:
    """Normalized discounted cumulative gain for a binary/graded ranking."""
    if not relevance:
        return 1.0
    gains = [relevance.get(chunk_id, 0.0) for chunk_id in ranked_ids[: max(0, k)]]
    dcg = sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))
    ideal = sorted(relevance.values(), reverse=True)[: max(0, k)]
    idcg = sum(gain / math.log2(index + 2) for index, gain in enumerate(ideal))
    return (dcg / idcg) if idcg else 0.0


def relevance_improved(
    baseline_ranked: list[str],
    reranked: list[str],
    relevance: dict[str, float],
    *,
    k: int,
    min_gain: float = 0.0,
) -> bool:
    """Gate for enabling a reranker only when measured nDCG improves."""
    return (
        ndcg_at_k(reranked, relevance, k)
        - ndcg_at_k(baseline_ranked, relevance, k)
    ) > min_gain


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
    def _latest_versions_cte(
        document_ids: list[uuid.UUID] | None,
        filters: RetrievalFilters | None = None,
    ) -> str:
        document_filter = "AND d.id = ANY(:document_ids)" if document_ids is not None else ""
        media_filter = (
            "AND dv.\"mediaType\"::text = ANY(CAST(:media_types AS text[]))"
            if filters is not None and filters.media_types else ""
        )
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
                  {media_filter}
                ORDER BY d.id, dv."createdAt" DESC, dv."versionId" DESC
            )
        """

    @staticmethod
    def _latest_versions_params(
        organization_id: uuid.UUID,
        workspace_id: uuid.UUID | None,
        document_ids: list[uuid.UUID] | None,
        filters: RetrievalFilters | None = None,
    ) -> dict:
        params = {
            "org_id": str(organization_id),
            "ws_id": str(workspace_id) if workspace_id else None,
        }
        if document_ids is not None:
            params["document_ids"] = document_ids
        if filters is not None and filters.media_types:
            params["media_types"] = list(filters.media_types)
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

    def list_available_documents_page(
        self,
        *,
        organization_id: uuid.UUID,
        workspace_id: uuid.UUID | None,
        document_ids: list[uuid.UUID] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> dict:
        """One bounded page of the conversation scope's searchable inventory.

        Pagination is executed in SQL (LIMIT/OFFSET) so a large workspace
        cannot force an unbounded inventory read. ``limit`` is clamped to a
        hard maximum; ``None`` keeps the historical unpaginated listing used
        by callers that need the complete set.
        """
        if limit is not None:
            limit = max(1, min(int(limit), MAX_INVENTORY_PAGE_SIZE))
        offset = max(0, int(offset))
        paging = "LIMIT :limit OFFSET :offset" if limit is not None else ""
        latest_cte = self._latest_versions_cte(document_ids)
        params = self._latest_versions_params(organization_id, workspace_id, document_ids)
        params["offset"] = offset
        if limit is not None:
            params["limit"] = limit
        with self.db_session_factory() as db:
            rows = db.execute(text(f"""
                WITH {latest_cte}
                SELECT lv.document_id,
                       lv.document_name,
                       lv.media_type,
                       lv.version_created_at,
                       COUNT(c.chunk_id) AS chunk_count,
                       COUNT(*) OVER () AS total_count,
                       (SELECT c2.content FROM document_chunks c2
                        WHERE c2.version_id = lv.version_id
                        ORDER BY c2.chunk_index, c2.chunk_id LIMIT 1) AS first_chunk
                FROM latest_versions lv
                LEFT JOIN document_chunks c ON c.version_id = lv.version_id
                GROUP BY lv.document_id, lv.document_name, lv.media_type,
                         lv.version_created_at, lv.version_id
                ORDER BY lv.document_name ASC, lv.document_id ASC
                {paging}
            """), params).mappings().all()
            total = int(rows[0]["total_count"]) if rows else None
            if total is None:
                # Empty page beyond the end: one cheap count keeps the
                # inventory header truthful without loading any rows.
                total = int(db.execute(text(f"""
                    WITH {latest_cte}
                    SELECT COUNT(*) FROM latest_versions
                """), {
                    key: value for key, value in params.items()
                    if key not in ("limit", "offset")
                }).scalar() or 0)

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
        return {
            "documents": out,
            "total": int(total or 0),
            "offset": offset,
            "limit": limit,
            "has_more": (offset + len(out)) < int(total or 0),
            "paginated": True,
        }

    def list_available_documents(
        self,
        *,
        organization_id: uuid.UUID,
        workspace_id: uuid.UUID | None,
        document_ids: list[uuid.UUID] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict]:
        """Concise summaries of every document the conversation scope can search.

        Scope mirrors search() exactly: workspace conversations see that
        workspace's documents PLUS org-global ones; global conversations see
        org-global only. Only latest 'available' versions are listed (the
        same versions retrieval can actually search). Optional limit/offset
        bound the SQL query for paginated callers.
        """
        page = self.list_available_documents_page(
            organization_id=organization_id,
            workspace_id=workspace_id,
            document_ids=document_ids,
            limit=limit,
            offset=offset,
        )
        return page["documents"]

    @staticmethod
    def build_request(
        *,
        query_embedding: list[float] | tuple[float, ...],
        organization_id: uuid.UUID,
        workspace_id: uuid.UUID | None,
        top_k: int,
        max_per_doc: int,
        max_distance: float,
        document_ids: list[uuid.UUID] | None = None,
        min_chunk_chars: int = 0,
        keyword_query: str | None = None,
        filters: RetrievalFilters | None = None,
        score_policy: ScorePolicy | None = None,
    ) -> RetrievalRequest:
        """Normalize caller arguments into one retrieval request.

        Every path (pipeline, compound, agent) builds its request here, so
        scope, filters, top-k and score policy cannot drift between them.
        """
        merged_filters = filters or RetrievalFilters()
        if min_chunk_chars and merged_filters.min_chunk_chars != min_chunk_chars:
            merged_filters = RetrievalFilters(
                media_types=merged_filters.media_types,
                source_engines=merged_filters.source_engines,
                chunk_types=merged_filters.chunk_types,
                min_chunk_chars=max(0, int(min_chunk_chars)),
            )
        scope_doc_ids = (
            tuple(document_ids) if document_ids is not None else None
        )
        return RetrievalRequest(
            scope=RetrievalScope(
                organization_id=organization_id,
                workspace_id=workspace_id,
                document_ids=scope_doc_ids,
            ),
            query=(keyword_query or "").strip(),
            query_embedding=tuple(query_embedding),
            filters=merged_filters,
            top_k=top_k,
            per_doc=max_per_doc,
            max_distance=max_distance,
            score_policy=score_policy or ScorePolicy(),
        )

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
        filters: RetrievalFilters | None = None,
        score_policy: ScorePolicy | None = None,
    ) -> RetrievalResult:
        """Hybrid search — the single retrieval implementation for all paths.

        Vector ranking is fused with lexical full-text ranking via RRF when
        ``keyword_query`` is provided. The max_distance gate applies to vector
        matches only — a lexical hit is valid evidence regardless of its
        embedding distance. Signal-level scores (vector distance, lexical
        score, RRF score) are returned per chunk instead of a fabricated
        neutral distance.
        """
        return self.retrieve(self.build_request(
            query_embedding=query_embedding,
            organization_id=organization_id,
            workspace_id=workspace_id,
            top_k=top_k,
            max_per_doc=max_per_doc,
            max_distance=max_distance,
            document_ids=document_ids,
            min_chunk_chars=min_chunk_chars,
            keyword_query=keyword_query,
            filters=filters,
            score_policy=score_policy,
        ))

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        """Execute one normalized retrieval request."""
        scope = request.scope
        organization_id = scope.organization_id
        workspace_id = scope.workspace_id
        document_ids = list(scope.document_ids) if scope.document_ids is not None else None
        filters = request.filters
        keyword_query = request.query
        score_policy = request.score_policy
        top_k = max(1, min(int(request.top_k), 50))
        max_per_doc = max(1, int(request.per_doc))
        max_distance = request.max_distance
        vector_literal = "[" + ",".join(f"{v:.7f}" for v in request.query_embedding) + "]"
        latest_cte = self._latest_versions_cte(document_ids, filters)
        common_params = self._latest_versions_params(
            organization_id, workspace_id, document_ids, filters
        )
        common_params["query_vec"] = vector_literal
        common_params["max_distance"] = max_distance
        common_params["per_doc"] = max_per_doc
        common_params["top_k"] = top_k
        common_params["min_chars"] = max(0, int(filters.min_chunk_chars))
        if filters.source_engines:
            common_params["source_engines"] = list(filters.source_engines)
        if filters.chunk_types:
            common_params["chunk_types"] = list(filters.chunk_types)

        chunk_filters = ""
        if filters.source_engines:
            chunk_filters += (
                "\n                      AND c.source_engine = ANY("
                "CAST(:source_engines AS text[]))"
            )
        if filters.chunk_types:
            chunk_filters += (
                "\n                      AND c.chunk_type = ANY("
                "CAST(:chunk_types AS text[]))"
            )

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
                      AND length(c.content) >= :min_chars{chunk_filters}
                )
                SELECT chunk_id, document_id, version_id, content, metadata_json,
                       source_engine, document_name, distance
                FROM scoped
                WHERE distance <= :max_distance AND doc_rank <= :per_doc
                ORDER BY distance ASC, chunk_id ASC
                LIMIT :top_k
            """), common_params).mappings().all()

            keyword_rows = []
            if keyword_query:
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
                              AND length(c.content) >= :min_chars{chunk_filters}
                        )
                        SELECT chunk_id, document_id, version_id, content, metadata_json,
                               source_engine, document_name, text_score
                        FROM scoped
                        WHERE doc_rank <= :per_doc
                        ORDER BY text_score DESC, chunk_id ASC
                        LIMIT :top_k
                    """), {
                        **common_params,
                        "kw": keyword_query,
                    }).mappings().all()
                except Exception as exc:
                    # Degradation: a missing search_tsv column (migration not
                    # applied yet) must never kill retrieval — fall back to
                    # vector-only and surface the cause.
                    logger.warning("Keyword search unavailable (%s); vector-only", exc)

        rrf_k = max(1, int(score_policy.rrf_k or _RRF_K))
        rrf: dict[str, float] = {}
        by_id: dict[str, tuple[object, bool]] = {}
        text_scores: dict[str, float] = {}
        for rank, row in enumerate(vector_rows):
            cid = str(row["chunk_id"])
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
            by_id[cid] = (row, True)
        for rank, row in enumerate(keyword_rows):
            cid = str(row["chunk_id"])
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
            text_scores[cid] = float(row["text_score"])
            if cid not in by_id:
                by_id[cid] = (row, False)

        if keyword_rows:
            fused_ids = [
                cid for cid, _ in sorted(
                    rrf.items(), key=lambda item: (-item[1], item[0])
                )[:top_k]
            ]
        else:
            fused_ids = [str(row["chunk_id"]) for row in vector_rows][:top_k]

        chunks: list[RetrievedChunk] = []
        for cid in fused_ids:
            row, from_vector = by_id[cid]
            metadata = dict(row["metadata_json"] or {})
            vector_distance = (
                float(row["distance"]) if from_vector and row.get("distance") is not None
                else None
            )
            metadata.update({
                "vector_distance": vector_distance,
                "text_score": text_scores.get(cid),
                "rrf_score": rrf.get(cid),
            })
            chunks.append(RetrievedChunk(
                chunk_id=cid,
                document_id=str(row["document_id"]),
                version_id=str(row["version_id"]),
                document_name=str(row["document_name"] or "unknown"),
                content=row["content"],
                distance=vector_distance,
                pages=[int(p) for p in metadata.get("source_pages", []) if isinstance(p, (int, str))],
                source_engine=row["source_engine"],
                text_score=text_scores.get(cid),
                rrf_score=rrf.get(cid),
                metadata=metadata,
            ))

        if score_policy.rerank and keyword_query:
            chunks = rerank_chunks(
                chunks,
                query=keyword_query,
                top_n=score_policy.rerank_top_n,
                weight=score_policy.rerank_weight,
            )

        logger.info(
            "Retrieval: org=%s workspace=%s top_k=%d → %d chunks "
            "(vector=%d keyword=%d)",
            organization_id, workspace_id, top_k, len(chunks),
            len(vector_rows), len(keyword_rows),
        )
        return RetrievalResult(chunks=chunks)
