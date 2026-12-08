"""Response-level semantic cache (pgvector-backed).

Contract:
- Tenant scoping is unconditional: every lookup is filtered by
  organization_id + workspace_id in the same SQL as the similarity search.
  There is no code path that can return another tenant's cached answer.
- USER scoping: lookups match rows the SAME USER produced. The sharing
  policy is explicitly per-user — a workspace member's answer never replays
  to another member, so user-specific phrasing, tool results or hybrid turns
  cannot cross users.
- Staleness is watermark-based: rows carry the workspace's available-version
  fingerprint at write time; a changed fingerprint makes the row a miss.
  New/updated documents therefore invalidate naturally at read time — no
  out-of-band invalidation, and no cache entry can outlive its evidence.
- Only grounded answers are cached (citations validated upstream), and the
  stored citations carry chunk_ids so the downstream citation contract stays
  intact on replay. Orchestrator-side gating additionally refuses to cache
  MCP / SQL-profile / hybrid turns (document-only answers only).

The lookup returns (hit_row, similarity) or (None, None).
"""

from __future__ import annotations

import logging
import re
import uuid

from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session

from database.models.document import Document
from database.models.document_version import DocumentVersion
from database.models.semantic_cache import SemanticCache
from services.ai.config import get_ai_config

logger = logging.getLogger("app.ai.rag.semantic_cache")

_WS_RE = re.compile(r"\s+")


def normalize_query(query: str) -> str:
    """Deterministic normalization for the exact-match pre-check: collapse
    whitespace, casefold, strip trailing punctuation."""
    value = _WS_RE.sub(" ", query.strip().casefold())
    return value.rstrip("?.!;")


def current_watermark(db: Session, organization_id, workspace_id) -> str:
    """Fingerprint of the conversation-scope's available document set: the
    workspace's own versions PLUS org-global documents (workspaceId IS NULL),
    matching the visibility rule the retrieval SQL applies (which scopes on
    the DOCUMENT's workspace/org, not the version's). Any ingestion (new
    version) or deletion in either set changes this string, staling every
    cache row that predates it. Without the org-global arm, a cached answer
    grounded in an org-global document would outlive that document's new
    version."""
    if workspace_id is not None:
        doc_conditions = or_(
            Document.workspaceId == workspace_id,
            Document.workspaceId.is_(None),
        )
    else:
        doc_conditions = Document.workspaceId.is_(None)
    row = db.execute(
        select(
            func.count(DocumentVersion.versionId),
            func.max(DocumentVersion.createdAt),
        )
        .join(Document, Document.id == DocumentVersion.documentId)
        .where(
            Document.organizationId == organization_id,
            doc_conditions,
            DocumentVersion.status == "available",
        )
    ).one()
    count, latest = row[0], row[1]
    return f"{count}:{latest.isoformat() if latest else 'none'}"


def lookup(
    db: Session,
    *,
    organization_id: uuid.UUID,
    workspace_id: uuid.UUID | None,
    user_id: uuid.UUID,
    query: str,
    query_embedding: list[float],
    document_scope: str = "all",
) -> tuple[SemanticCache | None, float | None]:
    """Find a cacheable answer for this query within the tenant scope.

    Exact normalized-text match first (hottest path, no vector math), then
    cosine similarity over the embedding — both scoped by watermark AND by
    the calling user (rows replay only to the user whose turn produced
    them)."""
    config = get_ai_config()
    if not config.semantic_cache_enabled or config.semantic_cache_bypass:
        return None, None

    watermark = current_watermark(db, organization_id, workspace_id)
    normalized = normalize_query(query)

    # 1. Exact text match.
    row = db.execute(
        select(SemanticCache)
        .where(
            SemanticCache.organization_id == organization_id,
            SemanticCache.workspace_id == workspace_id,
            SemanticCache.createdBy == user_id,
            SemanticCache.query_text == normalized,
            SemanticCache.watermark == watermark,
            SemanticCache.response_payload["document_scope"].as_string() == document_scope,
        )
        .order_by(SemanticCache.created_at.desc())
        .limit(1)
    ).scalar_one_or_none()
    if row is not None:
        return row, 1.0

    # 2. Semantic match. The embedding column has no ANN index (4096 dims >
    # pgvector's 2000 cap) — a sequential scan over a small per-workspace
    # cache table, filtered by tenant in the same statement.
    if not query_embedding:
        return None, None
    distance = SemanticCache.embedding.cosine_distance(query_embedding)
    row = db.execute(
        select(SemanticCache, distance.label("distance"))
        .where(
            SemanticCache.organization_id == organization_id,
            SemanticCache.workspace_id == workspace_id,
            SemanticCache.createdBy == user_id,
            SemanticCache.watermark == watermark,
            SemanticCache.response_payload["document_scope"].as_string() == document_scope,
        )
        .order_by(distance.asc())
        .limit(1)
    ).first()
    if row is None:
        return None, None
    candidate, dist = row[0], row[1]
    if dist is None or dist > config.semantic_cache_threshold:
        return None, None
    return candidate, 1.0 - dist


def store(
    db: Session,
    *,
    organization_id: uuid.UUID,
    workspace_id: uuid.UUID | None,
    user_id: uuid.UUID,
    query: str,
    query_embedding: list[float],
    payload: dict,
    document_scope: str = "all",
) -> SemanticCache | None:
    """Persist a grounded answer for future lookups. Best-effort: a cache
    write failure must never fail the user's turn."""
    config = get_ai_config()
    if not config.semantic_cache_enabled or config.semantic_cache_bypass:
        return None
    try:
        watermark = current_watermark(db, organization_id, workspace_id)
        entry = SemanticCache(
            organization_id=organization_id,
            workspace_id=workspace_id,
            query_text=normalize_query(query),
            embedding=query_embedding,
            response_payload={**payload, "document_scope": document_scope},
            watermark=watermark,
            createdBy=user_id,
            modifiedBy=user_id,
        )
        db.add(entry)
        _prune(db, organization_id, workspace_id, user_id, config.semantic_cache_max_entries)
        db.commit()
        return entry
    except Exception as exc:  # noqa: BLE001 — cache writes are best-effort
        logger.warning("Semantic cache store failed (non-fatal): %s", exc)
        db.rollback()
        return None


def record_hit(db: Session, entry: SemanticCache) -> None:
    try:
        entry.hit_count = (entry.hit_count or 0) + 1
        db.commit()
    except Exception:  # noqa: BLE001
        db.rollback()


def _prune(db: Session, organization_id, workspace_id, user_id, max_entries: int) -> None:
    """Keep the newest N entries per tenant+user scope. Best-effort; failures
    are swallowed (the caller wraps the whole store in a try/except)."""
    try:
        subq = (
            select(SemanticCache.id)
            .where(
                SemanticCache.organization_id == organization_id,
                SemanticCache.workspace_id == workspace_id,
                SemanticCache.createdBy == user_id,
            )
            .order_by(SemanticCache.created_at.desc())
            .offset(max_entries)
            .limit(1000)
        )
        stale = db.execute(select(SemanticCache.id).where(SemanticCache.id.in_(subq))).scalars().all()
        if stale:
            db.execute(delete(SemanticCache).where(SemanticCache.id.in_(stale)))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Semantic cache prune failed (non-fatal): %s", exc)


def invalidate_workspace(db: Session, workspace_id: uuid.UUID) -> int:
    """Explicit invalidation (defensive; watermark staleness already covers
    the common case). Returns the number of rows removed."""
    result = db.execute(
        delete(SemanticCache).where(SemanticCache.workspace_id == workspace_id)
    )
    db.commit()
    return result.rowcount or 0
