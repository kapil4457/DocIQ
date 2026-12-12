"""Response-level semantic cache (pgvector-backed).

Contract:
- Tenant scoping is unconditional: every lookup is filtered by
  organization_id + workspace_id in the same SQL as the similarity search.
  There is no code path that can return another tenant's cached answer.
- USER scoping: lookups match rows the SAME USER produced. The sharing
  policy is explicitly per-user — a workspace member's answer never replays
  to another member, so user-specific phrasing, tool results or hybrid turns
  cannot cross users.
- CacheKeyV2 makes the answer's full context part of the key: normalized
  standalone query, document scope, document watermark, conversation-history
  fingerprint, tool-configuration fingerprint and prompt/guardrail/model
  versions. A change in any of them is a miss, so an answer can never replay
  into a context it was not produced for.
- The exact lookup is a separate operation from the semantic lookup: an
  exact hit needs no embedding call at all.
- Staleness is watermark-based: rows carry the scope's available-version
  fingerprint at write time; a changed fingerprint makes the row a miss.
- Only grounded answers are cached (citations validated upstream), and the
  stored citations carry chunk_ids so the downstream citation contract stays
  intact on replay. Orchestrator-side gating additionally refuses to cache
  MCP / SQL-profile / hybrid turns (document-only answers only).

The lookup returns (hit_row, similarity) or (None, None).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from dataclasses import dataclass

from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session

from database.models.document import Document
from database.models.document_version import DocumentVersion
from database.models.semantic_cache import SemanticCache
from services.ai.config import get_ai_config

logger = logging.getLogger("app.ai.rag.semantic_cache")

_WS_RE = re.compile(r"\s+")

# Sharing class for answers that belong to exactly one user. The cache never
# writes a broader class; the field is part of the key so a future sharing
# policy can be added without weakening the current guarantee.
SHARING_USER = "user"

# Version stamps let a prompt/guardrail/model change invalidate every entry
# without an out-of-band migration. Bump the matching constant when the
# corresponding behavior changes.
PROMPT_VERSION = "grounded-answer-v3"
GUARDRAIL_VERSION = "guardrails-v1"
DEFAULT_MODEL_VERSION = "auto"


def normalize_query(query: str) -> str:
    """Deterministic normalization for the exact-match pre-check: collapse
    whitespace, casefold, strip trailing punctuation."""
    value = _WS_RE.sub(" ", query.strip().casefold())
    return value.rstrip("?.!;")


@dataclass(frozen=True)
class CacheKeyV2:
    """Full identity of one cacheable answer context."""

    organization_id: uuid.UUID
    workspace_id: uuid.UUID | None
    user_id: uuid.UUID
    normalized_standalone_query: str
    document_watermark: str
    sharing_class: str = SHARING_USER
    document_scope: str = "all"
    history_fingerprint: str = "none"
    tool_config_fingerprint: str = "none"
    prompt_version: str = PROMPT_VERSION
    guardrail_version: str = GUARDRAIL_VERSION
    model_version: str = DEFAULT_MODEL_VERSION

    def payload(self) -> dict:
        return {
            "organization_id": str(self.organization_id),
            "workspace_id": str(self.workspace_id) if self.workspace_id else None,
            "user_id": str(self.user_id),
            "sharing_class": self.sharing_class,
            "normalized_standalone_query": self.normalized_standalone_query,
            "document_scope": self.document_scope,
            "document_watermark": self.document_watermark,
            "history_fingerprint": self.history_fingerprint,
            "tool_config_fingerprint": self.tool_config_fingerprint,
            "prompt_version": self.prompt_version,
            "guardrail_version": self.guardrail_version,
            "model_version": self.model_version,
        }

    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def build_cache_key(
    *,
    organization_id: uuid.UUID,
    workspace_id: uuid.UUID | None,
    user_id: uuid.UUID,
    query: str,
    document_watermark: str,
    document_scope: str = "all",
    sharing_class: str = SHARING_USER,
    history_fingerprint: str = "none",
    tool_config_fingerprint: str = "none",
    prompt_version: str = PROMPT_VERSION,
    guardrail_version: str = GUARDRAIL_VERSION,
    model_version: str = DEFAULT_MODEL_VERSION,
) -> CacheKeyV2:
    return CacheKeyV2(
        organization_id=organization_id,
        workspace_id=workspace_id,
        user_id=user_id,
        normalized_standalone_query=normalize_query(query),
        document_watermark=document_watermark,
        sharing_class=sharing_class,
        document_scope=document_scope,
        history_fingerprint=history_fingerprint,
        tool_config_fingerprint=tool_config_fingerprint,
        prompt_version=prompt_version,
        guardrail_version=guardrail_version,
        model_version=model_version,
    )


def history_fingerprint_for(history_context=None) -> str:
    """Stable fingerprint of the conversation context an answer was built in.

    The last ten turns and the older-summary are enough to distinguish
    "same question, different conversation context" without hashing the
    whole transcript. Missing context is the explicit ``none`` key.
    """
    if history_context is None:
        return "none"
    turns = list(getattr(history_context, "recent_turns", None) or [])[-10:]
    older_summary = str(getattr(history_context, "older_summary", "") or "")
    payload = {
        "older": older_summary[:2000],
        "turns": [
            {
                "role": str(turn.get("role") or ""),
                "content": str(turn.get("content") or "")[:500],
            }
            for turn in turns
            if isinstance(turn, dict)
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


def tool_config_fingerprint_for(mcp_config=None, *, tool_calling_enabled: bool = True) -> str:
    """Stable fingerprint of the tool surface (no secrets, no headers)."""
    server_names: list[str] = []
    if mcp_config is not None:
        names = getattr(mcp_config, "server_names", None)
        if names is not None:
            server_names = [str(name) for name in names]
        elif isinstance(mcp_config, dict):
            server_names = [str(name) for name in mcp_config.keys()]
    payload = {
        "tool_calling": bool(tool_calling_enabled),
        "servers": sorted(server_names),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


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


def _record_cache_outcome(result: str) -> None:
    try:
        from utils.telemetry import record_cache

        record_cache(result=result)
    except Exception:  # noqa: BLE001 — telemetry never breaks retrieval
        pass


def _cache_enabled() -> bool:
    # Rollout kill switch: disabling cache_v2 stops both reads and writes
    # instantly (rollback to always-compute) without a schema change.
    try:
        from services.feature_flags import FLAG_CACHE, is_enabled

        if not is_enabled(FLAG_CACHE):
            return False
    except Exception:  # noqa: BLE001 — a flag-layer failure must not break retrieval
        pass
    config = get_ai_config()
    return bool(config.semantic_cache_enabled and not config.semantic_cache_bypass)


def lookup_exact(
    db: Session,
    *,
    key: CacheKeyV2,
) -> SemanticCache | None:
    """Exact-context lookup. Performs NO embedding call."""
    if db is None or not _cache_enabled():
        return None
    if key.sharing_class != SHARING_USER:
        return None
    return db.execute(
        select(SemanticCache)
        .where(
            SemanticCache.organization_id == key.organization_id,
            SemanticCache.workspace_id == key.workspace_id,
            SemanticCache.createdBy == key.user_id,
            SemanticCache.sharing_class == key.sharing_class,
            SemanticCache.cache_key == key.fingerprint(),
            SemanticCache.query_text == key.normalized_standalone_query,
            SemanticCache.document_scope == key.document_scope,
            SemanticCache.watermark == key.document_watermark,
        )
        .order_by(SemanticCache.created_at.desc())
        .limit(1)
    ).scalar_one_or_none()


def lookup_semantic(
    db: Session,
    *,
    key: CacheKeyV2,
    query_embedding: list[float],
) -> tuple[SemanticCache | None, float | None]:
    """Cosine-similarity lookup within the exact context fingerprint."""
    if db is None or not query_embedding or not _cache_enabled():
        return None, None
    if key.sharing_class != SHARING_USER:
        return None, None
    config = get_ai_config()
    distance = SemanticCache.embedding.cosine_distance(query_embedding)
    row = db.execute(
        select(SemanticCache, distance.label("distance"))
        .where(
            SemanticCache.organization_id == key.organization_id,
            SemanticCache.workspace_id == key.workspace_id,
            SemanticCache.createdBy == key.user_id,
            SemanticCache.sharing_class == key.sharing_class,
            SemanticCache.document_scope == key.document_scope,
            SemanticCache.watermark == key.document_watermark,
            SemanticCache.history_fingerprint == key.history_fingerprint,
            SemanticCache.tool_config_fingerprint == key.tool_config_fingerprint,
            SemanticCache.prompt_version == key.prompt_version,
            SemanticCache.guardrail_version == key.guardrail_version,
            SemanticCache.model_version == key.model_version,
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


def lookup(
    db: Session,
    *,
    organization_id: uuid.UUID,
    workspace_id: uuid.UUID | None,
    user_id: uuid.UUID,
    query: str,
    query_embedding: list[float],
    document_scope: str = "all",
    history_fingerprint: str = "none",
    tool_config_fingerprint: str = "none",
    model_version: str = DEFAULT_MODEL_VERSION,
) -> tuple[SemanticCache | None, float | None]:
    """Find a cacheable answer for this query within the tenant scope.

    Exact-context match first (hottest path, no vector math), then cosine
    similarity over the embedding — both scoped by watermark, context
    fingerprints and the calling user.
    """
    if not _cache_enabled():
        return None, None
    if db is None:
        return None, None
    watermark = current_watermark(db, organization_id, workspace_id)
    key = build_cache_key(
        organization_id=organization_id,
        workspace_id=workspace_id,
        user_id=user_id,
        query=query,
        document_watermark=watermark,
        document_scope=document_scope,
        history_fingerprint=history_fingerprint,
        tool_config_fingerprint=tool_config_fingerprint,
        model_version=model_version,
    )
    exact = lookup_exact(db, key=key)
    if exact is not None:
        _record_cache_outcome("exact_hit")
        return exact, 1.0
    semantic, score = lookup_semantic(db, key=key, query_embedding=query_embedding)
    _record_cache_outcome("semantic_hit" if semantic is not None else "miss")
    return semantic, score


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
    key: CacheKeyV2 | None = None,
    sharing_class: str = SHARING_USER,
    history_fingerprint: str = "none",
    tool_config_fingerprint: str = "none",
    prompt_version: str = PROMPT_VERSION,
    guardrail_version: str = GUARDRAIL_VERSION,
    model_version: str = DEFAULT_MODEL_VERSION,
) -> SemanticCache | None:
    """Persist a grounded answer for future lookups. Best-effort: a cache
    write failure must never fail the user's turn."""
    if not _cache_enabled():
        return None
    if sharing_class != SHARING_USER:
        # Fail closed: no code path may widen the sharing class.
        return None
    try:
        watermark = (
            key.document_watermark if key is not None
            else current_watermark(db, organization_id, workspace_id)
        )
        if key is None:
            key = build_cache_key(
                organization_id=organization_id,
                workspace_id=workspace_id,
                user_id=user_id,
                query=query,
                document_watermark=watermark,
                document_scope=document_scope,
                sharing_class=sharing_class,
                history_fingerprint=history_fingerprint,
                tool_config_fingerprint=tool_config_fingerprint,
                prompt_version=prompt_version,
                guardrail_version=guardrail_version,
                model_version=model_version,
            )
        entry = SemanticCache(
            organization_id=key.organization_id,
            workspace_id=key.workspace_id,
            query_text=key.normalized_standalone_query,
            embedding=query_embedding,
            response_payload={**payload, "document_scope": key.document_scope},
            watermark=key.document_watermark,
            cache_key=key.fingerprint(),
            sharing_class=key.sharing_class,
            document_scope=key.document_scope,
            history_fingerprint=key.history_fingerprint,
            tool_config_fingerprint=key.tool_config_fingerprint,
            prompt_version=key.prompt_version,
            guardrail_version=key.guardrail_version,
            model_version=key.model_version,
            createdBy=user_id,
            modifiedBy=user_id,
        )
        db.add(entry)
        _prune(db, organization_id, workspace_id, user_id, get_ai_config().semantic_cache_max_entries)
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
