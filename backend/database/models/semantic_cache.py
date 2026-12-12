"""SemanticCache model — response-level semantic cache (pgvector).

One row per cached (tenant-scoped) question. Lookup: exact query_text match
first (hottest path), then cosine similarity over the embedding — scoped
unconditionally by organization_id + workspace_id, the same rule as every
other tenant-scoped query in this codebase.

Staleness: rows carry the workspace's `watermark` at write time. The read
path recomputes the current watermark (count + max createdAt of AVAILABLE
versions in the workspace) and treats a mismatch as a miss — document
ingestion/versioning naturally invalidates stale answers without an
out-of-band invalidation message.

NOTE on indexing: like document_chunks, the 4096-dim embedding cannot use a
pgvector ANN index (2000-dim cap) — similarity search is a sequential scan.
Cache tables are small (per-workspace question volume), so this is fast;
no HNSW filtering pitfall applies here.
"""

import os
import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import String, Text, Integer, Index, DateTime, Float
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from database.models.base_model import Base, AuditMixin
from pgvector.sqlalchemy import Vector

# MUST match RAG_EMBEDDING_DIMENSIONS (backend) / VECTOR_DIMENSION (worker).
SEMANTIC_CACHE_DIMENSION = int(os.getenv("RAG_EMBEDDING_DIMENSIONS", "4096"))


class SemanticCache(Base, AuditMixin):
    __tablename__ = "semantic_cache"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    # Workspace-scoped cache: conversations always carry a workspace; rows are
    # never shared across tenants (see the scope-blind-caching lesson).
    workspace_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)
    # Normalized raw query text — exact-match pre-check before the vector path.
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(SEMANTIC_CACHE_DIMENSION), nullable=False)
    # The full answer payload: content, citations (with chunk_ids/version_ids),
    # retrieved source refs, not_found flag — replayed verbatim on a hit.
    response_payload: Mapped[dict] = mapped_column(JSONB, nullable=False)
    # Watermark of the workspace's available documents at cache time.
    watermark: Mapped[str] = mapped_column(String(128), nullable=False)
    # Full cache-key identity (CacheKeyV2): the fingerprint is the exact
    # match key; the individual context columns keep lookups indexable and
    # auditable.
    cache_key: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    sharing_class: Mapped[str] = mapped_column(String(32), nullable=False, default="user")
    document_scope: Mapped[str] = mapped_column(String(128), nullable=False, default="all")
    history_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False, default="none")
    tool_config_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False, default="none")
    prompt_version: Mapped[str] = mapped_column(String(32), nullable=False, default="v1")
    guardrail_version: Mapped[str] = mapped_column(String(32), nullable=False, default="v1")
    model_version: Mapped[str] = mapped_column(String(256), nullable=False, default="auto")
    hit_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    similarity: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        Index("ix_semantic_cache_tenant", "organization_id", "workspace_id"),
        Index("ix_semantic_cache_query", "organization_id", "workspace_id", "query_text"),
        Index(
            "ix_semantic_cache_exact",
            "organization_id", "workspace_id", "createdBy", "cache_key",
        ),
        Index(
            "ix_semantic_cache_context",
            "organization_id", "workspace_id", "createdBy",
            "watermark", "document_scope", "sharing_class",
        ),
    )
