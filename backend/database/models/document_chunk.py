"""DocumentChunk model for vector store."""

import os
import uuid
from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import String, Text, ForeignKey, Index, Integer, DateTime
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import Mapped, mapped_column
from database.models.base_model import Base, AuditMixin
from pgvector.sqlalchemy import Vector

# Must match the embedding model in document_service (EMBEDDING_DIMENSIONS /
# the embedding provider's native output). Qwen3-Embedding-8B = 4096.
VECTOR_DIMENSION = int(os.getenv("VECTOR_DIMENSION", "4096"))


class ChunkType(str):
    """Types of document chunks."""
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    HEADER = "header"
    FOOTER = "footer"
    CODE = "code"


class DocumentChunk(Base, AuditMixin):
    """Document chunk model with vector embedding."""

    __tablename__ = "document_chunks"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chunk_id: Mapped[str] = mapped_column(String(64), nullable=False)
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("document_versions.versionId", ondelete="CASCADE"), nullable=False
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    workspace_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_type: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    # Engine that produced this chunk's text: "docling", "nebius_vlm",
    # "text_parser", etc. Written by the document_service ingestion worker.
    source_engine: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    embedding: Mapped[list[float]] = mapped_column(Vector(VECTOR_DIMENSION), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        Index("uq_document_chunks_version_chunk", "version_id", "chunk_id", unique=True),
        Index("ix_document_chunks_tenant", "organization_id", "workspace_id"),
        Index("ix_document_chunks_document_version", "document_id", "version_id"),
        # Latest-version retrieval joins on version_id and orders by
        # chunk_index; inventory's first-chunk lookup uses the same shape.
        Index("ix_document_chunks_version_order", "version_id", "chunk_index", "chunk_id"),
        # Tenant-first composite keeps the retrieval scan inside one
        # workspace scope before the version join.
        Index(
            "ix_document_chunks_scope_version",
            "organization_id", "workspace_id", "version_id",
        ),
        # NOTE: no ANN index here. pgvector caps hnsw/ivfflat at 2000 dims and
        # halfvec at 4000 — the 4096-dim Qwen3 embedding cannot be indexed by
        # any pgvector index type, so vector search uses sequential scans
        # (tenant-scoped, per-version filtered — acceptable at current scale).
        # Scaling past that means dim reduction or a different ANN store.
    )