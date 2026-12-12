from enum import Enum
from typing import Optional
import uuid
from datetime import datetime
from sqlalchemy import Enum as SAEnum, ForeignKey, BigInteger, String, Text, DateTime, Index, Integer
from sqlalchemy.dialects.postgresql import  UUID, JSONB
from sqlalchemy.orm import Mapped, mapped_column
from database.models.base_model import AuditMixin, Base

class MediaType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MD = "md"
    PNG = "png"
    HTML = "html"
    CSV = "csv"
    XLSX = "xlsx"
    PPTX = "pptx"

class DocumentVersionStatus(str, Enum):
    PENDING = "pending"
    UPLOADED = "uploaded"
    SECURITY_PENDING = "security_pending"
    SECURITY_RUNNING = "security_running"
    SECURITY_FAILED = "security_failed"
    INGESTING = "ingesting"
    PROCESSING_FAILED = "processing_failed"
    AVAILABLE = "available"
    QUARANTINED = "quarantined"
    ABORTED = "aborted"

class DocumentVersion(Base, AuditMixin):
    __tablename__ = "document_versions"

    versionId: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    documentId: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[DocumentVersionStatus] = mapped_column(
        SAEnum(DocumentVersionStatus, name="document_version_status", values_callable=lambda e: [m.value for m in e]),
        default=DocumentVersionStatus.PENDING,
        nullable=False,
    )
    objectKey: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    uploadId: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    source_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    fileSize: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    mediaType: Mapped[MediaType] = mapped_column(
        SAEnum(MediaType, name="media_type", values_callable=lambda e: [m.value for m in e]),
        nullable=False,
    )
    workspaceId: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="SET NULL"), nullable=True
    )
    hash: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    storage_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    quarantine_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    idempotency_key: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, unique=True, index=True)
    retry_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Ingestion tracking fields
    ingestion_attempt_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    ingestion_worker_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    ingestion_claimed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    ingestion_lease_expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    ingestion_next_retry_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    ingestion_dead_lettered_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    ingested_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    ingestion_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Extraction provenance + usage metrics: engines used, per-call VLM token
    # counts, embedding tokens. Written by the document_service ingestion worker.
    extraction_metrics: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    __table_args__ = (
        Index(
            "ix_document_versions_ingestion_claim",
            "status",
            "ingestion_next_retry_at",
            "ingestion_lease_expires_at",
            postgresql_where=ingested_at.is_(None),
        ),
        # Latest-version resolution: per document, the newest available row.
        # The DISTINCT ON / ORDER BY shape is (documentId, createdAt DESC).
        Index(
            "ix_document_versions_latest_available",
            "documentId", "status", "createdAt",
        ),
        # Scope-wide watermark and inventory: available rows ordered by
        # creation across the organization.
        Index("ix_document_versions_status_created", "status", "createdAt"),
    )
