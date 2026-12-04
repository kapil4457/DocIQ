"""Cache of on-demand document-version diffs.

Rows are written ONLY when the agent invokes the comparison tool — never
during ingestion (review spec §4). The unique index makes repeated and
concurrent identical comparisons collapse to one stored result.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Index, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from database.models.base_model import Base


class DocumentVersionDiff(Base):
    __tablename__ = "document_version_diffs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    document_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    from_version: Mapped[str] = mapped_column(index=True, nullable=False)
    to_version: Mapped[str] = mapped_column(index=True, nullable=False)
    result: Mapped[dict] = mapped_column(JSONB, nullable=False)
    createdAt: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        UniqueConstraint(
            "organization_id", "document_id", "from_version", "to_version",
            name="uq_version_diff_pair",
        ),
        Index("ix_version_diff_doc", "document_id"),
    )
