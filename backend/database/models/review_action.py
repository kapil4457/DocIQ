"""Persistent human-review queue for ingestion findings.

The ingestion router emits pending_actions (vision review needed, page
classify issues, processor-not-configured, etc.). Previously these lived
only inside the ingestion summary artifact — diagnostics nobody could act
on. This table is the persistent queue: document_service writes rows at
ingestion time; the backend API serves and resolves them.

Shared contract: document_service defines the same table shape (see
document_service/models/review.py) and inserts rows; the backend never
writes except to resolve/dismiss.
"""

import enum
import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, Index, Integer, String, Text, Enum as SAEnum
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from database.models.base_model import Base


class ReviewActionStatus(str, enum.Enum):
    PENDING = "pending"
    RESOLVED = "resolved"
    DISMISSED = "dismissed"


class DocumentReviewAction(Base):
    """One review item for a document version (pending_actions survivor)."""

    __tablename__ = "document_review_actions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    version_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    action_type: Mapped[str] = mapped_column(String(64), nullable=False)
    reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    page_no: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    # pending | resolved | dismissed
    status: Mapped[ReviewActionStatus] = mapped_column(
        SAEnum(ReviewActionStatus, name="review_action_status",
               values_callable=lambda e: [m.value for m in e]),
        default=ReviewActionStatus.PENDING, nullable=False,
    )
    details: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)
    createdAt: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    resolved_by: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)

    __table_args__ = (
        Index("ix_review_actions_org_document", "organization_id", "document_id", "status"),
    )
