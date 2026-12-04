"""Shared-contract model for the document_review_actions table.

The BACKEND owns the canonical model (database/models/review_action.py);
this definition exists only so document_service can INSERT rows after
ingestion. Keep the two shapes identical — the shared database is the
contract between services.
"""

import enum
import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, Index, Integer, String, Text, Enum as SAEnum
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from document_service.models.base import Base


class ReviewActionStatus(str, enum.Enum):
    PENDING = "pending"
    RESOLVED = "resolved"
    DISMISSED = "dismissed"


class DocumentReviewAction(Base):
    __tablename__ = "document_review_actions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    version_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    action_type: Mapped[str] = mapped_column(String(64), nullable=False)
    reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    page_no: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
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


def persist_pending_actions(
    organization_id: str | uuid.UUID | None,
    document_id: str | uuid.UUID,
    version_id: str | uuid.UUID,
    pending_actions: list[dict],
) -> int:
    """Write the router's pending_actions into the persistent review queue.
    Best-effort: failures are logged — review rows must never fail ingestion."""
    if not pending_actions:
        return 0
    if organization_id is None:
        return 0
    from document_service.database import SessionLocal

    rows = []
    for entry in pending_actions:
        reasons = entry.get("reasons")
        reason = (
            "; ".join(str(r) for r in reasons)
            if isinstance(reasons, list) and reasons
            else entry.get("reason")
        )
        rows.append({
            "document_id": uuid.UUID(str(document_id)),
            "version_id": uuid.UUID(str(version_id)),
            "organization_id": uuid.UUID(str(organization_id)),
            "action_type": str(entry.get("action") or "unknown")[:64],
            "reason": (str(reason)[:500] if reason else None),
            "page_no": entry.get("page_no") if isinstance(entry.get("page_no"), int) else None,
            "details": entry,
        })
    try:
        from document_service.models.review import DocumentReviewAction
        with SessionLocal.begin() as session:
            session.add_all([DocumentReviewAction(**row) for row in rows])
        return len(rows)
    except Exception:
        import logging
        logging.getLogger("document-service.review").exception(
            "Failed to persist %d review action(s) for version %s", len(rows), version_id,
        )
        return 0
