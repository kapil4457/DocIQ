"""Transactional outbox rows for document-ready publication.

An outbox row is written in the SAME transaction as the state change it
announces (the document version reaching UPLOADED), so a crash can never
strand a completed upload without its downstream notification. A relay
(``events/outbox.py``) delivers rows at-least-once with bounded retries;
consumers key idempotent effects on ``aggregate_id`` (document_version_id).
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from database.models.base_model import Base

try:
    from sqlalchemy import Uuid as _Uuid

    _UUID_TYPE = _Uuid(as_uuid=True)
except Exception:  # noqa: BLE001
    from sqlalchemy.dialects.postgresql import UUID as _PG_UUID

    _UUID_TYPE = _PG_UUID(as_uuid=True)  # type: ignore[assignment]

OUTBOX_STATUS_PENDING = "pending"
OUTBOX_STATUS_PUBLISHED = "published"
OUTBOX_STATUS_FAILED = "failed"
OUTBOX_STATUS_DEAD = "dead"

EVENT_DOCUMENT_READY = "document_ready"


class OutboxEvent(Base):
    __tablename__ = "outbox_events"
    __table_args__ = (
        Index("ix_outbox_events_pending", "status", "available_at", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(_UUID_TYPE, primary_key=True, default=uuid.uuid4)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, default=EVENT_DOCUMENT_READY)
    # Idempotency key for consumers (the document version id for
    # document-ready events).
    aggregate_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    payload: Mapped[dict] = mapped_column(JSONB, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default=OUTBOX_STATUS_PENDING)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Only an exception TYPE is stored — provider/transport messages can
    # embed URLs, headers or payload fragments and must never persist.
    last_error_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    last_error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now().astimezone()
    )
