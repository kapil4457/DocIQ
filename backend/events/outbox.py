"""Transactional outbox: enqueue with the business transaction, relay after.

``enqueue_document_ready`` only adds a row (the caller commits it with the
document-version transition). ``deliver_pending`` is the relay: it claims
due rows, publishes through the configured publisher, and records the
outcome per row with bounded exponential backoff. Every failure path rolls
the session back explicitly so one poisoned row can never stall the relay
or the request that triggered it.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from database.models.outbox_event import (
    EVENT_DOCUMENT_READY,
    OUTBOX_STATUS_DEAD,
    OUTBOX_STATUS_PENDING,
    OUTBOX_STATUS_PUBLISHED,
    OutboxEvent,
)
from events.factory import create_event_publisher
from events.publisher import DocumentReadyEvent, EventPublisher

logger = logging.getLogger("app.events.outbox")

_EVENT_FIELDS = (
    "document_version_id",
    "user_id",
    "document_id",
    "organization_id",
    "workspace_id",
    "object_key",
    "file_size",
    "media_type",
    "sha256_hash",
    "published_at",
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def max_attempts() -> int:
    import os

    try:
        return max(1, int(os.getenv("OUTBOX_MAX_ATTEMPTS", "5")))
    except ValueError:
        return 5


def _backoff_seconds(attempts: int) -> float:
    return min(300.0, 5.0 * (2 ** max(0, attempts - 1)))


def enqueue_document_ready(db: Session, event: DocumentReadyEvent) -> OutboxEvent | None:
    """Add the outbox row inside the caller's transaction (no commit here).

    Returns None when the session cannot persist outbox rows (stub sessions
    in unit tests) — callers then fall back to a direct publish.
    """
    if db is None or not hasattr(db, "add"):
        return None
    row = OutboxEvent(
        id=uuid.uuid4(),
        event_type=EVENT_DOCUMENT_READY,
        aggregate_id=str(event.document_version_id),
        payload={field: getattr(event, field) for field in _EVENT_FIELDS},
        status=OUTBOX_STATUS_PENDING,
        attempts=0,
        available_at=_now(),
        created_at=_now(),
    )
    db.add(row)
    return row


def _event_from_row(row: OutboxEvent) -> DocumentReadyEvent:
    payload = row.payload or {}
    return DocumentReadyEvent(
        **{field: payload.get(field) for field in _EVENT_FIELDS}
    )


def _due_rows(db: Session, limit: int) -> list[OutboxEvent]:
    now = _now()
    return (
        db.query(OutboxEvent)
        .filter(
            OutboxEvent.status == OUTBOX_STATUS_PENDING,
            OutboxEvent.available_at <= now,
        )
        .order_by(OutboxEvent.created_at.asc())
        .limit(max(1, int(limit)))
        .all()
    )


def deliver_pending(
    db: Session,
    publisher: EventPublisher | None = None,
    *,
    limit: int = 20,
    max_delivery_attempts: int | None = None,
) -> dict:
    """Relay due outbox rows. Returns per-outcome counts.

    Each row is committed independently: a publish failure increments the
    attempt counter, schedules the next try with backoff (or DEAD once the
    attempt budget is spent), and rolls back explicitly on any DB error so
    the next row starts from a clean session.
    """
    counts = {"published": 0, "failed": 0, "dead": 0, "skipped": 0}
    if db is None or not hasattr(db, "query"):
        return counts
    try:
        rows = _due_rows(db, limit)
    except Exception:  # noqa: BLE001 — relay must report, not crash the caller
        try:
            db.rollback()
        except Exception:  # noqa: BLE001
            logger.warning("Outbox query rollback failed", exc_info=True)
        logger.warning("Outbox due-row query failed", exc_info=True)
        return counts

    try:
        publisher = publisher or create_event_publisher()
    except Exception as exc:  # noqa: BLE001 — config failure keeps rows pending
        logger.warning(
            "Outbox publisher unavailable (%s); rows stay pending",
            type(exc).__name__,
            extra={"extra_data": {"pending": len(rows)}},
        )
        counts["skipped"] = len(rows)
        return counts

    budget = max_delivery_attempts or max_attempts()
    for row in rows:
        event = _event_from_row(row)
        try:
            publisher.publish_document_ready(event)
        except Exception as exc:  # noqa: BLE001 — per-row failure, relay continues
            row.attempts = int(row.attempts or 0) + 1
            row.last_error_type = type(exc).__name__
            row.last_error_detail = None  # messages can embed transport detail
            if row.attempts >= budget:
                row.status = OUTBOX_STATUS_DEAD
                counts["dead"] += 1
            else:
                row.status = OUTBOX_STATUS_PENDING
                row.available_at = _now() + timedelta(seconds=_backoff_seconds(row.attempts))
                counts["failed"] += 1
            try:
                db.commit()
            except Exception:  # noqa: BLE001
                db.rollback()
                logger.warning("Outbox failure-record commit failed", exc_info=True)
            continue
        row.status = OUTBOX_STATUS_PUBLISHED
        row.published_at = _now()
        row.last_error_type = None
        row.last_error_detail = None
        try:
            db.commit()
            counts["published"] += 1
        except Exception:  # noqa: BLE001 — stays pending for the next relay pass
            db.rollback()
            logger.warning("Outbox publish-record commit failed", exc_info=True)
            counts["failed"] += 1
    return counts


def relay_once(db: Session | None = None, **kwargs) -> dict:
    """Convenience relay entrypoint (own session when none is supplied)."""
    if db is not None:
        return deliver_pending(db, **kwargs)
    from database.db_engine import SessionLocal

    own = SessionLocal()
    try:
        return deliver_pending(own, **kwargs)
    finally:
        own.close()


def pending_count(db: Session) -> int:
    if db is None or not hasattr(db, "query"):
        return 0
    try:
        return (
            db.query(OutboxEvent)
            .filter(OutboxEvent.status == OUTBOX_STATUS_PENDING)
            .count()
        )
    except Exception:  # noqa: BLE001
        try:
            db.rollback()
        except Exception as rollback_exc:  # noqa: BLE001
            logger.warning("Outbox count rollback failed: %s", rollback_exc)
        return 0
