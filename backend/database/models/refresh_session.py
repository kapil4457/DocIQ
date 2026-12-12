"""Persisted refresh-token sessions.

Only a SHA-256 hash of each refresh token's ``jti`` is stored — the token
itself never touches the database. Rows form rotation families: each use
marks the presented row ROTATED and creates a successor in the same family.
Presenting an already-rotated (reused) token revokes the entire family.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, String
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column

from database.models.base_model import Base

try:
    from sqlalchemy import Uuid as _Uuid

    _UUID_TYPE = _Uuid(as_uuid=True)
except Exception:  # noqa: BLE001 — older SQLAlchemy on some test stacks
    _UUID_TYPE = PG_UUID(as_uuid=True)  # type: ignore[assignment]

REFRESH_STATUS_ACTIVE = "active"
REFRESH_STATUS_ROTATED = "rotated"
REFRESH_STATUS_REVOKED = "revoked"
REFRESH_STATUS_EXPIRED = "expired"


class RefreshSession(Base):
    __tablename__ = "refresh_sessions"
    __table_args__ = (
        Index("ix_refresh_sessions_user_status", "user_id", "status"),
        Index("ix_refresh_sessions_family", "token_family"),
    )

    id: Mapped[uuid.UUID] = mapped_column(_UUID_TYPE, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        _UUID_TYPE, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    token_family: Mapped[str] = mapped_column(String(64), nullable=False)
    # SHA-256 hex of the token jti — the raw jti/token is never persisted.
    jti_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    parent_jti_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default=REFRESH_STATUS_ACTIVE)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now().astimezone()
    )
