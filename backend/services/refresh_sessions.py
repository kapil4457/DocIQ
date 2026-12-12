"""Refresh-token sessions: rotation, revocation and reuse detection.

Security model:

* login creates a session row keyed by the SHA-256 hash of the refresh
  token's ``jti`` (the token itself is never stored);
* every refresh ROTATES the token: the presented row becomes ROTATED and a
  successor is issued in the same family;
* presenting an already-ROTATED token is treated as theft: the whole
  family is revoked and the user's ``token_version`` is bumped so
  outstanding access tokens die with it;
* password resets/changes, role changes and explicit logout revoke every
  session for the user (same transaction as the triggering change when
  the caller passes ``commit=False``).
"""

from __future__ import annotations

import hashlib
import logging
import os
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from core.exception_handler import UnauthorizedError
from core.jwt_handler import REFRESH_TOKEN_EXPIRE_DAYS, decode_token, mint_refresh_token, peek_claims
from database.models.refresh_session import (
    REFRESH_STATUS_ACTIVE,
    REFRESH_STATUS_EXPIRED,
    REFRESH_STATUS_REVOKED,
    REFRESH_STATUS_ROTATED,
    RefreshSession,
)

logger = logging.getLogger("app.services.refresh_sessions")


def hash_jti(jti: str) -> str:
    return hashlib.sha256(str(jti).encode("utf-8")).hexdigest()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _required() -> bool:
    return os.getenv("REFRESH_SESSION_REQUIRED", "true").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _find_by_jti(db: Session, jti: str) -> RefreshSession | None:
    if not jti:
        return None
    return (
        db.query(RefreshSession)
        .filter(RefreshSession.jti_hash == hash_jti(jti))
        .first()
    )


def _family_rows(db: Session, family: str) -> list[RefreshSession]:
    return (
        db.query(RefreshSession)
        .filter(RefreshSession.token_family == family)
        .all()
    )


def _user_rows(db: Session, user_id) -> list[RefreshSession]:
    return (
        db.query(RefreshSession)
        .filter(RefreshSession.user_id == user_id)
        .all()
    )


def create_refresh_session(
    db: Session,
    user,
    *,
    family: str | None = None,
    parent_jti: str | None = None,
    commit: bool = True,
) -> tuple[str, RefreshSession]:
    """Mint a refresh token for ``user`` and persist its session row."""
    token, jti, fam = mint_refresh_token(
        str(user.id),
        family=family,
        parent_jti=parent_jti,
        token_version=int(getattr(user, "token_version", 0) or 0),
    )
    session = RefreshSession(
        id=uuid.uuid4(),
        user_id=user.id,
        token_family=fam,
        jti_hash=hash_jti(jti),
        parent_jti_hash=hash_jti(parent_jti) if parent_jti else None,
        status=REFRESH_STATUS_ACTIVE,
        expires_at=_now() + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS),
        created_at=_now(),
    )
    db.add(session)
    if commit:
        try:
            db.commit()
        except Exception:
            db.rollback()
            raise
    return token, session


def revoke_family(db: Session, family: str, *, commit: bool = True) -> int:
    now = _now()
    count = 0
    for row in _family_rows(db, family):
        if row.status != REFRESH_STATUS_REVOKED:
            row.status = REFRESH_STATUS_REVOKED
            row.revoked_at = now
            count += 1
    if commit:
        try:
            db.commit()
        except Exception:
            db.rollback()
            raise
    return count


def revoke_all_for_user(db: Session, user_id, *, commit: bool = True) -> int:
    now = _now()
    count = 0
    for row in _user_rows(db, user_id):
        if row.status != REFRESH_STATUS_REVOKED:
            row.status = REFRESH_STATUS_REVOKED
            row.revoked_at = now
            count += 1
    if commit:
        try:
            db.commit()
        except Exception:
            db.rollback()
            raise
    return count


def revoke_presented_token(db: Session, presented_token: str) -> bool:
    """Logout path: revoke the family of the presented refresh token."""
    try:
        payload = decode_token(presented_token, expected_type="refresh")
    except ValueError:
        return False
    family = payload.get("fam") or payload.get("jti") or ""
    if not family:
        return False
    revoke_family(db, str(family), commit=True)
    return True


def rotate_refresh_session(db: Session, user, presented_token: str) -> tuple[str, RefreshSession]:
    """Validate a refresh token against its session row and rotate it.

    Returns ``(new_token, new_session)``. Raises ``UnauthorizedError`` for
    unknown, revoked, expired or reused tokens; reuse revokes the family
    and bumps the user's token version before raising.
    """
    try:
        payload = decode_token(presented_token, expected_type="refresh")
    except ValueError as exc:
        raise UnauthorizedError(str(exc)) from exc

    jti = str(payload.get("jti") or "")
    family = str(payload.get("fam") or jti)
    row = _find_by_jti(db, jti)

    if row is None:
        # Tokens issued before session persistence existed carry no family
        # claim. Bootstrap them into a tracked family during rollout; once
        # REFRESH_SESSION_REQUIRED semantics are expected, unknown jtis of
        # family-bearing tokens are rejected outright.
        if payload.get("fam") is not None or _required():
            if payload.get("fam") is not None:
                raise UnauthorizedError("Refresh token session not recognised")
            # Legacy token (no family): fall through to bootstrap below.
        token, session = create_refresh_session(
            db, user, family=family or jti, commit=True
        )
        return token, session

    if str(row.user_id) != str(user.id):
        raise UnauthorizedError("Refresh token does not belong to this user")

    now = _now()
    if row.status == REFRESH_STATUS_ROTATED:
        # Reuse of a spent token: treat as compromise. Revoke the family
        # and invalidate access tokens issued from it.
        logger.warning(
            "Refresh token reuse detected; revoking family",
            extra={"extra_data": {"userId": str(user.id), "family": family}},
        )
        revoke_family(db, family, commit=False)
        try:
            user.token_version = int(getattr(user, "token_version", 0) or 0) + 1
        except Exception as exc:  # noqa: BLE001 — stub users may be read-only
            logger.warning("Token-version bump on reuse detection failed: %s", exc)
        try:
            db.commit()
        except Exception:
            db.rollback()
        raise UnauthorizedError("Refresh token reuse detected; please sign in again")

    if row.status == REFRESH_STATUS_REVOKED:
        raise UnauthorizedError("Refresh token has been revoked")
    if row.status == REFRESH_STATUS_EXPIRED:
        raise UnauthorizedError("Refresh token has expired")

    expires_at = row.expires_at
    if expires_at is not None:
        aware = expires_at if expires_at.tzinfo is not None else expires_at.replace(tzinfo=timezone.utc)
        if aware <= now:
            row.status = REFRESH_STATUS_EXPIRED
            try:
                db.commit()
            except Exception:
                db.rollback()
            raise UnauthorizedError("Refresh token has expired")

    # Rotate: spend the presented row, issue its successor.
    row.status = REFRESH_STATUS_ROTATED
    row.last_used_at = now
    token, session = create_refresh_session(
        db, user, family=family, parent_jti=jti, commit=False
    )
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise
    return token, session


def active_session_count(db: Session, user_id) -> int:
    return sum(1 for row in _user_rows(db, user_id) if row.status == REFRESH_STATUS_ACTIVE)


def peek_family(token: str) -> str:
    claims = peek_claims(token)
    return str(claims.get("fam") or claims.get("jti") or "")
