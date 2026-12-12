"""JWT issuance/verification with issuer, audience and key IDs.

Every new token carries ``iss``, ``aud``, ``kid`` (header), ``iat``/``exp``
and a ``jti``. Verification selects the signing key by ``kid`` from a small
key ring, which is what makes rotation possible without downtime:

* ``JWT_SECRET_KEYS`` — JSON object ``{"kid": "secret", ...}`` (preferred
  during rotation: publish the new kid alongside the old one, flip the
  active kid, retire the old secret once outstanding tokens expire);
* ``JWT_SECRET_KEY`` + ``JWT_KEY_ID`` (default ``v1``) — single-key config;
* ``JWT_PREVIOUS_SECRET_KEYS`` / ``JWT_PREVIOUS_SECRET_KEY`` — older keys
  accepted during a rotation window.

Legacy tokens issued before issuer/audience existed are accepted only when
``JWT_ALLOW_LEGACY_TOKENS`` is true (the default during rollout); set it to
``false`` once every client has re-authenticated. A token that DOES carry
issuer/audience claims must always match the configured values.
"""

from __future__ import annotations

import json
import os
import secrets as _secrets
from datetime import datetime, timedelta, timezone

import jwt

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
JWT_ISSUER = os.getenv("JWT_ISSUER", "docusama")
JWT_AUDIENCE = os.getenv("JWT_AUDIENCE", "docusama-api")
JWT_KEY_ID = os.getenv("JWT_KEY_ID", "v1")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "60"))
REFRESH_TOKEN_EXPIRE_DAYS = int(os.getenv("JWT_REFRESH_TOKEN_EXPIRE_DAYS", "7"))


def _allow_legacy_tokens() -> bool:
    return os.getenv("JWT_ALLOW_LEGACY_TOKENS", "true").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _parse_key_ring(raw: str | None) -> dict[str, str]:
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(k): str(v) for k, v in parsed.items() if v}


def _configured_kid() -> str:
    return os.getenv("JWT_KEY_ID", JWT_KEY_ID) or JWT_KEY_ID


def key_ring() -> dict[str, str]:
    """kid -> secret for every key accepted at verification time."""
    ring = _parse_key_ring(os.getenv("JWT_SECRET_KEYS"))
    if JWT_SECRET_KEY:
        ring.setdefault(_configured_kid(), JWT_SECRET_KEY)
    previous = _parse_key_ring(os.getenv("JWT_PREVIOUS_SECRET_KEYS"))
    ring.update({k: v for k, v in previous.items() if k not in ring})
    previous_single = os.getenv("JWT_PREVIOUS_SECRET_KEY", "").strip()
    if previous_single and "v0" not in ring:
        ring["v0"] = previous_single
    return ring


def active_key_id() -> str:
    configured = _configured_kid()
    ring_keys = _parse_key_ring(os.getenv("JWT_SECRET_KEYS"))
    if configured in ring_keys:
        return configured
    if ring_keys and JWT_SECRET_KEY is None:
        # A ring-only deployment: the configured kid names the signer.
        return configured if configured in ring_keys else next(iter(ring_keys))
    return configured


def _active_secret() -> str:
    ring = key_ring()
    kid = active_key_id()
    secret = ring.get(kid) or JWT_SECRET_KEY
    if not secret:
        raise RuntimeError("JWT secret key is not configured")
    return secret


if not JWT_SECRET_KEY and not _parse_key_ring(os.getenv("JWT_SECRET_KEYS")):
    raise RuntimeError("JWT secret key is not configured")

if ACCESS_TOKEN_EXPIRE_MINUTES <= 0 or REFRESH_TOKEN_EXPIRE_DAYS <= 0:
    raise RuntimeError("JWT expiry values must be positive")


def _base_claims(user_id: str, token_type: str, ttl: timedelta) -> dict:
    now = datetime.now(timezone.utc)
    return {
        "sub": str(user_id),
        "type": token_type,
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
        "iat": now,
        "exp": now + ttl,
        "jti": _secrets.token_hex(16),
    }


def create_access_token(
    user_id: str,
    role: str,
    *,
    token_version: int = 0,
    password_change_required: bool = False,
) -> str:
    payload = _base_claims(
        user_id, "access", timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    payload["role"] = role
    payload["tv"] = int(token_version or 0)
    payload["pwd_required"] = bool(password_change_required)
    return jwt.encode(
        payload,
        _active_secret(),
        algorithm=JWT_ALGORITHM,
        headers={"kid": active_key_id(), "typ": "JWT"},
    )


def mint_refresh_token(
    user_id: str,
    *,
    family: str | None = None,
    parent_jti: str | None = None,
    token_version: int = 0,
) -> tuple[str, str, str]:
    """Mint a refresh token and return (token, jti, family).

    The family binds a rotation chain: reusing an already-rotated token
    revokes the whole family (see services/refresh_sessions.py).
    """
    payload = _base_claims(
        user_id, "refresh", timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
    )
    family = family or payload["jti"]
    payload["fam"] = family
    payload["tv"] = int(token_version or 0)
    if parent_jti:
        payload["parent_jti"] = parent_jti
    token = jwt.encode(
        payload,
        _active_secret(),
        algorithm=JWT_ALGORITHM,
        headers={"kid": active_key_id(), "typ": "JWT"},
    )
    return token, payload["jti"], family


def create_refresh_token(
    user_id: str,
    *,
    jti: str | None = None,
    token_version: int = 0,
) -> str:
    token, _jti, _fam = mint_refresh_token(
        user_id, token_version=token_version
    )
    if jti:
        # Backwards-compatible explicit-jti callers get a token carrying
        # their jti (only used by tests/legacy helpers).
        payload = decode_token(token, expected_type="refresh", _skip_type_check=True)
        payload = dict(payload)
        payload["jti"] = jti
        payload["iat"] = datetime.now(timezone.utc)
        token = jwt.encode(
            payload,
            _active_secret(),
            algorithm=JWT_ALGORITHM,
            headers={"kid": active_key_id(), "typ": "JWT"},
        )
    return token


def peek_claims(token: str) -> dict:
    """Unverified claims (for jti/family lookup before a full decode)."""
    try:
        return jwt.decode(token, options={"verify_signature": False})
    except jwt.InvalidTokenError:
        return {}


def _decode_with(secret: str, token: str, *, verify_claims: bool) -> dict:
    if verify_claims:
        return jwt.decode(
            token,
            secret,
            algorithms=[JWT_ALGORITHM],
            audience=JWT_AUDIENCE,
            issuer=JWT_ISSUER,
            options={"require": ["exp", "iat", "iss", "aud", "sub", "type"]},
        )
    return jwt.decode(token, secret, algorithms=[JWT_ALGORITHM], options={"verify_aud": False, "verify_iss": False})


def decode_token(token: str, expected_type: str = "access", *, _skip_type_check: bool = False) -> dict:
    try:
        header = jwt.get_unverified_header(token)
    except jwt.InvalidTokenError as exc:
        raise ValueError("Invalid token") from exc
    kid = header.get("kid") or active_key_id()
    ring = key_ring()
    secret = ring.get(kid)
    if secret is None:
        raise ValueError("Invalid token")

    try:
        payload = _decode_with(secret, token, verify_claims=True)
    except jwt.MissingRequiredClaimError:
        if not _allow_legacy_tokens():
            raise ValueError("Invalid token") from None
        try:
            payload = _decode_with(secret, token, verify_claims=False)
        except jwt.ExpiredSignatureError as exc:
            raise ValueError("Token has expired") from exc
        except jwt.InvalidTokenError as exc:
            raise ValueError("Invalid token") from exc
    except jwt.ExpiredSignatureError as exc:
        raise ValueError("Token has expired") from exc
    except jwt.InvalidTokenError as exc:
        # A present-but-wrong iss/aud is a hard failure even in legacy mode.
        raise ValueError("Invalid token") from exc

    # Defence in depth for the legacy path: claims that ARE present must
    # match, even when missing claims are tolerated during rollout.
    iss = payload.get("iss")
    if iss is not None and iss != JWT_ISSUER:
        raise ValueError("Invalid token")
    aud = payload.get("aud")
    if aud is not None:
        audiences = aud if isinstance(aud, list) else [aud]
        if JWT_AUDIENCE not in audiences:
            raise ValueError("Invalid token")

    if not _skip_type_check and payload.get("type") != expected_type:
        raise ValueError(f"Expected {expected_type} token")
    return payload
