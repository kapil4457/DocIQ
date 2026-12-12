"""Envelope encryption for stored credentials (MCP headers, gateway keys).

Key hierarchy:

* A key-encryption key (KEK) protects per-value data-encryption keys
  (DEKs). Each secret gets a fresh random DEK; the DEK is wrapped with the
  active KEK using AES-GCM. Rotating the KEK only rewraps DEKs embedded in
  the stored value, and old KEKs stay in the ring until their values have
  been re-saved — no bulk re-encryption is needed to rotate.
* KEKs come from ``CREDENTIAL_ENCRYPTION_KEYS`` (JSON ``kid -> base64
  32-byte key``), a single ``CREDENTIAL_ENCRYPTION_KEY``, a KMS-style
  ``CREDENTIAL_KEK`` (same base64 format; ``CREDENTIAL_KMS_KEY_ID`` names
  its kid), or — for deployments that have not configured dedicated keys —
  a key derived from ``JWT_SECRET_KEY`` so existing ``enc:v1:`` Fernet
  rows keep decrypting during the transition.

Stored formats:

* ``enc:v2:<kid>:<nonce_b64>:<wrapped_dek_b64>:<ciphertext_b64>``
* ``enc:v1:<fernet-token>`` (legacy, decrypt-only)

Secrets are never returned masked anywhere except explicit display helpers
(``mask_secret`` shows at most the last four characters).
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import secrets

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

logger = logging.getLogger("app.core.secret_box")

ENC_V2_PREFIX = "enc:v2:"
ENC_V1_PREFIX = "enc:v1:"
MASK = "••••"


def _decode_key_material(raw: str) -> bytes | None:
    raw = (raw or "").strip()
    if not raw:
        return None
    try:
        decoded = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
    except Exception:  # noqa: BLE001 — bad key material is a config error
        logger.warning("Credential key material is not valid base64; ignoring")
        return None
    if len(decoded) != 32:
        logger.warning("Credential key material must decode to 32 bytes; ignoring")
        return None
    return decoded


def _legacy_fernet() -> Fernet:
    from core.jwt_handler import JWT_SECRET_KEY

    digest = hashlib.sha256(
        ("docusama-mcp-credentials:" + (JWT_SECRET_KEY or "")).encode()
    ).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def legacy_fernet() -> Fernet:
    return _legacy_fernet()


def _parse_ring(raw: str | None) -> dict[str, bytes]:
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        logger.warning("CREDENTIAL_ENCRYPTION_KEYS is not valid JSON; ignoring")
        return {}
    if not isinstance(parsed, dict):
        return {}
    ring: dict[str, bytes] = {}
    for kid, value in parsed.items():
        key = _decode_key_material(str(value))
        if key is not None:
            ring[str(kid)] = key
    return ring


def key_ring() -> dict[str, bytes]:
    """kid -> KEK bytes for every key accepted at decryption time."""
    ring = _parse_ring(os.getenv("CREDENTIAL_ENCRYPTION_KEYS"))
    single = os.getenv("CREDENTIAL_ENCRYPTION_KEY", "")
    if single:
        key = _decode_key_material(single)
        if key is not None:
            ring.setdefault(os.getenv("CREDENTIAL_ENCRYPTION_KEY_ID", "v1"), key)
    kek = os.getenv("CREDENTIAL_KEK", "")
    if kek:
        key = _decode_key_material(kek)
        if key is not None:
            ring.setdefault(os.getenv("CREDENTIAL_KMS_KEY_ID", "kms-v1"), key)
    if not ring:
        # Transition fallback: derive the v1 KEK from the JWT secret so
        # values written by the previous scheme remain readable.
        from core.jwt_handler import JWT_SECRET_KEY

        if JWT_SECRET_KEY:
            ring["v1"] = hashlib.sha256(
                ("docusama-credentials-kek:" + JWT_SECRET_KEY).encode()
            ).digest()
    return ring


def active_key_id() -> str:
    configured = os.getenv("CREDENTIAL_ENCRYPTION_ACTIVE_KID", "").strip()
    ring = key_ring()
    if configured and configured in ring:
        return configured
    if os.getenv("CREDENTIAL_KEK"):
        kid = os.getenv("CREDENTIAL_KMS_KEY_ID", "kms-v1")
        if kid in ring:
            return kid
    default = os.getenv("CREDENTIAL_ENCRYPTION_KEY_ID", "v1")
    if default in ring:
        return default
    return next(iter(ring)) if ring else "v1"


def kms_configured() -> bool:
    return bool(os.getenv("CREDENTIAL_KEK") or os.getenv("CREDENTIAL_KMS_KEY_ID"))


def encrypt_secret(value: str) -> str:
    kid = active_key_id()
    ring = key_ring()
    kek = ring.get(kid)
    if kek is None:
        raise RuntimeError("No credential encryption key is configured")
    dek = secrets.token_bytes(32)
    nonce = secrets.token_bytes(12)
    ciphertext = AESGCM(dek).encrypt(nonce, value.encode(), None)
    # Independent nonces for the wrap and data layers (never reuse a
    # (key, nonce) pair under AES-GCM).
    wrap_nonce = secrets.token_bytes(12)
    wrapped = AESGCM(kek).encrypt(wrap_nonce, dek, None)

    def b64(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).decode()

    return ":".join([ENC_V2_PREFIX.rstrip(":"), kid, b64(wrap_nonce), b64(wrapped), b64(nonce), b64(ciphertext)])


def _decrypt_v2(stored: str) -> str:
    parts = stored.split(":")
    # enc:v2:<kid>:<wrap_nonce>:<wrapped>:<nonce>:<ciphertext>
    if len(parts) != 7 or parts[0] != "enc" or parts[1] != "v2":
        raise ValueError("malformed v2 credential value")
    _enc, _ver, kid, wrap_nonce_b64, wrapped_b64, nonce_b64, ciphertext_b64 = parts

    def unb64(text: str) -> bytes:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))

    kek = key_ring().get(kid)
    if kek is None:
        raise ValueError(f"unknown credential key id {kid!r}")
    dek = AESGCM(kek).decrypt(unb64(wrap_nonce_b64), unb64(wrapped_b64), None)
    return AESGCM(dek).decrypt(unb64(nonce_b64), unb64(ciphertext_b64), None).decode()


def decrypt_secret(stored: str) -> str:
    """Decrypt v2 (envelope) or legacy v1 (Fernet) values; plaintext passes
    through for pre-encryption legacy rows."""
    if not isinstance(stored, str):
        return stored
    if stored.startswith(ENC_V2_PREFIX):
        return _decrypt_v2(stored)
    if stored.startswith(ENC_V1_PREFIX):
        try:
            return _legacy_fernet().decrypt(stored[len(ENC_V1_PREFIX):].encode()).decode()
        except InvalidToken:
            logger.warning("Credential failed to decrypt (rotated key?) — dropping value")
            return ""
    return stored


def mask_secret(value: str | None) -> str:
    """Display-safe mask: never more than the last four characters."""
    if not value:
        return ""
    try:
        plain = decrypt_secret(value) if value.startswith(("enc:v1:", "enc:v2:")) else value
    except Exception:  # noqa: BLE001 — masking must never leak on error
        return MASK + "0000"
    if len(plain) <= 4:
        return MASK
    return MASK + plain[-4:]


def is_encrypted(value: str | None) -> bool:
    return isinstance(value, str) and value.startswith((ENC_V1_PREFIX, ENC_V2_PREFIX))
