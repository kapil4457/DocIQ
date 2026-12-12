"""Password hashing with Argon2id preferred and a PBKDF2 fallback.

Stored formats:

* ``$argon2id$v=19$m=...,t=...,p=...$<salt>$<hash>`` — produced when the
  optional ``argon2-cffi`` package is installed (the deployment installs it
  via the project dependencies).
* ``pbkdf2_sha256$<iterations>$<salt_b64>$<digest_b64>`` — used when
  Argon2id is unavailable, and the legacy format (100k iterations) still
  verifies so existing accounts keep working. ``needs_rehash`` flags legacy
  or under-strength hashes so login can transparently upgrade them.
"""

import base64
import hashlib
import hmac
import os
import secrets

try:  # Optional at import time: the fallback keeps the service bootable.
    from argon2 import PasswordHasher
    from argon2.exceptions import VerifyMismatchError

    # OWASP-recommended Argon2id parameters (memory in KiB).
    _ARGON2_HASHER = PasswordHasher(
        time_cost=3,
        memory_cost=64 * 1024,
        parallelism=2,
        hash_len=32,
        salt_len=16,
    )
except Exception:  # noqa: BLE001 — fall back to PBKDF2 below
    _ARGON2_HASHER = None
    VerifyMismatchError = ()  # type: ignore[assignment]

PBKDF2_ITERATIONS = 600_000
LEGACY_PBKDF2_ITERATIONS = 100_000
ALGORITHM = "pbkdf2_sha256"
ARGON2ID_ALGORITHM = "argon2id"


def argon2id_available() -> bool:
    return _ARGON2_HASHER is not None


def hash_password(password: str) -> str:
    if _ARGON2_HASHER is not None:
        return _ARGON2_HASHER.hash(password)
    iterations = PBKDF2_ITERATIONS
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return (
        f"{ALGORITHM}${iterations}$"
        f"{base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"
    )


def _verify_pbkdf2(password: str, stored: str) -> bool:
    algorithm, iterations, salt_b64, digest_b64 = stored.split("$")
    if algorithm != ALGORITHM:
        return False
    salt = base64.b64decode(salt_b64)
    expected = base64.b64decode(digest_b64)
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, int(iterations))
    return hmac.compare_digest(candidate, expected)


def verify_password(password: str, stored: str) -> bool:
    try:
        if not stored:
            return False
        if stored.startswith("$argon2id$"):
            if _ARGON2_HASHER is None:
                return False
            try:
                return bool(_ARGON2_HASHER.verify(stored, password))
            except Exception:  # noqa: BLE001 — mismatch or malformed hash
                return False
        return _verify_pbkdf2(password, stored)
    except (ValueError, TypeError):
        return False


def needs_rehash(stored: str) -> bool:
    """True when a verified hash should be upgraded on next login."""
    if not stored:
        return True
    if stored.startswith("$argon2id$"):
        if _ARGON2_HASHER is None:
            return True
        try:
            return bool(_ARGON2_HASHER.check_needs_rehash(stored))
        except Exception:  # noqa: BLE001 — malformed counts as upgrade-worthy
            return True
    try:
        algorithm, iterations, _salt, _digest = stored.split("$")
        if algorithm != ALGORITHM:
            return True
        return int(iterations) < PBKDF2_ITERATIONS
    except (ValueError, TypeError):
        return True


def preferred_iterations() -> int:
    """Exposed for tests/ops reporting of the current strength target."""
    return PBKDF2_ITERATIONS


def env_password_min_length() -> int:
    try:
        return max(8, int(os.getenv("PASSWORD_MIN_LENGTH", "8")))
    except ValueError:
        return 8


def issue_session_token(user_id) -> str:
    payload = f"{user_id}:{secrets.token_hex(16)}"
    return base64.urlsafe_b64encode(payload.encode()).decode()
