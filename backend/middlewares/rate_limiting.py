"""Rate limiting: industry-standard slowapi (built on `limits`).

One shared Limiter instance app-wide; per-route limits are declared as
decorators. The key is the authenticated user (from the Bearer JWT) for
chat routes, and the client IP for auth routes (brute-force guard) —
unauthenticated chat requests fall back to IP so they can't bypass.

Env knobs:
- RATE_LIMIT_ENABLED (default "true")
- RATE_LIMIT_CHAT_PER_MIN (default 30)      per user, /chat/* routes
- RATE_LIMIT_AUTH_PER_MIN (default 10)      per IP, auth endpoints
- RATE_LIMIT_STORAGE_URI (default "memory://"; set "redis://..." for
  multi-instance deployments — slowapi/limits handles the rest)

The concurrency cap for SSE streams lives in utils/stream_concurrency.py
(slowapi limits requests-per-window; concurrent-stream caps are a separate
standard control).
"""

from __future__ import annotations

import os

from slowapi import Limiter
from slowapi.util import get_remote_address

from core.jwt_handler import decode_token


def rate_limit_enabled() -> bool:
    return os.getenv("RATE_LIMIT_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")


def install_rate_limit_middleware(app) -> None:
    app_limiter = getattr(app.state, "limiter", limiter)
    app_limiter.enabled = rate_limit_enabled()
    if app_limiter.enabled:
        from slowapi.middleware import SlowAPIMiddleware
        app.add_middleware(SlowAPIMiddleware)


def chat_per_minute() -> int:
    try:
        return int(os.getenv("RATE_LIMIT_CHAT_PER_MIN", "30"))
    except ValueError:
        return 30


def auth_per_minute() -> int:
    try:
        return int(os.getenv("RATE_LIMIT_AUTH_PER_MIN", "10"))
    except ValueError:
        return 10


def chat_limit_string() -> str:
    return f"{chat_per_minute()}/minute"


def auth_limit_string() -> str:
    return f"{auth_per_minute()}/minute"


def request_key(request) -> str:
    """slowapi key_func: user id when a valid Bearer token is present, else
    the client IP (behind a proxy, X-Forwarded-For is honored via
    slowapi's get_remote_address)."""
    auth = (request.headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        try:
            payload = decode_token(auth[7:].strip())
            user_id = str(payload.get("sub") or payload.get("user_id") or "")
            if user_id:
                return f"user:{user_id}"
        except Exception:
            pass  # invalid/expired token → IP key; the route will 401 anyway
    return f"ip:{get_remote_address(request)}"


limiter = Limiter(
    key_func=request_key,
    storage_uri=os.getenv("RATE_LIMIT_STORAGE_URI", "memory://"),
)


def rate_limit_exceeded_handler(request, exc):
    """429 with Retry-After — the industry-standard client contract
    (slowapi's default handler omits the header)."""
    from fastapi.responses import JSONResponse

    retry_after = getattr(exc, "retry_after", None) or 60
    return JSONResponse(
        status_code=429,
        content={"error": "RateLimitExceeded", "detail": str(exc.detail), "request_body": None},
        headers={"Retry-After": str(int(retry_after))},
    )
