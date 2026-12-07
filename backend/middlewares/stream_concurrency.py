"""Per-user concurrency cap for SSE streams.

slowapi caps requests per time window; the complementary industry-standard
control for expensive streaming endpoints is a concurrency limit — an
unbounded number of simultaneously open streams is the cheapest DoS on an
LLM backend. This is the standard per-user semaphore registry pattern,
thread-based (the stream route runs in the threadpool and its generator
blocks on a queue). Swappable for a Redis-backed counter when DocuSama runs
multi-instance.

Env knob: RATE_LIMIT_MAX_CONCURRENT_STREAMS (default 3; 0 = unlimited).
"""

from __future__ import annotations

import os
import threading

from fastapi import HTTPException, Request, status

from middlewares.rate_limiting import request_key

_semaphores: dict[str, threading.Semaphore] = {}
_registry_lock = threading.Lock()


def max_concurrent_streams() -> int:
    try:
        return int(os.getenv("RATE_LIMIT_MAX_CONCURRENT_STREAMS", "3"))
    except ValueError:
        return 3


def _semaphore_for(key: str, limit: int) -> threading.Semaphore:
    with _registry_lock:
        sem = _semaphores.get(key)
        if sem is None:
            sem = threading.Semaphore(limit)
            _semaphores[key] = sem
        return sem


def acquire_stream_slot(request: Request) -> str:
    """FastAPI dependency on the SSE stream route: acquire a per-user slot or
    429. Returns the key for release_stream_slot (call in the stream
    generator's finally)."""
    limit = max_concurrent_streams()
    if limit <= 0:
        return ""
    key = request_key(request)
    sem = _semaphore_for(key, limit)
    # Non-blocking acquire: a queued stream would hold a worker anyway.
    if not sem.acquire(blocking=False):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many concurrent streams; finish an existing conversation first",
            headers={"Retry-After": "1"},
        )
    return key


def release_stream_slot(key: str) -> None:
    if not key:
        return
    with _registry_lock:
        sem = _semaphores.get(key)
    if sem is not None:
        sem.release()
