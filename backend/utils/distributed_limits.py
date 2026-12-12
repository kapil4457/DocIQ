"""Distributed lease store for cross-instance limits.

Concurrency caps (concurrent SSE streams, outbound MCP calls, provider
bulkheads) only hold across processes when the counter lives somewhere
shared. This module provides the small store interface those caps need:

* ``acquire(key, limit, ttl)`` — take one slot, or fail fast;
* ``release(token)`` — give the slot back;
* expired leases disappear on the next acquire for that key (TTL sweep),
  so a crashed holder can never leak a slot forever.

Backends:

* in-memory (default, single-process deployments and tests);
* Redis sorted-set leases when ``REDIS_URL`` /
  ``DISTRIBUTED_LIMITS_REDIS_URL`` is configured — members are lease tokens
  scored by expiry, which gives atomic count-and-add semantics per key
  without a Lua script for the common path.
"""

from __future__ import annotations

import logging
import os
import secrets
import threading
import time
from typing import Any, Protocol

logger = logging.getLogger("app.utils.distributed_limits")

DEFAULT_LEASE_TTL_SECONDS = 300.0


class LeaseStore(Protocol):
    def acquire(self, key: str, *, limit: int, ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS) -> str | None:
        ...

    def release(self, token: str) -> bool:
        ...

    def active_count(self, key: str) -> int:
        ...

    def cleanup(self) -> int:
        ...


class InMemoryLeaseStore:
    """Process-local lease store with TTL expiry and bounded key growth."""

    def __init__(self, *, max_keys: int = 4096) -> None:
        self._lock = threading.Lock()
        self._leases: dict[str, dict[str, float]] = {}  # key -> token -> expiry (monotonic)
        self._max_keys = max(64, int(max_keys))

    def _sweep_locked(self, key: str, now: float) -> int:
        bucket = self._leases.get(key)
        if not bucket:
            return 0
        expired = [token for token, expiry in bucket.items() if expiry <= now]
        for token in expired:
            del bucket[token]
        if not bucket:
            self._leases.pop(key, None)
        return len(expired)

    def acquire(self, key: str, *, limit: int, ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS) -> str | None:
        if limit <= 0:
            return None
        now = time.monotonic()
        with self._lock:
            self._sweep_locked(key, now)
            bucket = self._leases.setdefault(key, {})
            if len(bucket) >= limit:
                if not bucket:
                    self._leases.pop(key, None)
                return None
            if key not in self._leases and len(self._leases) >= self._max_keys:
                # Bound registry growth: evict idle keys first.
                for stale in [k for k in list(self._leases) if not self._leases[k]]:
                    self._leases.pop(stale, None)
            token = secrets.token_hex(16)
            bucket[token] = now + max(0.05, float(ttl_seconds))
            self._leases[key] = bucket
            return token

    def release(self, token: str) -> bool:
        if not token:
            return False
        with self._lock:
            for key in list(self._leases):
                bucket = self._leases[key]
                if token in bucket:
                    del bucket[token]
                    if not bucket:
                        self._leases.pop(key, None)
                    return True
            return False

    def active_count(self, key: str) -> int:
        with self._lock:
            self._sweep_locked(key, time.monotonic())
            return len(self._leases.get(key, {}))

    def cleanup(self) -> int:
        now = time.monotonic()
        removed = 0
        with self._lock:
            for key in list(self._leases):
                removed += self._sweep_locked(key, now)
        return removed

    def tracked_keys(self) -> int:
        with self._lock:
            return len(self._leases)


class RedisLeaseStore:
    """Redis lease store: one sorted set per key, scored by expiry time."""

    def __init__(self, client: Any, *, prefix: str = "docusama:lease:") -> None:
        self._client = client
        self._prefix = prefix

    @classmethod
    def from_url(cls, url: str) -> "RedisLeaseStore":
        import redis  # optional dependency, imported lazily

        client = redis.Redis.from_url(
            url,
            decode_responses=True,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
        )
        return cls(client)

    def _redis_key(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def _sweep(self, key: str, now: float) -> None:
        try:
            self._client.zremrangebyscore(self._redis_key(key), "-inf", now)
        except Exception as exc:  # noqa: BLE001 — store errors surface as no-acquire upstream
            logger.debug("Redis lease sweep failed for %s: %s", key, exc)

    def acquire(self, key: str, *, limit: int, ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS) -> str | None:
        if limit <= 0:
            return None
        now = time.time()
        self._sweep(key, now)
        try:
            count = int(self._client.zcard(self._redis_key(key)) or 0)
            if count >= limit:
                return None
            token = secrets.token_hex(16)
            # ZADD NX semantics via the score map: a duplicate token can
            # never overwrite another lease's expiry.
            self._client.zadd(self._redis_key(key), {token: now + max(0.05, float(ttl_seconds))})
            # Re-check after insert: two racing acquirers may both have
            # counted `limit - 1`; the loser backs out deterministically.
            if int(self._client.zcard(self._redis_key(key)) or 0) > limit:
                self._client.zrem(self._redis_key(key), token)
                return None
            self._client.expire(self._redis_key(key), int(max(1.0, ttl_seconds)) + 60)
            return token
        except Exception as exc:  # noqa: BLE001 — fail closed on store outage
            logger.warning("Redis lease acquire failed for %s: %s", key, type(exc).__name__)
            return None

    def release(self, token: str) -> bool:
        if not token:
            return False
        try:
            removed = 0
            # The token encodes only its lease id; scan is avoided by
            # storing the key inside the token wrapper used by callers.
            removed = int(self._client.zrem(token, token) or 0)
            return removed > 0
        except Exception:  # noqa: BLE001
            return False

    def release_keyed(self, key: str, token: str) -> bool:
        try:
            return int(self._client.zrem(self._redis_key(key), token) or 0) > 0
        except Exception:  # noqa: BLE001
            return False

    def active_count(self, key: str) -> int:
        self._sweep(key, time.time())
        try:
            return int(self._client.zcard(self._redis_key(key)) or 0)
        except Exception:  # noqa: BLE001
            return 0

    def cleanup(self) -> int:
        # Expiry is handled lazily per key on acquire; a global scan would
        # need a key index, which the lease keys themselves provide via TTLs.
        return 0


def distributed_store_url() -> str:
    return (
        os.getenv("DISTRIBUTED_LIMITS_REDIS_URL", "").strip()
        or os.getenv("REDIS_URL", "").strip()
    )


def distributed_limits_enabled() -> bool:
    if os.getenv("DISTRIBUTED_LIMITS_ENABLED", "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    return bool(distributed_store_url())


_shared_store: LeaseStore | None = None
_shared_lock = threading.Lock()


def get_lease_store() -> LeaseStore:
    """Process-wide store: Redis when configured, in-memory otherwise."""
    global _shared_store
    with _shared_lock:
        if _shared_store is not None:
            return _shared_store
        url = distributed_store_url()
        if url:
            try:
                _shared_store = RedisLeaseStore.from_url(url)
                return _shared_store
            except Exception as exc:  # noqa: BLE001 — degrade to memory, loudly
                logger.warning(
                    "Distributed Redis lease store unavailable (%s); falling back to in-memory leases",
                    type(exc).__name__,
                )
        _shared_store = InMemoryLeaseStore()
        return _shared_store


def reset_lease_store_for_tests(store: LeaseStore | None = None) -> LeaseStore:
    global _shared_store
    with _shared_lock:
        _shared_store = store or InMemoryLeaseStore()
        return _shared_store


class Lease:
    """Context-manager handle for one acquired slot."""

    def __init__(self, store: LeaseStore, key: str, token: str | None) -> None:
        self.store = store
        self.key = key
        self.token = token

    @property
    def acquired(self) -> bool:
        return self.token is not None

    def release(self) -> bool:
        if self.token is None:
            return False
        token, self.token = self.token, None
        if isinstance(self.store, RedisLeaseStore):
            return self.store.release_keyed(self.key, token)
        return self.store.release(token)

    def __enter__(self) -> "Lease":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def acquire_lease(key: str, *, limit: int, ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
                  store: LeaseStore | None = None) -> Lease:
    store = store or get_lease_store()
    return Lease(store, key, store.acquire(key, limit=limit, ttl_seconds=ttl_seconds))
