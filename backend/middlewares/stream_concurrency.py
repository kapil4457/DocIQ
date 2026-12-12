"""Per-user concurrency cap for SSE streams + the bounded turn worker pool.

slowapi caps requests per time window; the complementary control for
expensive streaming endpoints is a concurrency limit — an unbounded number
of simultaneously open streams is the cheapest DoS on an LLM backend.

Single-process deployments use a tracked semaphore registry (idle entries
are evicted so the registry cannot grow without bound). Multi-instance
deployments set ``REDIS_URL`` (or ``DISTRIBUTED_LIMITS_ENABLED=true``) and
the same cap is enforced through TTL leases in the shared lease store
(``utils/distributed_limits.py``), so the limit holds across replicas and a
crashed holder's slot expires instead of leaking.

TurnWorkerPool is the bounded, TRACKED execution model for RAG turn tasks:
no raw daemon threads. Submissions are counted and capped (a saturated pool
rejects instead of queueing unboundedly), every task-creation failure is
raised to the caller so its cleanup path (close session, release capacity)
always runs, and shutdown() joins workers for graceful server shutdown.

Env knobs: RATE_LIMIT_MAX_CONCURRENT_STREAMS (default 3; 0 = unlimited),
STREAM_LEASE_TTL_SECONDS (default 300; distributed lease lifetime),
CHAT_TURN_WORKERS (default 4; the whole-process bound on concurrent RAG
turn tasks), CHAT_TURN_SHUTDOWN_GRACE_SECONDS (default 5; how long a
disconnect waits for the cancelled worker before reclaiming its session).
"""

from __future__ import annotations

import logging
import os
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

from fastapi import HTTPException, Request, status

from middlewares.rate_limiting import request_key

logger = logging.getLogger("app.middlewares.stream_concurrency")

_MAX_TRACKED_STREAM_KEYS = 4096


class _TrackedSemaphore:
    """Counting semaphore: over-release is a no-op, idle entries evictable."""

    def __init__(self, limit: int) -> None:
        self.limit = max(1, int(limit))
        self._sem = threading.Semaphore(self.limit)
        self._lock = threading.Lock()
        self._in_use = 0

    def acquire(self, blocking: bool = True) -> bool:
        acquired = self._sem.acquire(blocking=blocking)
        if acquired:
            with self._lock:
                self._in_use += 1
        return acquired

    def release(self) -> None:
        with self._lock:
            if self._in_use <= 0:
                return
            self._in_use -= 1
        self._sem.release()

    @property
    def in_use(self) -> int:
        with self._lock:
            return self._in_use

    def idle(self) -> bool:
        return self.in_use <= 0


_semaphores: dict[str, _TrackedSemaphore] = {}
_registry_lock = threading.Lock()
_distributed_leases: dict[str, object] = {}
_MAX_DISTRIBUTED_LEASE_HANDLES = 4096


def max_concurrent_streams() -> int:
    try:
        return int(os.getenv("RATE_LIMIT_MAX_CONCURRENT_STREAMS", "3"))
    except ValueError:
        return 3


def _lease_ttl_seconds() -> float:
    try:
        return max(1.0, float(os.getenv("STREAM_LEASE_TTL_SECONDS", "300")))
    except ValueError:
        return 300.0


def _distributed_enabled() -> bool:
    from utils.distributed_limits import distributed_limits_enabled

    return distributed_limits_enabled()


def cleanup_stream_registry() -> int:
    """Evict idle per-user semaphores and expired distributed leases."""
    removed = 0
    with _registry_lock:
        for key in [k for k, sem in _semaphores.items() if sem.idle()]:
            _semaphores.pop(key, None)
            removed += 1
    try:
        from utils.distributed_limits import get_lease_store

        removed += int(get_lease_store().cleanup() or 0)
    except Exception as exc:  # noqa: BLE001 — cleanup is best-effort diagnostics
        logger.debug("Distributed lease cleanup failed: %s", exc)
    return removed


def _semaphore_for(key: str, limit: int) -> _TrackedSemaphore:
    with _registry_lock:
        sem = _semaphores.get(key)
        if sem is None:
            if len(_semaphores) >= _MAX_TRACKED_STREAM_KEYS:
                for stale in [k for k, value in _semaphores.items() if value.idle()]:
                    _semaphores.pop(stale, None)
            sem = _TrackedSemaphore(limit)
            _semaphores[key] = sem
        return sem


def _too_many_streams() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail="Too many concurrent streams; finish an existing conversation first",
        headers={"Retry-After": "1"},
    )


def acquire_stream_slot(request: Request) -> str:
    """FastAPI dependency on the SSE stream route: acquire a per-user slot or
    429. Returns the key for release_stream_slot (call in the stream
    generator's finally)."""
    limit = max_concurrent_streams()
    if limit <= 0:
        return ""
    key = request_key(request)

    if _distributed_enabled():
        from utils.distributed_limits import acquire_lease
        from utils.telemetry import record_active_streams

        lease = acquire_lease(
            f"streams:{key}", limit=limit, ttl_seconds=_lease_ttl_seconds()
        )
        if not lease.acquired:
            raise _too_many_streams()
        handle = f"lease:{uuid.uuid4().hex}"
        with _registry_lock:
            if len(_distributed_leases) >= _MAX_DISTRIBUTED_LEASE_HANDLES:
                # Refuse to grow the handle table without bound; the just
                # taken lease is returned immediately.
                lease.release()
                raise _too_many_streams()
            _distributed_leases[handle] = lease
        try:
            record_active_streams(len(_distributed_leases))
        except Exception as exc:  # noqa: BLE001 — metrics never block a stream
            logger.debug("Active-stream gauge update failed: %s", exc)
        return handle

    sem = _semaphore_for(key, limit)
    # Non-blocking acquire: a queued stream would hold a worker anyway.
    if not sem.acquire(blocking=False):
        raise _too_many_streams()
    return key


def release_stream_slot(key: str) -> None:
    if not key:
        return
    if key.startswith("lease:"):
        with _registry_lock:
            lease = _distributed_leases.pop(key, None)
        if lease is not None:
            lease.release()
        return
    with _registry_lock:
        sem = _semaphores.get(key)
    if sem is not None:
        sem.release()


def active_stream_slots() -> int:
    """In-process active stream count (diagnostics/health)."""
    with _registry_lock:
        local = sum(sem.in_use for sem in _semaphores.values())
        return local + len(_distributed_leases)


# ---------------------------------------------------------------------------
# Bounded tracked worker pool for RAG turn tasks
# ---------------------------------------------------------------------------


class TurnWorkerCapacityError(RuntimeError):
    """The turn worker pool is saturated or shut down."""


def chat_turn_worker_limit() -> int:
    try:
        return max(1, int(os.getenv("CHAT_TURN_WORKERS", "4")))
    except ValueError:
        return 4


def stream_shutdown_grace_seconds() -> float:
    try:
        return max(0.0, float(os.getenv("CHAT_TURN_SHUTDOWN_GRACE_SECONDS", "5")))
    except ValueError:
        return 5.0


class TurnWorkerPool:
    """Bounded, tracked executor for chat turn tasks.

    Unlike a bare ThreadPoolExecutor (which queues without bound and hides
    task-creation failures), this pool:
      * counts in-flight tasks and rejects at capacity — a saturated AI
        backend must push back, not accumulate a queue of expensive turns;
      * propagates EVERY submission failure (executor creation, thread
        spawn, shutdown race) to the caller so its cleanup path runs;
      * tracks live futures so shutdown can wait for (or abandon) workers.
    """

    def __init__(self, max_workers: int) -> None:
        self._max_workers = max(1, int(max_workers))
        self._executor: ThreadPoolExecutor | None = None
        self._in_flight = 0
        self._guard = threading.Lock()
        self._shutdown = False
        self._futures: set[Future] = set()

    @property
    def in_flight(self) -> int:
        with self._guard:
            return self._in_flight

    def submit(self, fn) -> Future:
        """Run fn on a worker. Raises TurnWorkerCapacityError when the pool
        is at capacity or shut down; any other submission failure is also
        raised (never swallowed) so the caller's cleanup always executes."""
        with self._guard:
            if self._shutdown:
                raise TurnWorkerCapacityError("Turn worker pool is shut down")
            if self._in_flight >= self._max_workers:
                raise TurnWorkerCapacityError(
                    f"Turn worker pool is at capacity ({self._max_workers})"
                )
            if self._executor is None:
                # Created lazily INSIDE the guard: a failed creation leaves
                # no half-initialized state behind.
                self._executor = ThreadPoolExecutor(
                    max_workers=self._max_workers,
                    thread_name_prefix="rag-turn",
                )
            self._in_flight += 1
            in_flight_now = self._in_flight
        try:
            from utils.telemetry import record_active_workers

            record_active_workers(in_flight_now)
        except Exception as exc:  # noqa: BLE001 — metrics never block a turn
            logger.debug("Active-worker gauge update failed: %s", exc)
        try:
            future = self._executor.submit(fn)
        except BaseException:
            self._release()
            raise
        with self._guard:
            self._futures.add(future)
        future.add_done_callback(self._on_done)
        return future

    def _on_done(self, future: Future) -> None:
        with self._guard:
            self._futures.discard(future)
        self._release()

    def _release(self) -> None:
        with self._guard:
            self._in_flight = max(0, self._in_flight - 1)
            in_flight_now = self._in_flight
        try:
            from utils.telemetry import record_active_streams, record_active_workers

            record_active_workers(in_flight_now)
            record_active_streams(active_stream_slots())
        except Exception as exc:  # noqa: BLE001 — metrics never block cleanup
            logger.debug("Worker/stream gauge update failed: %s", exc)

    def join_workers(self, timeout: float) -> None:
        """Wait up to `timeout` seconds for every tracked task to finish
        (best-effort — used on shutdown/disconnect after cancellation)."""
        with self._guard:
            futures = list(self._futures)
        deadline_waits = [f for f in futures if not f.done()]
        for future in deadline_waits:
            try:
                future.result(timeout=timeout)
            except FutureTimeoutError:
                return
            except Exception:  # noqa: BLE001 — joining observes, never raises
                continue

    def shutdown(self, wait: bool = False) -> None:
        """Stop accepting submissions; optionally wait for live workers.
        Called on server shutdown so no turn thread outlives the process
        without at least a bounded join attempt."""
        with self._guard:
            self._shutdown = True
            executor = self._executor
        if executor is not None:
            executor.shutdown(wait=wait)


_chat_turn_pool: TurnWorkerPool | None = None
_pool_guard = threading.Lock()


def chat_turn_pool() -> TurnWorkerPool:
    """Process-wide bounded pool for chat turn tasks."""
    global _chat_turn_pool
    with _pool_guard:
        if _chat_turn_pool is None:
            _chat_turn_pool = TurnWorkerPool(chat_turn_worker_limit())
        return _chat_turn_pool


def reset_chat_turn_pool() -> None:
    """Test hook: drop the singleton (does not join its workers)."""
    global _chat_turn_pool
    with _pool_guard:
        _chat_turn_pool = None
