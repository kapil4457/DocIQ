"""Per-user concurrency cap for SSE streams + the bounded turn worker pool.

slowapi caps requests per time window; the complementary industry-standard
control for expensive streaming endpoints is a concurrency limit — an
unbounded number of simultaneously open streams is the cheapest DoS on an
LLM backend. This is the standard per-user semaphore registry pattern,
thread-based (the stream route runs in the threadpool and its generator
blocks on a queue). Swappable for a Redis-backed counter when DocuSama runs
multi-instance.

TurnWorkerPool is the bounded, TRACKED execution model for RAG turn tasks:
no raw daemon threads. Submissions are counted and capped (a saturated pool
rejects instead of queueing unboundedly), every task-creation failure is
raised to the caller so its cleanup path (close session, release capacity)
always runs, and shutdown() joins workers for graceful server shutdown.

Env knobs: RATE_LIMIT_MAX_CONCURRENT_STREAMS (default 3; 0 = unlimited),
CHAT_TURN_WORKERS (default 4; the whole-process bound on concurrent RAG
turn tasks), CHAT_TURN_SHUTDOWN_GRACE_SECONDS (default 5; how long a
disconnect waits for the cancelled worker before reclaiming its session).
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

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
