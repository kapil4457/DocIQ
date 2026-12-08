"""Bounded turn worker model — DB-free unit tests.

Covers:
  * TurnWorkerPool: bounded submissions, capacity rejection, task-creation
    failure cleanup (the in-flight count is released), tracked joins and
    shutdown semantics;
  * the SSE stream lifecycle: the turn runs on the bounded pool (no raw
    daemon threads), and on completion/disconnect the cleanup order is
    cancel → join-with-grace → close worker session → release the stream
    slot. A pool-at-capacity or task-creation failure emits an error event
    and still releases every resource.

The stream tests drive the REAL route generator
(`send_message_stream.__wrapped__`, bypassing only the rate-limit
decorator) with patched service/session layers, so the ordering
assertions run against production code.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Standalone runs don't get the dotenv side effects of the full suite.
os.environ.setdefault("JWT_SECRET_KEY", "unit-test-secret")

from middlewares.stream_concurrency import (  # noqa: E402
    TurnWorkerCapacityError,
    TurnWorkerPool,
    chat_turn_pool,
    reset_chat_turn_pool,
)


class TestTurnWorkerPool(unittest.TestCase):
    def setUp(self):
        self.pool = TurnWorkerPool(max_workers=1)

    def test_submit_runs_task_and_releases_slot(self):
        done = threading.Event()
        future = self.pool.submit(done.set)
        future.result(timeout=5)
        self.assertTrue(done.is_set())
        self.assertEqual(self.pool.in_flight, 0)

    def test_capacity_is_rejected_not_queued(self):
        release = threading.Event()
        first = self.pool.submit(release.wait)
        try:
            self.assertEqual(self.pool.in_flight, 1)
            with self.assertRaises(TurnWorkerCapacityError):
                self.pool.submit(lambda: None)
        finally:
            release.set()
            first.result(timeout=5)
        # Capacity frees up once the running task finishes.
        self.pool.submit(lambda: None).result(timeout=5)

    def test_task_creation_failure_releases_the_in_flight_count(self):
        original_executor = self.pool._executor

        class BrokenExecutor:
            def submit(self, fn):
                raise RuntimeError("cannot start new thread")

        with patch.object(self.pool, "_executor", BrokenExecutor()):
            with self.assertRaises(RuntimeError):
                self.pool.submit(lambda: None)
        self.assertEqual(self.pool.in_flight, 0)
        # The pool remains usable afterwards.
        self.pool._executor = original_executor
        self.pool.submit(lambda: None).result(timeout=5)

    def test_worker_failure_does_not_leak_a_slot(self):
        def boom():
            raise ValueError("worker exploded")

        future = self.pool.submit(boom)
        with self.assertRaises(ValueError):
            future.result(timeout=5)
        self.assertEqual(self.pool.in_flight, 0)

    def test_shutdown_rejects_and_joins(self):
        release = threading.Event()
        future = self.pool.submit(release.wait)
        self.pool.shutdown(wait=False)
        with self.assertRaises(TurnWorkerCapacityError):
            self.pool.submit(lambda: None)
        release.set()
        self.pool.join_workers(timeout=5)
        self.assertTrue(future.done())

    def test_singleton_pool_is_bounded_and_resettable(self):
        reset_chat_turn_pool()
        pool = chat_turn_pool()
        try:
            self.assertGreaterEqual(pool._max_workers, 1)
        finally:
            reset_chat_turn_pool()


# ---------------------------------------------------------------------------
# SSE stream lifecycle (real route generator, patched service/session)
# ---------------------------------------------------------------------------


def _fake_request(idempotency_key: str | None = None) -> SimpleNamespace:
    headers = {}
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    return SimpleNamespace(
        headers={"get": lambda name, default=None: headers.get(name, default)}
    )


class _RecordingSession:
    """Fake worker DB session: records close() calls."""

    def __init__(self) -> None:
        self.closed_count = 0

    def close(self):
        self.closed_count += 1


class _OrderRecorder:
    """Records the order of lifecycle events across threads."""

    def __init__(self):
        self.events: list[str] = []
        self._guard = threading.Lock()

    def record(self, name: str) -> None:
        with self._guard:
            self.events.append(name)

    def count(self, name: str) -> int:
        return self.events.count(name)


def _drive_stream(route_invoke, *, stop_after=("done", "error"), on_chunk=None):
    """Run the route's StreamingResponse generator until a terminal event (or
    an early disconnect via `on_chunk`), ALWAYS closing the generator so its
    finally-block cleanup runs deterministically. Returns parsed events.

    SSE semantics: the event type comes from the `event:` line; payloads
    published through the queue already carry a `type` field, the inline
    early-exit yields rely on the `event:` field — both are normalized to
    `event["type"]` here."""
    response = route_invoke()
    events = []

    async def consume():
        stream = response.body_iterator
        current_event: str | None = None
        try:
            async for chunk in stream:
                text = (
                    chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk)
                )
                for line in text.splitlines():
                    if line.startswith("event: "):
                        current_event = line[len("event: "):].strip()
                    elif line.startswith("data: "):
                        payload = json.loads(line[len("data: "):])
                        if current_event and "type" not in payload:
                            payload = {"type": current_event, **payload}
                        events.append(payload)
                if on_chunk is not None and on_chunk(text):
                    return
                if any(e.get("type") in stop_after for e in events):
                    return
        finally:
            await stream.aclose()

    asyncio.run(consume())
    return events


class TestStreamLifecycle(unittest.TestCase):
    def setUp(self):
        reset_chat_turn_pool()
        self.conversation_id = uuid.uuid4()
        self.payload = SimpleNamespace(query="hi", documentIds=None)
        self.user = SimpleNamespace(id=uuid.uuid4())
        # Small grace so the disconnect tests finish fast.
        grace_patch = patch(
            "api.chat_controller.stream_shutdown_grace_seconds", lambda: 2.0
        )
        grace_patch.start()
        self.addCleanup(grace_patch.stop)
        self.addCleanup(reset_chat_turn_pool)

    def _invoke(self, request=None, slot_key="user-1", pool=None):
        from api.chat_controller import send_message_stream

        route_fn = send_message_stream.__wrapped__
        conversation_id = self.conversation_id
        payload = self.payload
        user = self.user
        active_pool = pool

        def invoke():
            if active_pool is not None:
                pool_patch = patch(
                    "api.chat_controller.chat_turn_pool", lambda: active_pool
                )
                pool_patch.start()
                self.addCleanup(pool_patch.stop)
            return route_fn(
                request or _fake_request(),
                conversation_id,
                payload,
                user,
                slot_key,
            )

        return invoke

    def test_success_emits_done_and_releases_every_resource_in_order(self):
        order = _OrderRecorder()
        session = _RecordingSession()

        def fake_handler(db, conversation_id, user, query, document_ids,
                         on_event=None, on_token=None, cancel_event=None,
                         idempotency_key=None):
            order.record("handler_start")
            on_event("Thinking", None)
            return {
                "conversation_id": self.conversation_id,
                "turn_id": uuid.uuid4(),
                "user_message_id": uuid.uuid4(),
                "assistant_message_id": uuid.uuid4(),
                "assistant": SimpleNamespace(
                    id=uuid.uuid4(), role="assistant", category="answer",
                    content="ok", citations={"sources": []}, metadata_json=None,
                    intent=None, prompt_tokens=1, completion_tokens=1,
                    latency_ms=1, model="m", provider="p", status="complete",
                    createdAt=None,
                ),
                "citations": [],
                "retrieved": [],
                "replayed": False,
            }

        def fake_get_db():
            order.record("session_opened")
            yield session

        def fake_release(key):
            order.record("slot_released")

        invoke = self._invoke()
        with patch("api.chat_controller.chat_service") as chat_service, \
                patch("api.chat_controller.get_db", fake_get_db), \
                patch("api.chat_controller.release_stream_slot", fake_release), \
                patch("api.chat_controller._message_dto", lambda m: {"id": str(m.id)}):
            chat_service.send_message_handler = fake_handler
            route_events = _drive_stream(invoke)

        types = [e.get("type") for e in route_events]
        self.assertIn("step", types)
        self.assertIn("done", types)
        done = next(e for e in route_events if e.get("type") == "done")
        self.assertIsNotNone(done["payload"]["turn_id"])

        # Cleanup ordering: the worker finished BEFORE the slot was released.
        self.assertEqual(order.count("slot_released"), 1)
        self.assertLess(
            order.events.index("handler_start"), order.events.index("slot_released")
        )
        # Worker closes its own session on exit.
        self.assertGreaterEqual(session.closed_count, 1)

    def test_disconnect_cancels_joins_then_reclaims(self):
        order = _OrderRecorder()
        session = _RecordingSession()
        cancel_observed = threading.Event()

        def slow_handler(db, conversation_id, user, query, document_ids,
                         on_event=None, on_token=None, cancel_event=None,
                         idempotency_key=None):
            order.record("handler_start")
            on_event("Thinking", None)
            # Emulate a provider call that honours cancellation promptly.
            for _ in range(200):
                if cancel_event is not None and cancel_event.is_set():
                    order.record("handler_cancelled")
                    cancel_observed.set()
                    from services.ai.gateways.base import GatewayCancelled
                    raise GatewayCancelled("cancelled")
                time.sleep(0.02)
            return None

        def fake_get_db():
            yield session

        def fake_release(key):
            order.record("slot_released")

        invoke = self._invoke()

        def disconnect_after_first_step(text: str) -> bool:
            return "event: step" in text

        with patch("api.chat_controller.chat_service") as chat_service, \
                patch("api.chat_controller.get_db", fake_get_db), \
                patch("api.chat_controller.release_stream_slot", fake_release), \
                patch("api.chat_controller._message_dto", lambda m: {"id": str(m.id)}):
            chat_service.send_message_handler = slow_handler
            # Drop the stream right after the first progress event.
            _drive_stream(invoke, on_chunk=disconnect_after_first_step)

        self.assertTrue(cancel_observed.wait(timeout=5))
        # The slot was released AFTER the worker observed cancellation.
        self.assertLess(
            order.events.index("handler_cancelled"),
            order.events.index("slot_released"),
        )
        self.assertEqual(order.count("slot_released"), 1)

    def test_pool_capacity_failure_emits_error_and_releases_resources(self):
        order = _OrderRecorder()
        session = _RecordingSession()
        pool = TurnWorkerPool(max_workers=1)
        blocker = threading.Event()

        # Saturate the pool with an unrelated stuck task.
        pool.submit(blocker.wait)
        self.addCleanup(blocker.set)

        def fake_get_db():
            yield session

        def fake_release(key):
            order.record("slot_released")

        invoke = self._invoke(pool=pool)
        with patch("api.chat_controller.chat_service") as chat_service, \
                patch("api.chat_controller.get_db", fake_get_db), \
                patch("api.chat_controller.release_stream_slot", fake_release), \
                patch("api.chat_controller._message_dto", lambda m: {"id": str(m.id)}):
            chat_service.send_message_handler = lambda *a, **k: self.fail(
                "the turn must never start when the pool rejects the task"
            )
            events = _drive_stream(invoke)

        error_events = [e for e in events if e.get("type") == "error"]
        self.assertEqual(len(error_events), 1)
        self.assertEqual(error_events[0]["code"], "server_busy")
        # Task-creation failure is covered by cleanup: session closed, slot
        # released exactly once.
        self.assertGreaterEqual(session.closed_count, 1)
        self.assertEqual(order.count("slot_released"), 1)
        blocker.set()

    def test_worker_db_open_failure_emits_error_and_releases_slot(self):
        order = _OrderRecorder()

        def broken_get_db():
            raise RuntimeError("connection pool exhausted")
            yield  # pragma: no cover

        def fake_release(key):
            order.record("slot_released")

        invoke = self._invoke()
        with patch("api.chat_controller.chat_service") as chat_service, \
                patch("api.chat_controller.get_db", broken_get_db), \
                patch("api.chat_controller.release_stream_slot", fake_release), \
                patch("api.chat_controller._message_dto", lambda m: {"id": str(m.id)}):
            chat_service.send_message_handler = lambda *a, **k: self.fail(
                "the turn must never start without a worker session"
            )
            events = _drive_stream(invoke)

        self.assertTrue(any(e.get("type") == "error" for e in events))
        self.assertEqual(order.count("slot_released"), 1)

    def test_worker_exception_maps_to_safe_stream_error(self):
        session = _RecordingSession()

        def exploding_handler(db, *args, **kwargs):
            raise RuntimeError("provider leaked a secret body")

        def fake_get_db():
            yield session

        invoke = self._invoke()
        with patch("api.chat_controller.chat_service") as chat_service, \
                patch("api.chat_controller.get_db", fake_get_db), \
                patch("api.chat_controller.release_stream_slot", lambda key: None), \
                patch("api.chat_controller._message_dto", lambda m: {"id": str(m.id)}):
            chat_service.send_message_handler = exploding_handler
            events = _drive_stream(invoke)

        error_events = [e for e in events if e.get("type") == "error"]
        self.assertEqual(len(error_events), 1)
        # Never the raw exception string.
        self.assertNotIn("provider leaked", json.dumps(error_events[0]))
        self.assertGreaterEqual(session.closed_count, 1)


if __name__ == "__main__":
    unittest.main()
