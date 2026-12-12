"""Off-request-path work: history condensation and MCP catalogue sync.

Both are best-effort and must never block the turn: one background job per
conversation/user (keyed singleflight), a fresh session inside the worker,
and no process-wide lock serializing unrelated users.
"""

from __future__ import annotations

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
os.environ.setdefault("JWT_SECRET_KEY", "unit-test-secret")

from services.ai.config import AIConfig  # noqa: E402
from services.ai.gateways.base import GenerationResult  # noqa: E402
from services.ai.rag.history import (  # noqa: E402
    HistoryService,
    reset_summary_jobs,
    summary_jobs_in_flight,
)
from services.ai.tokens import PromptBudget  # noqa: E402
import services.mcp_service as mcp_service  # noqa: E402


class _FakeRequestSession:
    def __init__(self, conversation):
        self.conversation = conversation

    def get(self, model, key):
        return self.conversation if key == self.conversation.id else None

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        pass


class _BlockingSummaryGateway:
    provider_name = "fake"

    def __init__(self):
        self.calls = 0
        self.started = threading.Event()
        self.release = threading.Event()

    def complete(self, **kwargs):
        self.calls += 1
        self.started.set()
        self.release.wait(timeout=5)
        return GenerationResult(text="condensed older history", model="m")


class TestAsyncHistorySummary(unittest.TestCase):
    def setUp(self):
        reset_summary_jobs()
        self.addCleanup(reset_summary_jobs)

    def _turns(self, count=14):
        return [
            {
                "role": "user" if index % 2 == 0 else "assistant",
                "content": f"turn {index}",
                "created_at": index,
            }
            for index in range(count)
        ]

    def test_summary_is_scheduled_not_awaited(self):
        conversation = SimpleNamespace(
            id=uuid.uuid4(), history_summary="", history_summarized_until=None,
        )
        gateway = _BlockingSummaryGateway()
        service = HistoryService(
            gateway=gateway, config=AIConfig(),
            session_factory=lambda: _FakeRequestSession(conversation),
        )

        started = time.monotonic()
        context = service.build_history_context(
            SimpleNamespace(), conversation, self._turns(),
            PromptBudget.resolve(AIConfig()), gateway_timeout=5.0,
        )
        elapsed = time.monotonic() - started

        # The turn proceeds with whatever was cached before; condensation
        # happens on the worker thread.
        self.assertEqual(context.older_summary, "")
        self.assertLess(elapsed, 1.0)
        self.assertTrue(gateway.started.wait(timeout=5))
        self.assertEqual(summary_jobs_in_flight(), 1)

        # A concurrent turn needing the same summary coalesces onto the
        # in-flight job instead of starting a duplicate provider call.
        service.build_history_context(
            SimpleNamespace(), conversation, self._turns(),
            PromptBudget.resolve(AIConfig()), gateway_timeout=5.0,
        )
        self.assertEqual(gateway.calls, 1)

        gateway.release.set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and (
            conversation.history_summary != "condensed older history"
            or summary_jobs_in_flight()
        ):
            time.sleep(0.01)
        self.assertEqual(conversation.history_summary, "condensed older history")
        # Boundary covers the turns older than the verbatim window.
        self.assertEqual(conversation.history_summarized_until, 7)
        self.assertEqual(summary_jobs_in_flight(), 0)


class _BlockingSync:
    def __init__(self):
        self.calls = 0
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, db, user):
        self.calls += 1
        self.started.set()
        self.release.wait(timeout=5)
        return True


class TestAsyncMcpEmbeddingSync(unittest.TestCase):
    def setUp(self):
        mcp_service.reset_sync_inflight()
        self.addCleanup(mcp_service.reset_sync_inflight)

    def test_saves_coalesce_onto_one_background_sync_per_user(self):
        user = SimpleNamespace(id=uuid.uuid4())
        session = _FakeRequestSession(user)
        worker = _BlockingSync()

        with patch.object(mcp_service, "sync_user_tool_embeddings", worker), \
             patch("database.db_engine.SessionLocal", lambda: session):
            self.assertTrue(mcp_service.schedule_tool_embedding_sync(user.id))
            self.assertTrue(mcp_service.schedule_tool_embedding_sync(user.id))
            self.assertTrue(worker.started.wait(timeout=5))
            self.assertEqual(worker.calls, 1)
            self.assertEqual(mcp_service.syncs_in_flight(), 1)

            worker.release.set()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and mcp_service.syncs_in_flight():
                time.sleep(0.01)
            self.assertEqual(mcp_service.syncs_in_flight(), 0)

    def test_unrelated_users_do_not_share_a_sync_lock(self):
        from services.mcp_tool_embeddings import _sync_lock_for

        left, right = uuid.uuid4(), uuid.uuid4()
        self.assertIsNot(_sync_lock_for(left), _sync_lock_for(right))
        self.assertIs(_sync_lock_for(left), _sync_lock_for(left))


if __name__ == "__main__":
    unittest.main()
