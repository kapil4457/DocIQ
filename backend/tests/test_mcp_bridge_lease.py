"""MCP bridge ownership — DB-free unit tests.

Exactly ONE lease owner closes a bridge, exactly once, on EVERY exit path:
success, cache hit, build failure, agent failure or cancellation. The
prewarm thread is joined/cancelled before every return (including the
cache-hit return that previously leaked the bridge and its remote
sessions), and bridge close performs protocol session termination.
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
from services.ai.rag.orchestrator import RagOrchestrator  # noqa: E402
from services.mcp_gateway import McpBridgeLease  # noqa: E402


class _FakeBridge:
    """Bridge double: records close() calls, optionally healthy."""

    def __init__(self, healthy=True):
        self.healthy = healthy
        self.close_count = 0

    def routing_catalog(self):
        return []

    def openai_tools(self, query=None):
        return []

    def knows(self, name):
        return False

    def close(self):
        self.close_count += 1


class _FakeDb:
    def add(self, message):
        pass

    def commit(self):
        pass

    def rollback(self):
        pass

    def get(self, model, pk):
        return SimpleNamespace(id=str(pk), tool_calling_enabled=True)

    def query(self, *a, **k):
        class _Q:
            def filter(self, *a, **k):
                return self

            def order_by(self, *a, **k):
                return self

            def limit(self, *a, **k):
                return self

            def first(self):
                return None

            def all(self):
                return []

            def count(self):
                return 0

        return _Q()


def _conversation():
    return SimpleNamespace(
        id=uuid.uuid4(),
        organization_id="org-1",
        workspace_id=None,
        user_id=uuid.uuid4(),
    )


def _agentic_config() -> AIConfig:
    return AIConfig(rag_mode="agentic")


class TestBridgeLease(unittest.TestCase):
    def test_lease_closes_exactly_once_and_is_idempotent(self):
        bridge = _FakeBridge()
        lease = McpBridgeLease(bridge)
        lease.close()
        lease.close()
        lease.close()
        self.assertEqual(bridge.close_count, 1)

    def test_lease_close_survives_a_broken_bridge(self):
        class _Broken:
            def close(self):
                raise RuntimeError("already gone")

        lease = McpBridgeLease(_Broken())
        lease.close()  # must not raise

    def test_lease_on_none_bridge_is_a_no_op(self):
        lease = McpBridgeLease(None)
        lease.close()
        self.assertIsNone(lease.bridge)

    def test_lease_context_manager_closes_on_exit(self):
        bridge = _FakeBridge()
        with McpBridgeLease(bridge):
            pass
        self.assertEqual(bridge.close_count, 1)

    def test_thread_safety_of_double_close(self):
        bridge = _FakeBridge()
        lease = McpBridgeLease(bridge)
        threads = [
            threading.Thread(target=lease.close) for _ in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        self.assertEqual(bridge.close_count, 1)


class TestOrchestratorBridgeOwnership(unittest.TestCase):
    """The agentic prewarm + answer path closes its bridge on every exit."""

    def _orchestrator(self):
        return RagOrchestrator(_agentic_config(), db_session_factory=None)

    def _run_agentic_turn(self, orchestrator, bridge, *, cache_hit=None):
        """Drive the agentic branch of answer_query with patched externals.
        `cache_hit` (assistant, embedding) makes the probe return before the
        agent loop ever runs — the leaked-bridge regression shape."""
        from services.ai.gateways.base import GenerationResult

        class _FakeGateway:
            provider_name = "fake"

            def complete(self, **kwargs):
                return GenerationResult(text="hi", model="m")

            def embed_query(self, *a, **k):
                return [0.1, 0.2]

        orchestrator._gateway = _FakeGateway()
        orchestrator.history.fetch_turns = lambda *a, **k: []
        orchestrator.history.build_history_context = lambda *a, **k: SimpleNamespace(
            recent_turns=[], older_summary=""
        )
        orchestrator._answer_agentic = lambda *a, **k: SimpleNamespace(
            answer="answer",
            citations=[],
            needs_info=None,
            status="complete",
            prompt_tokens=1,
            completion_tokens=1,
            model="m",
            provider="fake",
            steps=[],
            model_iterations=1,
            iteration_limit_reached=False,
            intent="document_qa",
            progress_events=[],
            turn_sources=[],
        )
        if cache_hit is not None:
            orchestrator._cache_probe = lambda *a, **k: cache_hit

        assistant = SimpleNamespace(
            id=uuid.uuid4(), content="cached", status="complete",
            citations={"sources": []},
        )

        with patch(
            "services.mcp_service.get_active_mcp_config", return_value=object()
        ), patch(
            "services.mcp_gateway.build_mcp_bridge", return_value=bridge
        ):
            orchestrator.answer_query(
                _FakeDb(),
                conversation=_conversation(),
                query="What is the notice period?",
            )
        return assistant

    def test_cache_hit_returns_after_joining_and_closing_the_prewarm_bridge(self):
        orchestrator = self._orchestrator()
        bridge = _FakeBridge()
        assistant = SimpleNamespace(
            id=uuid.uuid4(), content="cached answer", status="complete",
            citations={"sources": []},
        )
        # Cache hit: the turn returns BEFORE the agent loop runs — the
        # prewarm-built bridge must still be joined and closed exactly once.
        self._run_agentic_turn(orchestrator, bridge, cache_hit=(assistant, None))
        self.assertEqual(bridge.close_count, 1)

    def test_completed_agent_turn_closes_the_prebuilt_bridge_once(self):
        orchestrator = self._orchestrator()
        bridge = _FakeBridge()
        self._run_agentic_turn(orchestrator, bridge, cache_hit=None)
        self.assertEqual(bridge.close_count, 1)

    def test_agent_failure_still_closes_the_prebuilt_bridge(self):
        orchestrator = self._orchestrator()
        bridge = _FakeBridge()

        class _FakeGateway:
            provider_name = "fake"

            def embed_query(self, *a, **k):
                return [0.1]

        orchestrator._gateway = _FakeGateway()
        orchestrator.history.fetch_turns = lambda *a, **k: []
        orchestrator.history.build_history_context = lambda *a, **k: SimpleNamespace(
            recent_turns=[], older_summary=""
        )
        orchestrator._cache_probe = lambda *a, **k: (None, None)

        def failing_agent(*a, **k):
            raise RuntimeError("agent loop exploded")

        orchestrator._answer_agentic = failing_agent
        with patch(
            "services.mcp_service.get_active_mcp_config", return_value=object()
        ), patch(
            "services.mcp_gateway.build_mcp_bridge", return_value=bridge
        ):
            with self.assertRaises(RuntimeError):
                orchestrator.answer_query(
                    _FakeDb(),
                    conversation=_conversation(),
                    query="What is the notice period?",
                )
        self.assertEqual(bridge.close_count, 1)

    def test_broken_prewarm_build_degrades_to_a_bridgeless_turn(self):
        orchestrator = self._orchestrator()

        def broken_build(*a, **k):
            raise RuntimeError("all servers unreachable")

        orchestrator._answer_agentic = lambda *a, **k: SimpleNamespace(
            answer="answer", citations=[], needs_info=None, status="complete",
            prompt_tokens=1, completion_tokens=1, model="m", provider="fake",
            steps=[], model_iterations=1, iteration_limit_reached=False,
            intent="document_qa", progress_events=[], turn_sources=[],
        )
        orchestrator.history.fetch_turns = lambda *a, **k: []
        orchestrator.history.build_history_context = lambda *a, **k: SimpleNamespace(
            recent_turns=[], older_summary=""
        )

        class _FakeGateway:
            provider_name = "fake"

        orchestrator._gateway = _FakeGateway()

        with patch(
            "services.mcp_service.get_active_mcp_config", return_value=object()
        ), patch(
            "services.mcp_gateway.build_mcp_bridge", side_effect=broken_build
        ):
            # The build failure is fault-isolated: the turn proceeds
            # bridgeless and completes.
            orchestrator.answer_query(
                _FakeDb(),
                conversation=_conversation(),
                query="What is the notice period?",
            )

    def test_prewarm_is_cancelled_and_bounded_by_the_turn_deadline(self):
        orchestrator = self._orchestrator()
        turn_deadline = time.monotonic() + 0.5

        build_started = threading.Event()
        build_cancelled = threading.Event()

        class _CancelAwareBridge:
            healthy = False

            def close(self):
                pass

        def slow_build(config=None, **kwargs):
            # The builder receives the turn's cancellation composite: when
            # the turn finishes first (cache hit), the abort switch fires.
            cancel_event = kwargs.get("cancel_event")
            deadline = kwargs.get("deadline")
            self.assertIsNotNone(cancel_event)
            self.assertIsNotNone(deadline)
            build_started.set()
            for _ in range(200):
                if cancel_event.is_set():
                    build_cancelled.set()
                    return _CancelAwareBridge()
                time.sleep(0.01)
            return _CancelAwareBridge()

        assistant = SimpleNamespace(
            id=uuid.uuid4(), content="cached answer", status="complete",
            citations={"sources": []},
        )

        class _FakeGateway:
            provider_name = "fake"

            def embed_query(self, *a, **k):
                return [0.1]

        orchestrator._gateway = _FakeGateway()
        orchestrator.history.fetch_turns = lambda *a, **k: []
        orchestrator.history.build_history_context = lambda *a, **k: SimpleNamespace(
            recent_turns=[], older_summary=""
        )
        orchestrator._cache_probe = lambda *a, **k: (assistant, None)

        with patch(
            "services.mcp_service.get_active_mcp_config", return_value=object()
        ), patch(
            "services.mcp_gateway.build_mcp_bridge", side_effect=slow_build
        ):
            orchestrator.answer_query(
                _FakeDb(),
                conversation=_conversation(),
                query="What is the notice period?",
                turn_context=SimpleNamespace(
                    turn_id=uuid.uuid4(),
                    deadline=turn_deadline,
                    cancel_event=threading.Event(),
                ),
            )
        # The cache hit cancelled the still-running prewarm promptly —
        # no leaked discovery work past the turn's exit.
        self.assertTrue(build_cancelled.wait(timeout=5))


if __name__ == "__main__":
    unittest.main()
