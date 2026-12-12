"""Absolute turn deadlines and hard caps — DB-free unit tests.

One deadline for a whole turn, propagated to every blocking operation:
  * the policy gateway caps completion/embedding attempt chains to the
    turn deadline carried in the AI request context — an expired turn
    never contacts the provider;
  * the MCP client clamps every request to the remaining budget, rejects
    new requests past it, and terminates SSE reads at the deadline, the
    byte cap, the event cap or caller cancellation — a trickling or
    infinite stream cannot hold a worker;
  * the agent loop refuses a new model iteration once the turn deadline
    has passed;
  * the OpenAI-compatible streaming collector enforces its hard byte cap.

Slow-header / trickling-SSE / infinite-event / oversized-response shapes
are simulated with in-memory response fakes — no sockets, deterministic.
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

from services.ai.gateway import context as ai_context  # noqa: E402
from services.ai.gateway.policy import PolicyGateway  # noqa: E402
from services.ai.gateways.base import (  # noqa: E402
    BaseGateway,
    GatewayError,
    GenerationResult,
)
from services.ai.gateway.selection import ModelChoice  # noqa: E402
from services.mcp_client import (  # noqa: E402
    McpError,
    McpServerClient,
    _close_response_on_deadline_or_cancel,
    _parse_sse_stream,
)
from services.ai.gateways.openai_compat import _collect_stream  # noqa: E402


# ---------------------------------------------------------------------------
# PolicyGateway: one turn deadline bounds every attempt chain
# ---------------------------------------------------------------------------


class _NeverGateway(BaseGateway):
    """Provider adapter that fails the test if the turn ever reaches it."""

    provider_name = "never"

    def complete(self, **kwargs):
        raise AssertionError("expired turn must not contact the provider")

    def embed_query(self, text, model, timeout, dimensions=None, cancel_event=None):
        raise AssertionError("expired turn must not contact the provider")

    def embed_batch(self, texts, model, timeout, dimensions=None, cancel_event=None):
        raise AssertionError("expired turn must not contact the provider")


def _policy() -> PolicyGateway:
    inner = _NeverGateway()
    return PolicyGateway(
        inner=inner,
        build_for_provider=lambda provider: inner,
        db_session_factory=lambda: SimpleNamespace(),
    )


class TestPolicyTurnDeadline(unittest.TestCase):
    def setUp(self):
        # Process-wide provider breakers must not leak in from other tests
        # (unittest discovery has no pytest conftest isolation).
        from services.ai.gateway.resilience import reset_circuit_breakers

        reset_circuit_breakers()
        self.addCleanup(reset_circuit_breakers)
        self.ctx = ai_context.AiRequestContext(
            organization_id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            deadline=time.monotonic() - 0.5,  # already expired
            turn_id=uuid.uuid4(),
        )
        ai_context.set_ai_request_context(self.ctx)
        self.addCleanup(ai_context.clear_ai_request_context)

    def test_expired_turn_never_attempts_a_completion(self):
        policy = _policy()
        with patch(
            "services.ai.gateway.model_config.resolve_for_org",
            return_value=[ModelChoice(provider="", model="m", task="generation")],
        ):
            with self.assertRaises(GatewayError) as raised:
                policy.complete(
                    system="s", messages=[{"role": "user", "content": "q"}],
                    max_tokens=10, temperature=0.0, timeout=30.0, model=None,
                )
        self.assertIn("failed", str(raised.exception).lower())

    def test_expired_turn_never_attempts_an_embedding(self):
        policy = _policy()
        with self.assertRaises(GatewayError) as raised:
            policy.embed_query("q", model=None, timeout=30.0)
        self.assertIn("deadline", str(raised.exception).lower())

    def test_future_deadline_still_runs_the_chain(self):
        ctx = ai_context.AiRequestContext(
            organization_id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            deadline=time.monotonic() + 60.0,
            turn_id=uuid.uuid4(),
        )
        ai_context.set_ai_request_context(ctx)
        self.addCleanup(ai_context.clear_ai_request_context)

        class _OkGateway(_NeverGateway):
            provider_name = "ok"

            def complete(self, **kwargs):
                return GenerationResult(text="hi", model="m")

        def _fake_session():
            return SimpleNamespace(close=lambda: None)

        policy = PolicyGateway(
            inner=_OkGateway(),
            build_for_provider=lambda provider: _OkGateway(),
            db_session_factory=_fake_session,
        )
        with patch(
            "services.ai.gateway.model_config.resolve_for_org",
            return_value=[ModelChoice(provider="", model="m", task="generation")],
        ), patch(
            "services.ai.credits.service.record_usage", return_value=True,
        ), patch(
            "services.ai.credits.service.reserve_budget", return_value="resv",
        ), patch(
            "services.ai.credits.service.release_reservation", return_value=None,
        ):
            result = policy.complete(
                system="s", messages=[{"role": "user", "content": "q"}],
                max_tokens=10, temperature=0.0, timeout=30.0, model=None,
            )
        self.assertEqual(result.text, "hi")

    def test_turn_metadata_reconciles_every_provider_attempt(self):
        from services.ai.config import AIConfig
        from services.ai.rag.orchestrator import RagOrchestrator

        ctx = ai_context.AiRequestContext(
            organization_id=uuid.uuid4(), user_id=uuid.uuid4(),
        )
        ctx.usage.claim_attempt()
        ctx.usage.record(
            task="generation", prompt_tokens=10,
            completion_tokens=5, failed=False,
        )
        ctx.usage.claim_attempt()
        ctx.usage.record(
            task="embedding", prompt_tokens=4,
            completion_tokens=0, failed=True,
        )
        ai_context.set_ai_request_context(ctx)
        self.addCleanup(ai_context.clear_ai_request_context)

        metadata = RagOrchestrator(AIConfig(), None)._turn_usage_metadata()
        usage = metadata["provider_usage"]
        self.assertEqual(usage["attempts"], 2)
        self.assertEqual(usage["failed_attempts"], 1)
        self.assertEqual(usage["total_tokens"], 19)
        self.assertEqual(usage["by_task"], {"generation": 1, "embedding": 1})


# ---------------------------------------------------------------------------
# MCP client: per-request clamping, SSE caps, cancellation
# ---------------------------------------------------------------------------


class _FakeSseResponse:
    """In-memory SSE body: yields scripted lines; close() unblocks a
    blocked reader (the trickling/stalled-stream shape)."""

    def __init__(self, lines, stall_event=None):
        self._lines = list(lines)
        self._stall_event = stall_event
        self.closed = threading.Event()

    def iter_lines(self, decode_unicode=True):
        index = 0
        while index < len(self._lines):
            if self.closed.is_set():
                # Emulate requests raising once the response is force-closed.
                import requests

                raise requests.RequestException("response closed")
            line = self._lines[index]
            index += 1
            yield line
        if self._stall_event is not None and not self._stall_event.is_set():
            # Stalled stream: never sends another byte until closed.
            while not self.closed.wait(0.02):
                continue

    def close(self):
        self.closed.set()


def _sse_lines(events: int) -> list[str]:
    """SSE frames whose JSON-RPC id never matches the wanted one, so the
    read keeps consuming frames until a cap/deadline stops it."""
    lines = []
    for _ in range(events):
        lines.extend(['data: {"id": 8}', ""])
    return lines


class TestMcpClientDeadline(unittest.TestCase):
    def _client(self, deadline=None, cancel_event=None):
        client = McpServerClient(
            url="https://example.com/mcp", headers={},
            connect_timeout=1.0, call_timeout=30.0,
            deadline=deadline, cancel_event=cancel_event,
        )
        return client

    def test_expired_deadline_rejects_new_requests(self):
        client = self._client(deadline=time.monotonic() - 1)
        with self.assertRaises(McpError) as raised:
            client._clamped_timeout(30.0)
        self.assertIn("deadline", str(raised.exception).lower())

    def test_remaining_budget_clamps_the_request_timeout(self):
        client = self._client(deadline=time.monotonic() + 2.0)
        self.assertLessEqual(client._clamped_timeout(30.0), 2.0)

    def test_no_deadline_keeps_the_full_timeout(self):
        client = self._client()
        self.assertEqual(client._clamped_timeout(30.0), 30.0)

    def test_cancellation_stops_the_request_before_dispatch(self):
        cancel = threading.Event()
        cancel.set()
        client = self._client(cancel_event=cancel)
        with self.assertRaises(McpError) as raised:
            client._raise_if_cancelled()
        self.assertIn("cancel", str(raised.exception).lower())

    def test_infinite_event_stream_terminates_at_the_event_cap(self):
        response = _FakeSseResponse(_sse_lines(100_000))
        with self.assertRaises(McpError) as raised:
            _parse_sse_stream(response, want_id=999, max_events=50)
        self.assertIn("event cap", str(raised.exception))

    def test_oversized_stream_terminates_at_the_byte_cap(self):
        response = _FakeSseResponse(_sse_lines(100_000))
        with self.assertRaises(McpError) as raised:
            _parse_sse_stream(response, want_id=999, max_bytes=2_000)
        self.assertIn("byte cap", str(raised.exception))

    def test_expected_message_is_returned_before_the_caps(self):
        response = _FakeSseResponse(['data: {"id": 9, "result": {}}', ""])
        msg = _parse_sse_stream(response, want_id=9)
        self.assertEqual(msg.get("result"), {})

    def test_cancelled_stream_stops_immediately(self):
        cancel = threading.Event()
        cancel.set()
        response = _FakeSseResponse(_sse_lines(100_000))
        with self.assertRaises(McpError) as raised:
            _parse_sse_stream(response, want_id=None, cancel_event=cancel)
        self.assertIn("cancel", str(raised.exception))

    def test_deadline_expiry_stops_the_stream_read(self):
        # The event cap is disabled for this test so the DEADLINE is the
        # terminating bound.
        response = _FakeSseResponse(_sse_lines(100_000))
        with self.assertRaises(McpError) as raised:
            _parse_sse_stream(
                response, want_id=999,
                deadline=time.monotonic() + 0.05,
                max_events=10**9,
            )
        self.assertIn("deadline", str(raised.exception))

    def test_stalled_stream_is_force_closed_by_the_deadline_watcher(self):
        # A server that sends nothing after the headers: the watcher closes
        # the response, the blocked read unblocks and the request fails at
        # the deadline instead of hanging forever.
        release = threading.Event()
        response = _FakeSseResponse([], stall_event=release)
        started = time.monotonic()

        def read():
            with _close_response_on_deadline_or_cancel(
                response, time.monotonic() + 0.4, None
            ):
                with self.assertRaises(Exception) as ctx:
                    _parse_sse_stream(
                        response, want_id=None, deadline=time.monotonic() + 0.4
                    )
                return ctx.exception

        import requests

        result: list = []
        thread = threading.Thread(target=lambda: result.append(read()))
        thread.start()
        thread.join(timeout=5)
        release.set()
        self.assertFalse(thread.is_alive())
        self.assertLess(time.monotonic() - started, 4.0)
        # Either the parser saw the deadline or the closed response raised —
        # both terminate the read; an unbounded hang fails the join above.
        self.assertTrue(isinstance(result[0], (McpError, requests.RequestException)))

    def test_close_issues_protocol_session_termination_once(self):
        class _FakeHttp:
            def __init__(self):
                self.deletes: list[dict] = []
                self.closed = False

            def delete(self, url, headers=None, timeout=None, allow_redirects=True):
                self.deletes.append({
                    "url": url, "headers": dict(headers or {}),
                    "timeout": timeout,
                })
                return SimpleNamespace(status_code=200, close=lambda: None)

            def close(self):
                self.closed = True

        client = self._client()
        fake_http = _FakeHttp()
        client._http = fake_http
        client.session_id = "sess-123"

        client.close()
        self.assertEqual(len(fake_http.deletes), 1)
        self.assertEqual(
            fake_http.deletes[0]["headers"].get("Mcp-Session-Id"), "sess-123"
        )
        # The HTTP session was released and close is idempotent.
        self.assertTrue(fake_http.closed)
        client.close()  # no further DELETE once closed
        self.assertEqual(len(fake_http.deletes), 1)

    def test_close_without_a_session_just_releases_the_http_session(self):
        class _FakeHttp:
            def __init__(self):
                self.deletes = []
                self.closed = False

            def delete(self, *a, **k):
                self.deletes.append((a, k))
                return SimpleNamespace(status_code=200, close=lambda: None)

            def close(self):
                self.closed = True

        client = self._client()
        fake_http = _FakeHttp()
        client._http = fake_http
        client.close()
        self.assertEqual(fake_http.deletes, [])
        self.assertTrue(fake_http.closed)


# ---------------------------------------------------------------------------
# Agent loop: deadline refusal before the next model iteration
# ---------------------------------------------------------------------------


class TestAgentDeadline(unittest.TestCase):
    def test_expired_turn_refuses_the_next_model_iteration(self):
        from services.ai.config import AIConfig
        from services.ai.rag.agent import AgenticRagService
        from services.ai.tokens import PromptBudget

        class _ExplodingGateway(BaseGateway):
            provider_name = "fake"

            def complete(self, **kwargs):
                raise AssertionError("expired turn must not call the model")

            def embed_query(self, *a, **k):
                raise AssertionError("expired turn must not embed")

        agent = AgenticRagService(
            config=AIConfig(), gateway=_ExplodingGateway(),
            retrieval=SimpleNamespace(), history=SimpleNamespace(),
        )
        conversation = SimpleNamespace(
            id=uuid.uuid4(), organization_id="org", workspace_id="ws"
        )
        with self.assertRaises(GatewayError) as raised:
            agent.run_turn(
                conversation=conversation,
                recent_turns=[],
                older_summary="",
                standalone="What is the notice period?",
                budget=PromptBudget.resolve(AIConfig()),
                document_ids=None,
                turn_deadline=time.monotonic() - 1.0,
            )
        self.assertIn("deadline", str(raised.exception).lower())


# ---------------------------------------------------------------------------
# OpenAI-compatible streaming: hard byte cap
# ---------------------------------------------------------------------------


class TestStreamByteCap(unittest.TestCase):
    def test_oversized_streaming_response_is_rejected_at_the_cap(self):
        # Valid-but-huge JSON deltas: the cap fires on accumulated size,
        # not on parse errors.
        big = "x" * 2048

        class _Response:
            def iter_lines(self, decode_unicode=True, chunk_size=1):
                for _ in range(64):
                    yield (
                        'data: {"choices": [{"delta": {"content": "'
                        + big
                        + '"}, "finish_reason": null}]}'
                    )

            def close(self):
                pass

        with self.assertRaises(GatewayError) as raised:
            _collect_stream(_Response(), lambda item: None, max_stream_bytes=4096)
        self.assertIn("byte cap", str(raised.exception))

    def test_normal_stream_within_the_cap_collects(self):
        lines = [
            'data: {"choices": [{"delta": {"content": "hi"}, "finish_reason": null}]}',
            "data: [DONE]",
        ]

        class _Response:
            def iter_lines(self, decode_unicode=True, chunk_size=1):
                yield from lines

            def close(self):
                pass

        deltas: list = []

        body = _collect_stream(_Response(), lambda item: deltas.append(item))
        self.assertEqual(body["choices"][0]["message"]["content"], "hi")
        self.assertEqual(deltas, [{"type": "text", "content": "hi"}])


if __name__ == "__main__":
    unittest.main()
