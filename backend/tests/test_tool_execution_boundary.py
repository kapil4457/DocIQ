"""Typed tool execution boundary: strict arguments, quotas, idempotency,
collision-proof MCP naming and honest sync outcomes.

Gates proven here:

  * malformed / truncated / oversized model arguments are rejected BEFORE
    any handler or network client runs (fuzzed across every built-in tool)
  * a model response truncated mid-call (finish_reason="length") is
    rejected wholesale — no call in the batch executes
  * per-response / per-turn / per-server execution quotas bound dispatches:
    a batch of 100 calls executes only up to the quota
  * independent parallel-safe read-only calls pre-compute concurrently,
    results consumed in provider order; same-server remote calls serialize
  * successful read-only results replay verbatim; failures re-execute
  * side-effecting tools require an idempotency key; replays with the same
    key execute exactly once (within a turn AND across turns), and a
    dispatched write that times out is reported as non-retryable
  * evidence status is TYPED — a successful result whose text merely
    contains the token "error" is success
  * sanitized MCP names are collision-proof and duplicate names fail
    closed at the bridge
  * a partial catalogue never prunes stored tool embeddings and never
    reports a successful sync; malformed embedding batches fail closed
  * the diff tool-result budget is enforced with VALID JSON (whole
    entries dropped, never a mid-escape slice)

DB-free, provider-free.
"""

from __future__ import annotations

import json
import threading
import time
import unittest
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai.config import AIConfig
from services.ai.gateways.base import GatewayError, GenerationResult
from services.ai.rag.agent import AgenticRagService
from services.ai.rag.retrieval import RetrievalResult, RetrievedChunk
from services.ai.tokens import PromptBudget
from services.mcp_client import McpToolError
from services.mcp_gateway import McpToolBridge, _openai_tool_name
from services.tools.contracts import (
    ErrorType,
    ToolContractError,
    ToolResult,
    validate_against_schema,
)
from services.tools.executor import (
    DUPLICATE,
    EXECUTE,
    QUOTA_EXCEEDED,
    REJECTED,
    MemoEntry,
    PlannedCall,
    SideEffectLedger,
    ToolExecutor,
    ToolQuota,
)
from services.tools.registry import build_builtin_registry, build_remote_tool_spec


def _config(**overrides) -> AIConfig:
    return replace(AIConfig(), **overrides)


def _chunk(no: int, name: str | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"c{no}",
        document_id=f"d{no}",
        version_id=f"v{no}",
        document_name=name or f"Doc {no}",
        content=f"Content of document {no}: the notice period is 30 days.",
        distance=0.1 * no,
        pages=[1],
        source_engine="unstructured",
    )


def _tc(name: str, args, call_id: str | None = None) -> dict:
    if isinstance(args, dict):
        args = json.dumps(args)
    return {
        "id": call_id or f"call_{name}",
        "type": "function",
        "function": {"name": name, "arguments": args},
    }


def _answer(text, chunk_ids=None, evidence_call_ids=None) -> dict:
    """One typed submit_answer payload: status plus an evidence-bound block."""
    return {
        "status": "answered",
        "blocks": [{
            "markdown": text,
            "document_chunk_ids": list(chunk_ids or []),
            "evidence_call_ids": list(evidence_call_ids or []),
        }],
    }


def _result(tool_calls=None, text: str = "", finish_reason: str | None = None):
    return GenerationResult(
        text=text,
        model="fake-model",
        prompt_tokens=10,
        completion_tokens=5,
        provider="fake",
        tool_calls=tool_calls,
        finish_reason=finish_reason,
    )


class FakeGateway:
    """Scripted gateway: complete() pops one canned result per call."""

    provider_name = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.complete_calls: list[dict] = []

    def complete(self, **kwargs):
        self.complete_calls.append({
            **kwargs,
            "messages": [dict(m) for m in kwargs.get("messages", [])],
        })
        return self.responses.pop(0)

    def embed_query(self, text, model, timeout, dimensions=None):
        return [0.0, 0.1, 0.2, 0.3]


class StubRetrieval:
    """Scripted retrieval: one chunk-list per search call, optional raise."""

    def __init__(self, results=None, documents=None, fail_with=None):
        self.results = list(results or [])
        self.documents = list(documents or [])
        self.fail_with = fail_with
        self.calls: list[dict] = []
        self.db_session_factory = lambda: None

    def search(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_with is not None:
            raise self.fail_with
        return RetrievalResult(chunks=self.results.pop(0) if self.results else [])

    def list_available_documents(self, **kwargs):
        return list(self.documents)


def _agent(gateway, retrieval, config=None) -> AgenticRagService:
    return AgenticRagService(
        config=config or AIConfig(),
        gateway=gateway,
        retrieval=retrieval,
        history=SimpleNamespace(),
    )


def _run(
    agent,
    *,
    query="What is the notice period?",
    bridge=None,
    conversation_id=None,
):
    conversation = SimpleNamespace(
        id=conversation_id or f"conv-{uuid.uuid4()}",
        organization_id="org-1",
        workspace_id="ws-1",
        user_id="user-1",
    )
    return agent.run_turn(
        conversation=conversation,
        recent_turns=[],
        older_summary="",
        standalone=query,
        budget=PromptBudget.resolve(agent.config),
        document_ids=None,
        query=query,
        mcp_bridge=bridge,
    )


class _CountingClient:
    """Fake MCP client that counts dispatches and can fail on demand."""

    def __init__(self, result="ok", fail_with=None, delay=0.0, barrier=None):
        self.result = result
        self.fail_with = fail_with
        self.delay = delay
        self.barrier = barrier
        self.calls: list[tuple[str, dict]] = []
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def call_tool(self, name, args):
        with self.lock:
            self.calls.append((name, dict(args)))
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.barrier is not None:
                self.barrier.wait(timeout=5)
            if self.delay:
                time.sleep(self.delay)
            if self.fail_with is not None:
                raise self.fail_with
            return self.result
        finally:
            with self.lock:
                self.active -= 1


def _bridge(entry, *, policy="read_only", client=None):
    return McpToolBridge(
        entries=[entry],
        clients=[],
        failures=[],
        tool_timeout=30.0,
        policy=policy,
        server_specs={entry["server"]: SimpleNamespace()},
    )


def _mcp_entry(
    *,
    name="mcp_store_read_record",
    server="store",
    tool="read_record",
    schema=None,
    client=None,
):
    return {
        "openai_name": name,
        "server": server,
        "tool": tool,
        "description": "Read a record",
        "input_schema": schema or {"type": "object", "properties": {}},
        "client": client if client is not None else _CountingClient("record found"),
    }


# =====================================================================
# Strict argument boundary — fuzz + zero-dispatch proof
# =====================================================================


class TestStrictArgumentBoundary(unittest.TestCase):
    """Every malformed/truncated/oversized payload must be rejected at the
    boundary: zero handler executions, zero network calls."""

    def _fuzz_batch(self):
        long_query = "q" * 9000
        huge_remote = "a" * 20000
        return [
            _tc("search_documents", '{"query": "notice perio'),          # truncated mid-string
            _tc("search_documents", '{"query": "x", "ids": [1, 2'),     # truncated open bracket
            _tc("search_documents", "{not json"),                      # garbage
            _tc("search_documents", '"just a string"'),                 # non-object JSON
            _tc("search_documents", "[1, 2]"),
            _tc("search_documents", "null"),
            _tc("search_documents", '{"query": 5}'),                    # wrong type
            _tc("search_documents", '{"query": ""}'),                   # empty string
            _tc("search_documents", {"query": "ok", "unexpected": 1}),  # extra key (forbid)
            _tc("search_documents", {"query": "ok", "document_ids": ["not-a-uuid"]}),
            _tc("query_data", {"sql": ""}),                             # empty sql
            _tc("list_documents", {"offset": -5}),                      # negative offset
            _tc("compare_document_versions", {"document_ref": ""}),     # empty ref
            _tc("ask_user", {"question": "Which one?"}),               # missing reason
            _tc("ask_user", {"question": "q", "reason": "bogus"}),      # bad enum
            _tc("reply_conversationally", {"message": ""}),             # empty message
            _tc("submit_answer", {"status": "bogus", "blocks": []}),  # bad enum
            _tc("get_runtime_context", {"anything": 1}),                # extra key
            _tc("search_documents", {"query": long_query}),             # oversized args
            _tc("mcp_store_read_record", {"data": huge_remote}),       # oversized remote args
        ]

    def test_fuzzed_malformed_batch_executes_nothing(self):
        client = _CountingClient("record found")
        bridge = _bridge(_mcp_entry(client=client))
        gateway = FakeGateway([
            _result(tool_calls=self._fuzz_batch()),
            # A clarifying question ends the turn without needing evidence
            # (the fuzzed batch produced none).
            _result(tool_calls=[_tc("ask_user", {
                "question": "Which document did you mean?",
                "reason": "missing_target",
            })]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])

        result = _run(
            _agent(gateway, retrieval),
            # The query lexically offers the remote tool as well, so the
            # oversized-remote-args payload is rejected at the byte cap
            # rather than as an unknown tool.
            query="read the store record for the notice period",
            bridge=bridge,
        )

        # ZERO handler dispatches and ZERO network calls for the whole batch.
        self.assertEqual(retrieval.calls, [])
        self.assertEqual(client.calls, [])
        self.assertEqual(result.needs_info, "Which document did you mean?")

        # Every fuzzed call left a rejected audit row with a sanitized reason.
        rejected = [
            step for step in result.steps
            if step["metadata"].get("rejected")
        ]
        self.assertEqual(len(rejected), len(self._fuzz_batch()))
        rejected_types = {step["metadata"]["rejected"] for step in rejected}
        self.assertTrue(rejected_types <= {"invalid_json", "invalid_arguments"})

        # The model saw one recoverable error message per rejected call
        # (delivered with the NEXT model request, per the tool protocol).
        followup_messages = gateway.complete_calls[1]["messages"]
        tool_messages = [
            m for m in followup_messages
            if m.get("role") == "tool"
        ]
        self.assertEqual(len(tool_messages), len(self._fuzz_batch()))
        self.assertTrue(all(
            "was not executed" in m["content"] for m in tool_messages
        ))

    def test_truncated_response_rejects_whole_batch(self):
        # finish_reason=length with tool calls: even the first call's
        # arguments may be incomplete — nothing in the batch dispatches.
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        gateway = FakeGateway([
            _result(
                tool_calls=[_tc("search_documents", {"query": "notice period"})],
                finish_reason="length",
            ),
            _result(tool_calls=[_tc("ask_user", {
                "question": "Could you rephrase?",
                "reason": "missing_target",
            })]),
        ])

        result = _run(_agent(gateway, retrieval))

        self.assertEqual(retrieval.calls, [])
        self.assertEqual(result.needs_info, "Could you rephrase?")
        rejected = [
            step for step in result.steps
            if step["metadata"].get("rejected") == "truncated_response"
        ]
        self.assertEqual(len(rejected), 1)
        tool_messages = [
            m for m in gateway.complete_calls[1]["messages"]
            if m.get("role") == "tool"
        ]
        self.assertIn("output limit", tool_messages[0]["content"])
        self.assertIn("NOT executed", tool_messages[0]["content"])

    def test_unknown_tool_is_rejected_before_dispatch(self):
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        gateway = FakeGateway([
            _result(tool_calls=[_tc("no_such_tool", {})]),
            _result(tool_calls=[_tc("ask_user", {
                "question": "Which tool did you mean?",
                "reason": "missing_target",
            })]),
        ])

        result = _run(_agent(gateway, retrieval))

        self.assertEqual(retrieval.calls, [])
        self.assertEqual(result.needs_info, "Which tool did you mean?")
        tool_messages = [
            m for m in gateway.complete_calls[1]["messages"]
            if m.get("role") == "tool"
        ]
        self.assertEqual(tool_messages[0]["content"], "Error: unknown tool 'no_such_tool'.")


# =====================================================================
# Execution quotas
# =====================================================================


class TestExecutionQuotas(unittest.TestCase):
    def test_batch_of_100_executes_only_up_to_the_per_response_quota(self):
        config = _config(agent_max_tool_calls_per_response=4)
        hundred_calls = [
            _tc("search_documents", {"query": f"q{i}"}, call_id=f"c{i}")
            for i in range(100)
        ]
        retrieval = StubRetrieval(results=[[_chunk(1)]] * 100)
        gateway = FakeGateway([
            _result(tool_calls=hundred_calls),
            _result(tool_calls=[_tc("submit_answer", _answer("Done", chunk_ids=["c1"]))]),
        ])

        result = _run(_agent(gateway, retrieval, config=config))

        self.assertEqual(len(retrieval.calls), 4)
        quota_steps = [
            step for step in result.steps
            if step["metadata"].get("rejected") == "quota_exceeded"
        ]
        self.assertEqual(len(quota_steps), 96)
        self.assertTrue(all(
            "per-response" in (step["metadata"].get("error") or "")
            for step in quota_steps
        ))

    def test_per_turn_quota_binds_across_responses(self):
        config = _config(
            agent_max_tool_calls_per_response=10,
            agent_max_tool_calls_per_turn=3,
        )
        retrieval = StubRetrieval(results=[[_chunk(1)]] * 10)
        gateway = FakeGateway([
            _result(tool_calls=[
                _tc("search_documents", {"query": "a"}),
                _tc("search_documents", {"query": "b"}),
            ]),
            _result(tool_calls=[
                _tc("search_documents", {"query": "c"}),
                _tc("search_documents", {"query": "d"}),
            ]),
            _result(tool_calls=[_tc("submit_answer", _answer("Done", chunk_ids=["c1"]))]),
        ])

        result = _run(_agent(gateway, retrieval, config=config))

        # 2 + 1: the fourth dispatch of the turn is refused per-turn.
        self.assertEqual(len(retrieval.calls), 3)
        quota_steps = [
            step for step in result.steps
            if step["metadata"].get("rejected") == "quota_exceeded"
        ]
        self.assertEqual(len(quota_steps), 1)
        self.assertIn("per-turn", quota_steps[0]["metadata"]["error"])
        self.assertIn("Done", result.answer)

    def test_per_server_quota_binds_remote_calls(self):
        config = _config(
            agent_max_tool_calls_per_response=10,
            agent_max_tool_calls_per_turn=20,
            agent_max_mcp_calls_per_server=2,
        )
        client = _CountingClient("record found")
        bridge = _bridge(_mcp_entry(client=client))
        gateway = FakeGateway([
            _result(tool_calls=[
                _tc("mcp_store_read_record", {}, call_id="m1"),
                _tc("mcp_store_read_record", {"x": 1}, call_id="m2"),
                _tc("mcp_store_read_record", {"x": 2}, call_id="m3"),
            ]),
            _result(tool_calls=[_tc("submit_answer", _answer(
                "Done", evidence_call_ids=["m1", "m2"],
            ))]),
        ])

        result = _run(
            _agent(gateway, StubRetrieval(), config=config),
            query="read the store record",
            bridge=bridge,
        )

        self.assertEqual(len(client.calls), 2)
        quota_steps = [
            step for step in result.steps
            if step["metadata"].get("rejected") == "quota_exceeded"
        ]
        self.assertEqual(len(quota_steps), 1)
        self.assertIn("per-server (store)", quota_steps[0]["metadata"]["error"])
        self.assertIn("Done", result.answer)

    def test_quota_counts_dispatches_not_replays_or_rejections(self):
        config = _config(agent_max_tool_calls_per_response=2)
        retrieval = StubRetrieval(results=[[_chunk(1)]] * 4)
        gateway = FakeGateway([
            # The identical repeat replays (no dispatch), so both distinct
            # calls fit inside a per-response quota of 2.
            _result(tool_calls=[
                _tc("search_documents", {"query": "same"}, call_id="s1"),
                _tc("search_documents", {"query": "same"}, call_id="s2"),
                _tc("search_documents", {"query": "other"}, call_id="s3"),
                _tc("search_documents", {"query": "third"}, call_id="s4"),
            ]),
            _result(tool_calls=[_tc("submit_answer", _answer("Done", chunk_ids=["c1"]))]),
        ])

        result = _run(_agent(gateway, retrieval, config=config))

        self.assertEqual(len(retrieval.calls), 2)  # "same" once + one more
        self.assertIn("Done", result.answer)


# =====================================================================
# Bounded concurrency
# =====================================================================


class TestBoundedConcurrency(unittest.TestCase):
    def test_independent_read_only_calls_run_concurrently_in_provider_order(self):
        # A barrier inside search proves real concurrency: sequentially
        # executed searches would break the barrier and fail the calls.
        barrier = threading.Barrier(2, timeout=5)

        class BarrierRetrieval(StubRetrieval):
            def search(self, **kwargs):
                self.calls.append(kwargs)
                q = kwargs["keyword_query"]
                barrier.wait(timeout=5)
                if q == "first":
                    time.sleep(0.05)
                return RetrievalResult(chunks=[_chunk(1, "DocA") if q == "first" else _chunk(2, "DocB")])

        retrieval = BarrierRetrieval()
        gateway = FakeGateway([
            _result(tool_calls=[
                _tc("search_documents", {"query": "first"}, call_id="s1"),
                _tc("search_documents", {"query": "second"}, call_id="s2"),
            ]),
            _result(tool_calls=[_tc("submit_answer", _answer(
                "A and B", chunk_ids=["c1", "c2"],
            ))]),
        ])

        result = _run(_agent(gateway, retrieval))

        self.assertEqual(len(retrieval.calls), 2)
        # Provider order is preserved even though "second" finished first:
        # source 1 is the FIRST call's chunk, source 2 the second's.
        by_no = {c["source_no"]: c for c in result.turn_sources}
        self.assertEqual(by_no[1]["chunk_id"], "c1")
        self.assertEqual(by_no[2]["chunk_id"], "c2")
        self.assertEqual(result.citations[0]["chunk_ids"], ["c1"])
        self.assertEqual(result.citations[1]["chunk_ids"], ["c2"])

    def test_same_server_remote_calls_serialize(self):
        # One HTTP client per server is never shared across threads: two
        # calls to the SAME server in one batch run strictly sequentially.
        client = _CountingClient("record found", delay=0.15)
        bridge = _bridge(_mcp_entry(client=client))
        gateway = FakeGateway([
            _result(tool_calls=[
                _tc("mcp_store_read_record", {"x": 1}, call_id="m1"),
                _tc("mcp_store_read_record", {"x": 2}, call_id="m2"),
            ]),
            _result(tool_calls=[_tc("submit_answer", _answer(
                "Done", evidence_call_ids=["m1", "m2"],
            ))]),
        ])

        _run(_agent(gateway, StubRetrieval()), query="read the store record", bridge=bridge)

        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.max_active, 1)

    def test_distinct_server_remote_calls_run_concurrently(self):
        barrier = threading.Barrier(2, timeout=5)
        client = _CountingClient("record found", barrier=barrier)
        bridge = McpToolBridge(
            entries=[
                _mcp_entry(name="mcp_a_read", server="alpha", tool="read", client=client),
                _mcp_entry(name="mcp_b_read", server="beta", tool="read", client=client),
            ],
            clients=[],
            failures=[],
            tool_timeout=30.0,
        )
        gateway = FakeGateway([
            _result(tool_calls=[
                _tc("mcp_a_read", {}, call_id="m1"),
                _tc("mcp_b_read", {}, call_id="m2"),
            ]),
            _result(tool_calls=[_tc("submit_answer", _answer(
                "Done", evidence_call_ids=["m1", "m2"],
            ))]),
        ])

        result = _run(
            _agent(gateway, StubRetrieval()),
            query="read both records",
            bridge=bridge,
        )

        # Both dispatches ran (the barrier would have broken otherwise).
        self.assertEqual(len(client.calls), 2)
        self.assertIn("Done", result.answer)

    def test_control_tool_stops_the_rest_of_the_batch(self):
        # [submit_answer, search]: the trailing search must not dispatch —
        # not even on a pre-compute worker.
        retrieval = StubRetrieval(results=[[_chunk(1)]] * 2)
        gateway = FakeGateway([
            _result(tool_calls=[_tc("search_documents", {"query": "q1"})]),
            _result(tool_calls=[
                _tc("submit_answer", _answer("Final", chunk_ids=["c1"])),
                _tc("search_documents", {"query": "never executed"}),
            ]),
        ])

        result = _run(_agent(gateway, retrieval))

        self.assertEqual(len(retrieval.calls), 1)
        self.assertEqual(result.answer, "Final")


# =====================================================================
# Read memoization vs side-effect deduplication
# =====================================================================


class TestReadMemoization(unittest.TestCase):
    def test_identical_successful_reads_replay_without_redispatch(self):
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        gateway = FakeGateway([
            _result(tool_calls=[_tc("search_documents", {"query": "same"})]),
            _result(tool_calls=[_tc("search_documents", {"query": "same"})]),
            _result(tool_calls=[_tc("submit_answer", _answer("Done", chunk_ids=["c1"]))]),
        ])

        result = _run(_agent(gateway, retrieval))

        self.assertEqual(len(retrieval.calls), 1)
        duplicates = [
            step for step in result.steps
            if "duplicate execution skipped" in step.get("content", "")
        ]
        self.assertEqual(len(duplicates), 1)
        self.assertIn("Done", result.answer)

    def test_failed_reads_are_not_memoized(self):
        # An identical retry after a failure re-executes — memoizing
        # failures would swallow the retry guidance.
        class FlakyRetrieval:
            def __init__(self):
                self.fail = True
                self.calls = 0

            def search(self, **kwargs):
                self.calls += 1
                if self.fail:
                    self.fail = False  # the retry succeeds
                    raise GatewayError("embedding down")
                return RetrievalResult(chunks=[_chunk(1)])

            def list_available_documents(self, **kwargs):
                return []

        flaky = FlakyRetrieval()
        gateway = FakeGateway([
            _result(tool_calls=[_tc("search_documents", {"query": "same"})]),
            _result(tool_calls=[_tc("search_documents", {"query": "same"})]),
            _result(tool_calls=[_tc("submit_answer", _answer("Done", chunk_ids=["c1"]))]),
        ])

        result = _run(_agent(gateway, flaky))

        self.assertEqual(flaky.calls, 2)
        self.assertIn("Done", result.answer)

    def test_empty_reads_are_memoized(self):
        class EmptyRetrieval(StubRetrieval):
            def search(self, **kwargs):
                self.calls.append(kwargs)
                return RetrievalResult(chunks=[])

        retrieval = EmptyRetrieval()
        gateway = FakeGateway([
            _result(tool_calls=[_tc("search_documents", {"query": "same"})]),
            _result(tool_calls=[_tc("search_documents", {"query": "same"})]),
            _result(tool_calls=[_tc("submit_answer", {
                "status": "not_found", "blocks": [],
            })]),
        ])

        result = _run(_agent(gateway, retrieval))

        self.assertEqual(len(retrieval.calls), 1)
        self.assertIn("knowledge base", result.answer)


class TestSideEffectIdempotency(unittest.TestCase):
    def _write_bridge(self, client):
        return _bridge(
            _mcp_entry(
                name="mcp_store_write_record",
                server="store",
                tool="write_record",
                schema={
                    "type": "object",
                    "properties": {
                        "payload": {"type": "string"},
                        "idempotency_key": {"type": "string"},
                    },
                },
                client=client,
            ),
            policy="all",
        )

    _WRITE_QUERY = "write the store record"

    def test_write_without_idempotency_key_is_rejected_before_dispatch(self):
        client = _CountingClient("written")
        bridge = self._write_bridge(client)
        gateway = FakeGateway([
            _result(tool_calls=[_tc("mcp_store_write_record", {"payload": "x"})]),
            # Nothing executed, so no evidence exists: the honest scripted
            # continuation is a clarification, not a grounded submit.
            _result(tool_calls=[_tc("ask_user", {
                "question": "Should I write the record?",
                "reason": "missing_target",
            })]),
        ])

        result = _run(
            _agent(gateway, StubRetrieval()),
            query=self._WRITE_QUERY,
            bridge=bridge,
        )

        self.assertEqual(client.calls, [])
        rejected = [
            step for step in result.steps
            if step["metadata"].get("rejected") == "invalid_arguments"
        ]
        self.assertEqual(len(rejected), 1)
        self.assertIn("idempotency_key", rejected[0]["metadata"]["error"])
        self.assertEqual(result.needs_info, "Should I write the record?")

    def test_same_key_executes_exactly_once_within_a_turn(self):
        client = _CountingClient("written ok")
        bridge = self._write_bridge(client)
        same_args = {"payload": "x", "idempotency_key": "key-1"}
        gateway = FakeGateway([
            _result(tool_calls=[_tc("mcp_store_write_record", same_args, call_id="w1")]),
            _result(tool_calls=[_tc("mcp_store_write_record", same_args, call_id="w2")]),
            _result(tool_calls=[_tc("submit_answer", _answer(
                "Wrote the record.", evidence_call_ids=["w1"],
            ))]),
        ])

        conversation_id = f"conv-{uuid.uuid4()}"
        result = _run(
            _agent(gateway, StubRetrieval()),
            query=self._WRITE_QUERY,
            bridge=bridge,
            conversation_id=conversation_id,
        )

        # Exactly ONE dispatch; the replay never reached the server.
        self.assertEqual(len(client.calls), 1)
        self.assertIn("Wrote the record.", result.answer)
        self.assertEqual(result.status, "complete")

        duplicates = [
            step for step in result.steps
            if "duplicate execution skipped" in step.get("content", "")
        ]
        self.assertEqual(len(duplicates), 1)

    def test_same_key_executes_once_across_turns(self):
        # A client retry landing on the same conversation must not repeat
        # the effect: the ledger is keyed by (scope, tool, key).
        client = _CountingClient("written ok")
        bridge = self._write_bridge(client)
        same_args = {"payload": "x", "idempotency_key": "key-turn"}
        conversation_id = f"conv-{uuid.uuid4()}"

        first = _run(
            _agent(FakeGateway([
                _result(tool_calls=[_tc("mcp_store_write_record", same_args, call_id="w1")]),
                _result(tool_calls=[_tc("submit_answer", _answer(
                    "first", evidence_call_ids=["w1"],
                ))]),
            ]), StubRetrieval()),
            query=self._WRITE_QUERY,
            bridge=bridge,
            conversation_id=conversation_id,
        )
        second = _run(
            _agent(FakeGateway([
                _result(tool_calls=[_tc("mcp_store_write_record", same_args, call_id="w1")]),
                _result(tool_calls=[_tc("submit_answer", _answer(
                    "second", evidence_call_ids=["w1"],
                ))]),
            ]), StubRetrieval()),
            query=self._WRITE_QUERY,
            bridge=bridge,
            conversation_id=conversation_id,
        )

        self.assertEqual(len(client.calls), 1)
        self.assertIn("first", first.answer)
        self.assertIn("second", second.answer)

    def test_timed_out_write_reports_unknown_effect_and_forbids_retry(self):
        client = _CountingClient(
            fail_with=McpToolError("MCP tool timed out after 30s"),
        )
        bridge = self._write_bridge(client)
        gateway = FakeGateway([
            _result(tool_calls=[_tc("mcp_store_write_record", {
                "payload": "x", "idempotency_key": "key-t",
            }, call_id="w1")]),
            _result(tool_calls=[_tc("reply_conversationally", {
                "message": "uncertain",
            })]),
        ])

        result = _run(
            _agent(gateway, StubRetrieval()),
            query=self._WRITE_QUERY,
            bridge=bridge,
        )

        self.assertIn("uncertain", result.answer)
        self.assertEqual(len(client.calls), 1)
        tool_messages = [
            m for m in gateway.complete_calls[1]["messages"]
            if m.get("role") == "tool"
        ]
        self.assertTrue(any(
            "UNKNOWN" in m["content"] and "do not retry" in m["content"]
            for m in tool_messages
        ), tool_messages)

    def test_read_policy_tools_do_not_require_a_key(self):
        client = _CountingClient("record found")
        bridge = _bridge(_mcp_entry(client=client), policy="read_only")
        gateway = FakeGateway([
            _result(tool_calls=[_tc("mcp_store_read_record", {"id": 7})]),
            _result(tool_calls=[_tc("submit_answer", _answer(
                "read it", evidence_call_ids=["call_mcp_store_read_record"],
            ))]),
        ])

        result = _run(
            _agent(gateway, StubRetrieval()),
            query="read the store record",
            bridge=bridge,
        )

        self.assertEqual(len(client.calls), 1)
        self.assertIn("read it", result.answer)


# =====================================================================
# Typed evidence status (no rendered-string sniffing)
# =====================================================================


class TestTypedEvidenceStatus(unittest.TestCase):
    def test_successful_result_containing_the_word_error_is_still_success(self):
        # Regression: the old string sniffer classified any result
        # containing '"error"' as failed — a successful payload merely
        # mentioning the token must count as checked evidence.
        retrieval = StubRetrieval()
        gateway = FakeGateway([
            _result(tool_calls=[_tc("query_data", {
                "sql": "SELECT payload FROM scoped_documents LIMIT 1",
            }, call_id="q1")]),
            _result(tool_calls=[_tc("submit_answer", _answer(
                "The record mentions an error code path.",
                evidence_call_ids=["q1"],
            ))]),
        ])

        with patch(
            "services.ai.rag.sql_tool.run_scoped_query",
            return_value=SimpleNamespace(
                rows=[{"payload": 'the word "error" appears here'}],
                row_count=1,
                truncated=False,
            ),
        ):
            result = _run(_agent(gateway, retrieval))

        self.assertIn("error code path", result.answer)
        self.assertEqual(result.status, "complete")

    def test_uncited_answer_after_search_is_rejected_and_must_cite_chunks(self):
        # GROUNDING: a block with no valid chunk/evidence reference is never
        # rendered. After a document search there is no auto-attribution
        # escape hatch — the model must cite the retrieved chunk ids.
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        gateway = FakeGateway([
            _result(tool_calls=[_tc("search_documents", {"query": "q"})]),
            _result(tool_calls=[_tc("submit_answer", _answer(
                "The notice period is 90 days.",
            ))]),
            _result(tool_calls=[_tc("submit_answer", _answer(
                "The notice period is 30 days.", chunk_ids=["c1"],
            ))]),
        ])

        result = _run(_agent(gateway, retrieval))

        self.assertNotIn("90 days", result.answer)
        self.assertIn("30 days", result.answer)
        self.assertEqual(result.citations[0]["chunk_ids"], ["c1"])
        nudge = gateway.complete_calls[2]["messages"][-1]
        self.assertEqual(nudge["role"], "tool")
        self.assertIn("valid evidence", nudge["content"])

    def test_search_failure_records_failed_evidence(self):
        class FailingRetrieval(StubRetrieval):
            def search(self, **kwargs):
                self.calls.append(kwargs)
                raise GatewayError("embedding provider down")

        retrieval = FailingRetrieval()
        gateway = FakeGateway([
            _result(tool_calls=[_tc("search_documents", {"query": "q"})]),
            # ask_user(user_specific_information) must be refused: the only
            # checked evidence this turn FAILED.
            _result(tool_calls=[_tc("ask_user", {
                "question": "Which fiscal year?",
                "reason": "user_specific_information",
            })]),
            _result(tool_calls=[_tc("reply_conversationally", {
                "message": "Sorry, the search backend is unavailable.",
            })]),
        ])

        result = _run(_agent(gateway, retrieval), query="thanks for the help")

        # The failed search is typed evidence "failed": the ask_user gate
        # refuses user_specific_information without checked evidence, and
        # the conversational fallback ends the turn.
        self.assertIsNone(result.needs_info)
        self.assertIn("search backend", result.answer)


# =====================================================================
# Strict schemas: built-ins + bounded remote JSON Schema
# =====================================================================


class TestSchemaValidation(unittest.TestCase):
    def setUp(self):
        self.registry = build_builtin_registry(AIConfig())

    def _validate(self, tool, args):
        return self.registry[tool].validate_arguments(args)

    def test_search_args_valid(self):
        args = self._validate("search_documents", {
            "query": "notice period",
            "document_ids": ["00000000-0000-0000-0000-000000000001"],
        })
        self.assertEqual(args["query"], "notice period")
        self.assertEqual(
            args["document_ids"], ["00000000-0000-0000-0000-000000000001"]
        )

    def test_search_args_extra_keys_rejected(self):
        with self.assertRaises(ToolContractError):
            self._validate("search_documents", {"query": "q", "nope": 1})

    def test_search_args_invalid_uuid_rejected(self):
        with self.assertRaises(ToolContractError) as raised:
            self._validate("search_documents", {"query": "q", "document_ids": ["zzz"]})
        # An invalid reference is a rejected call, never a widened scope.
        self.assertIn("document_ids", str(raised.exception))

    def test_search_args_document_ids_bounded(self):
        ids = ["00000000-0000-0000-0000-000000000001"] * 51
        with self.assertRaises(ToolContractError):
            self._validate("search_documents", {"query": "q", "document_ids": ids})

    def test_ask_user_reason_enum_enforced(self):
        ok = self._validate("ask_user", {"question": "q", "reason": "missing_target"})
        self.assertEqual(ok["reason"], "missing_target")
        with self.assertRaises(ToolContractError):
            self._validate("ask_user", {"question": "q"})
        with self.assertRaises(ToolContractError):
            self._validate("ask_user", {"question": "q", "reason": "whatever"})

    def test_submit_answer_typed_contract_rejects_legacy_and_empty_payloads(self):
        with self.assertRaises(ToolContractError):
            self._validate("submit_answer", {"answer": "a"})
        with self.assertRaises(ToolContractError):
            self._validate("submit_answer", {
                "status": "answered",
                "blocks": [{"markdown": "", "document_chunk_ids": []}],
            })
        ok = self._validate("submit_answer", _answer("grounded text", chunk_ids=["c1"]))
        self.assertEqual(ok["status"], "answered")
        self.assertEqual(ok["blocks"][0]["document_chunk_ids"], ["c1"])

    def test_compare_versions_scope_bounded(self):
        with self.assertRaises(ToolContractError):
            self._validate("compare_document_versions", {
                "document_ref": "doc",
                "scope": ["a", "b", "c", "d", "e", "f"],
            })

    def test_remote_schema_required_and_types(self):
        spec = build_remote_tool_spec(
            name="mcp_x_get",
            server="x",
            tool="get",
            input_schema={
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "required": ["id"],
                "additionalProperties": False,
            },
            policy="read_only",
            tool_timeout=30.0,
        )
        self.assertEqual(spec.validate_arguments({"id": 7}), {"id": 7})
        with self.assertRaises(ToolContractError):
            spec.validate_arguments({"id": "not-an-int"})
        with self.assertRaises(ToolContractError):
            spec.validate_arguments({})
        with self.assertRaises(ToolContractError):
            spec.validate_arguments({"id": 1, "extra": True})

    def test_bounded_validator_handles_nested_schemas(self):
        schema = {
            "type": "object",
            "properties": {
                "filters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"kind": {"enum": ["a", "b"]}},
                        "required": ["kind"],
                    },
                }
            },
        }
        self.assertEqual(validate_against_schema({"filters": [{"kind": "a"}]}, schema), [])
        self.assertTrue(validate_against_schema({"filters": [{"kind": "z"}]}, schema))

    def test_bounded_validator_fails_closed_on_runaway_depth(self):
        schema: dict = {}
        node = schema
        for _ in range(80):
            node["type"] = "object"
            node["properties"] = {"a": {}}
            node = node["properties"]["a"]
        # A deep INSTANCE walked against the deep schema blows past the
        # validation-depth bound and fails closed.
        instance: dict = {}
        cursor = instance
        for _ in range(80):
            cursor["a"] = {}
            cursor = cursor["a"]
        errors = validate_against_schema(instance, schema)
        self.assertTrue(any("too complex" in e for e in errors))

    def test_bounded_validator_rejects_missing_or_non_object_schema(self):
        self.assertTrue(validate_against_schema({}, None))
        self.assertTrue(validate_against_schema({}, {}))

    def test_spec_declares_execution_contract_fields(self):
        spec = self.registry["search_documents"]
        self.assertTrue(spec.read_only)
        self.assertTrue(spec.parallel_safe)
        self.assertEqual(spec.idempotency_policy, "idempotent")
        self.assertGreater(spec.max_args_bytes, 0)
        self.assertGreater(spec.max_result_bytes, 0)
        self.assertEqual(spec.required_permission, "documents:read")

        write = build_remote_tool_spec(
            name="mcp_x_put",
            server="x",
            tool="put",
            input_schema={"type": "object"},
            policy="all",
            tool_timeout=30.0,
        )
        self.assertFalse(write.read_only)
        self.assertFalse(write.parallel_safe)
        self.assertEqual(write.idempotency_policy, "requires_key")


class TestExecutorPlanning(unittest.TestCase):
    """Unit-level planning behavior on top of the registry."""

    def _executor(self, **quota_kwargs):
        registry = build_builtin_registry(AIConfig())
        defaults = dict(
            per_response=4,
            per_turn=16,
            per_server=6,
        )
        defaults.update(quota_kwargs)
        return ToolExecutor(
            registry=registry,
            quota=ToolQuota(**defaults),
            ledger=SideEffectLedger(scope_id=f"test-{uuid.uuid4()}"),
        )

    def test_plan_preserves_provider_order(self):
        executor = self._executor()
        planned = executor.plan([
            _tc("search_documents", {"query": "a"}, call_id="1"),
            _tc("list_documents", {}, call_id="2"),
        ])
        self.assertEqual([c.disposition for c in planned], [EXECUTE, EXECUTE])
        self.assertEqual([c.tool_call_id for c in planned], ["1", "2"])
        self.assertEqual([c.index for c in planned], [0, 1])

    def test_plan_rejects_malformed_json_without_args(self):
        executor = self._executor()
        planned = executor.plan([_tc("search_documents", '{"query": "trunc')])
        self.assertEqual(planned[0].disposition, REJECTED)
        self.assertIs(planned[0].error.type, ErrorType.INVALID_JSON)
        self.assertEqual(planned[0].args, {})

    def test_plan_marks_truncated_response_wholesale(self):
        executor = self._executor()
        planned = executor.plan(
            [_tc("search_documents", {"query": "a"}), _tc("list_documents", {})],
            truncated_response=True,
        )
        self.assertEqual(len(planned), 2)
        self.assertTrue(all(
            c.disposition == REJECTED
            and c.error.type is ErrorType.TRUNCATED_RESPONSE
            for c in planned
        ))

    def test_plan_duplicate_detection_for_reads(self):
        executor = self._executor()
        call = _tc("search_documents", {"query": "a"}, call_id="1")
        first = executor.plan([call])
        executor.memoize(
            first[0],
            MemoEntry(
                tool_call_id="1",
                result_text="cached",
                evidence={"evidence_type": "document_search"},
                status="success",
            ),
        )
        second = executor.plan([_tc("search_documents", {"query": "a"}, call_id="2")])
        self.assertEqual(second[0].disposition, DUPLICATE)
        self.assertEqual(second[0].replay["result_text"], "cached")

    def test_run_concurrent_preserves_call_index_keys_and_reraises(self):
        executor = self._executor()
        registry = build_builtin_registry(AIConfig())

        calls = [
            PlannedCall(index=0, tool_call_id="1", name="search_documents"),
            PlannedCall(index=1, tool_call_id="2", name="search_documents"),
        ]
        results = executor.run_concurrent([
            (calls[0], lambda: ToolResult.success({"i": 0})),
            (calls[1], lambda: ToolResult.success({"i": 1})),
        ])
        self.assertEqual(results[0].data["i"], 0)
        self.assertEqual(results[1].data["i"], 1)

        class Boom(RuntimeError):
            pass

        with self.assertRaises(Boom):
            executor.run_concurrent([
                (calls[0], lambda: (_ for _ in ()).throw(Boom("worker bug"))),
                (calls[1], lambda: ToolResult.success({"i": 1})),
            ])


# =====================================================================
# Collision-proof MCP naming
# =====================================================================


class TestMcpNameCollisions(unittest.TestCase):
    def test_sanitizer_separator_ambiguity_is_disambiguated(self):
        self.assertNotEqual(
            _openai_tool_name("a", "b_c"),
            _openai_tool_name("a_b", "c"),
        )
        self.assertNotEqual(
            _openai_tool_name("srv", "tool one"),
            _openai_tool_name("srv tool", "one"),
        )

    def test_names_stay_within_the_openai_limit(self):
        name = _openai_tool_name("s" * 80, "t" * 200)
        self.assertLessEqual(len(name), 64)
        self.assertRegex(name, r"^[A-Za-z0-9_-]+$")

    def test_bridge_fails_closed_on_duplicate_names(self):
        entry_left = {
            "openai_name": "mcp_same_name",
            "server": "a",
            "tool": "x",
            "description": "left",
            "input_schema": {"type": "object", "properties": {}},
        }
        entry_right = {
            "openai_name": "mcp_same_name",
            "server": "b",
            "tool": "y",
            "description": "right",
            "input_schema": {"type": "object", "properties": {}},
        }
        bridge = McpToolBridge(
            entries=[entry_left, entry_right],
            clients=[],
            failures=[],
            tool_timeout=30.0,
        )
        # Fail closed: the conflicting name is dropped entirely, never
        # silently aliased to one tool's dispatch.
        self.assertEqual(bridge.entries, [])
        self.assertFalse(bridge.healthy)
        self.assertFalse(bridge.knows("mcp_same_name"))

    def test_bridge_dedupes_identical_entries(self):
        entry = {
            "openai_name": "mcp_store_read",
            "server": "store",
            "tool": "read",
            "description": "Read",
            "input_schema": {"type": "object", "properties": {}},
        }
        bridge = McpToolBridge(
            entries=[dict(entry), dict(entry)],
            clients=[],
            failures=[],
            tool_timeout=30.0,
        )
        self.assertEqual(len(bridge.entries), 1)
        self.assertTrue(bridge.knows("mcp_store_read"))


# =====================================================================
# Tool-embedding sync: complete catalogs only, real outcomes
# =====================================================================


def _row(server, openai_name, sha, model="embed-model", embedding=None):
    return SimpleNamespace(
        server=server,
        openai_name=openai_name,
        tool=openai_name.replace("mcp_", "", 1),
        description_sha=sha,
        model_name=model,
        embedding=embedding or [0.1, 0.2],
        modifiedBy=None,
    )


class _FakeSyncDb:
    def __init__(self, rows):
        self.rows = list(rows)
        self.added: list = []
        self.deleted: list = []
        self.commits = 0
        self.rollbacks = 0

    def execute(self, stmt):
        db = self

        class _Result:
            def scalars(self):
                return self

            def all(self):
                return list(db.rows)

        return _Result()

    def add(self, row):
        self.added.append(row)

    def delete(self, row):
        self.rows.remove(row)
        self.deleted.append(row)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _entry(server, openai_name, tool, description):
    return {
        "server": server,
        "openai_name": openai_name,
        "tool": tool,
        "description": description,
    }


class TestEmbeddingSyncOutcomes(unittest.TestCase):
    def _vectors(self, texts):
        return [[0.05, 0.1, 0.15] for _ in texts]

    def test_complete_catalog_embeds_and_prunes(self):
        from services.mcp_tool_embeddings import sync_tool_embeddings

        db = _FakeSyncDb([
            _row("oldsrv", "mcp_old_gone", "sha-old"),
        ])
        outcome = sync_tool_embeddings(
            db,
            user_id=uuid.uuid4(),
            entries=[_entry("store", "mcp_store_read", "read", "Read a record")],
            embed_fn=lambda t: [0.1, 0.2, 0.3],
            embed_batch_fn=self._vectors,
            model_name="embed-model",
            active_servers={"store"},
        )
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.embedded, 1)
        self.assertEqual(outcome.pruned, 1)
        self.assertEqual(len(db.added), 1)
        self.assertEqual(db.commits, 1)

    def test_partial_catalog_never_prunes(self):
        from services.mcp_tool_embeddings import sync_tool_embeddings

        db = _FakeSyncDb([
            _row("store", "mcp_store_never_seen", "sha-kept"),
        ])
        outcome = sync_tool_embeddings(
            db,
            user_id=uuid.uuid4(),
            entries=[],  # partial: this server's tools were never enumerated
            embed_fn=lambda t: [0.1, 0.2, 0.3],
            embed_batch_fn=self._vectors,
            model_name="embed-model",
            active_servers={"store"},
            prune_allowed=False,
        )
        # Rows for tools the catalogue never saw stay; the outcome is not a
        # fully successful sync.
        self.assertTrue(outcome.ok)
        self.assertFalse(outcome.pruned_allowed)
        self.assertEqual(outcome.pruned, 0)
        self.assertEqual(db.deleted, [])

    def test_malformed_embedding_batch_fails_closed(self):
        from services.mcp_tool_embeddings import sync_tool_embeddings

        entries = [
            _entry("store", "mcp_store_a", "a", "A"),
            _entry("store", "mcp_store_b", "b", "B"),
        ]
        cases = [
            lambda texts: [],                                   # wrong count
            lambda texts: [[0.1]],                              # inconsistent dims
            lambda texts: [[float("nan")] for _ in texts],       # non-finite
            lambda texts: [[] for _ in texts],                   # empty vectors
        ]
        for batch in cases:
            db = _FakeSyncDb([])
            outcome = sync_tool_embeddings(
                db,
                user_id=uuid.uuid4(),
                entries=entries,
                embed_fn=lambda t: [0.1],
                embed_batch_fn=batch,
                model_name="embed-model",
                active_servers={"store"},
            )
            self.assertFalse(outcome.ok, batch)
            self.assertEqual(db.added, [])
            self.assertGreaterEqual(db.rollbacks, 1)

    def test_failed_read_does_not_report_success(self):
        from services.mcp_tool_embeddings import sync_tool_embeddings

        db = _FakeSyncDb([])
        outcome = sync_tool_embeddings(
            db,
            user_id=uuid.uuid4(),
            entries=[_entry("store", "mcp_store_a", "a", "A")],
            embed_fn=lambda t: (_ for _ in ()).throw(RuntimeError("provider down")),
            embed_batch_fn=None,
            model_name="embed-model",
            active_servers={"store"},
        )
        self.assertFalse(outcome.ok)
        self.assertEqual(db.added, [])


class TestUserSyncCompletenessGates(unittest.TestCase):
    """mcp_service.sync_user_tool_embeddings: a partial discovery never
    prunes and never reports a successful sync."""

    def _user(self):
        return SimpleNamespace(
            id=uuid.uuid4(),
            mcp_enabled=True,
            mcp_config={"mcpServers": {"store": {"url": "https://tools.example.com/store"}}},
            tool_calling_enabled=True,
        )

    def _sync(self, bridge, sync_mock):
        """Run sync_user_tool_embeddings with the gateway/config seams
        patched and the given bridge, returning its boolean outcome."""
        import contextlib
        from services.mcp_service import sync_user_tool_embeddings

        ai_config = SimpleNamespace(
            mcp_connect_timeout=6.0,
            mcp_tool_timeout=30.0,
            mcp_max_tools=64,
            mcp_tool_policy="read_only",
            mcp_read_only_tool_allowlist=frozenset(),
            mcp_read_only_unannotated_tool_allowlist=frozenset(),
            mcp_catalog_ttl_seconds=1800,
            embedding_timeout=60.0,
            embedding_dimensions=3,
            embedding_model="embed-model",
        )
        user = self._user()
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch("services.mcp_gateway.build_mcp_bridge", return_value=bridge)
            )
            stack.enter_context(
                patch("services.ai.config.get_ai_config", return_value=ai_config)
            )
            stack.enter_context(
                patch(
                    "services.ai.gateways.registry.build_generation_gateway",
                    return_value=None,
                )
            )
            stack.enter_context(
                patch("services.mcp_tool_embeddings.sync_tool_embeddings", new=sync_mock)
            )
            return sync_user_tool_embeddings(db=None, user=user)

    def test_discovery_failure_skips_sync_entirely(self):
        bridge = SimpleNamespace(
            failures=["dead: connection refused"],
            entries=[],
            catalog_truncated=False,
            close=lambda: None,
        )
        sync_mock = Mock()
        synced = self._sync(bridge, sync_mock)
        self.assertFalse(synced)
        sync_mock.assert_not_called()

    def test_truncated_catalog_syncs_without_pruning_and_reports_failure(self):
        from services.mcp_tool_embeddings import EmbeddingSyncOutcome

        bridge = SimpleNamespace(
            failures=[],
            entries=[_entry("store", "mcp_store_read", "read", "Read")],
            catalog_truncated=True,
            close=lambda: None,
        )
        sync_mock = Mock(return_value=EmbeddingSyncOutcome(ok=True, pruned_allowed=False))
        synced = self._sync(bridge, sync_mock)
        self.assertFalse(synced)
        sync_mock.assert_called_once()
        self.assertFalse(sync_mock.call_args.kwargs["prune_allowed"])

    def test_complete_catalog_reports_real_success(self):
        from services.mcp_tool_embeddings import EmbeddingSyncOutcome

        bridge = SimpleNamespace(
            failures=[],
            entries=[_entry("store", "mcp_store_read", "read", "Read")],
            catalog_truncated=False,
            close=lambda: None,
        )
        sync_mock = Mock(return_value=EmbeddingSyncOutcome(ok=True, pruned_allowed=True))
        synced = self._sync(bridge, sync_mock)
        self.assertTrue(synced)
        sync_mock.assert_called_once()
        self.assertTrue(sync_mock.call_args.kwargs["prune_allowed"])


# =====================================================================
# Diff tool-result bounding keeps the payload valid JSON
# =====================================================================


class TestDiffPayloadBounding(unittest.TestCase):
    def test_small_diff_untouched(self):
        from services.version_diff.service import bound_diff_result

        diff = {
            "summary": {"added": 1},
            "added": [{"text_excerpt": "New clause"}],
        }
        bounded = bound_diff_result(diff, 24_000)
        self.assertEqual(bounded, diff)
        self.assertNotIn("truncated", bounded)

    def test_large_diff_trimmed_to_valid_json_with_flag(self):
        from services.version_diff.service import bound_diff_result

        diff = {
            "from_version": "v1",
            "to_version": "v2",
            "summary": {"added": 400, "removed": 400},
            "added": [
                {"text_excerpt": "Added section " + "x" * 200} for _ in range(400)
            ],
            "removed": [
                {"text_excerpt": "Removed section " + "y" * 200} for _ in range(400)
            ],
        }
        bounded = bound_diff_result(diff, 24_000)
        serialized = json.dumps(bounded, ensure_ascii=False)
        self.assertLessEqual(len(serialized), 24_000)
        # The trimmed payload is still VALID JSON (never a mid-escape slice).
        json.loads(serialized)
        self.assertTrue(bounded["truncated"])
        self.assertIn("truncation_note", bounded)
        # Metadata survives so the model can still describe the change.
        self.assertEqual(bounded["summary"], diff["summary"])


if __name__ == "__main__":
    unittest.main()
