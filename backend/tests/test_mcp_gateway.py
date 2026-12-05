"""Unit tests for the MCP tool bridge and its agent-loop integration."""

import json
import unittest
from types import SimpleNamespace

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai.config import AIConfig
from services.ai.gateways.base import GenerationResult
from services.ai.rag.agent import AgenticRagService
from services.ai.tokens import PromptBudget
from services.mcp_gateway import McpToolBridge, _openai_tool_name, build_mcp_bridge
from services.mcp_client import McpError, McpToolError

# Shared fixtures: import robust to BOTH discovery modes (package `tests.*`
# when backend/tests has __init__.py; top-level modules otherwise).
try:
    from tests.test_rag_guardrails import (
        NOT_FOUND_ANSWER,
        _agent,
        _chunk,
        _result,
        _run,
        _tool_call,
    )
    from tests.test_mcp_config import GOOD as _GOOD_CONFIG  # noqa: F401
except ImportError:  # top-level discovery (no tests package on sys.path)
    from test_rag_guardrails import (  # type: ignore
        NOT_FOUND_ANSWER,
        _agent,
        _chunk,
        _result,
        _run,
        _tool_call,
    )
    from test_mcp_config import GOOD as _GOOD_CONFIG  # type: ignore  # noqa: F401


def _bridge(entries=None, failures=None):
    return McpToolBridge(
        entries=entries if entries is not None else [
            {
                "openai_name": "mcp_github_list_prs",
                "server": "github",
                "tool": "list_prs",
                "description": "List open pull requests",
                "input_schema": {"type": "object", "properties": {}},
                "client": SimpleNamespace(call_tool=lambda name, args: "PR #12: Fix login"),
            }
        ],
        clients=[],
        failures=failures or [],
        tool_timeout=30.0,
    )


class TestOpenaiToolName(unittest.TestCase):
    def test_simple(self):
        self.assertEqual(_openai_tool_name("github", "list_prs"), "mcp_github_list_prs")

    def test_sanitizes_special_chars(self):
        self.assertEqual(_openai_tool_name("a.b", "x/y"), "mcp_a_b_x_y")

    def test_long_name_hashed_within_limit(self):
        name = _openai_tool_name("s" * 40, "t" * 80)
        self.assertLessEqual(len(name), 64)
        self.assertTrue(name.startswith("mcp_"))

    def test_distinct_long_names_do_not_collide(self):
        a = _openai_tool_name("srv", "t" * 60 + "A")
        b = _openai_tool_name("srv", "t" * 60 + "B")
        self.assertNotEqual(a, b)


class TestBuildBridge(unittest.TestCase):
    def test_none_config(self):
        bridge = build_mcp_bridge(None)
        self.assertFalse(bridge.healthy)
        self.assertEqual(bridge.openai_tools(), [])

    def test_fault_isolated_servers(self):
        from services.mcp_service import McpConfig, McpServerSpec

        config = McpConfig(servers=[
            McpServerSpec(name="good", url="https://good.example.com"),
            McpServerSpec(name="dead", url="https://dead.example.com"),
        ])

        class FakeClient:
            def __init__(self, url, headers=None, transport="http", **kw):
                self.url = url

            def connect(self):
                if "dead" in self.url:
                    raise McpError("connection refused")

            def list_tools(self):
                return [
                    {"name": "do_thing", "description": "Does a thing",
                     "inputSchema": {"type": "object", "properties": {}},
                     "annotations": {"readOnlyHint": True}},
                    {"name": "delete_thing", "description": "Destroys a thing",
                     "inputSchema": {"type": "object", "properties": {}}},
                ]

            def close(self):
                pass

        import services.mcp_gateway as gw
        orig = gw.McpServerClient
        gw.McpServerClient = FakeClient
        try:
            bridge = build_mcp_bridge(config)
            # "all" policy exposes write tools too
            bridge_all = build_mcp_bridge(config, policy="all")
        finally:
            gw.McpServerClient = orig

        self.assertTrue(bridge.healthy)
        self.assertEqual(bridge.failures, ["dead: connection refused"])
        # read_only policy: only the annotated read-only tool is exposed
        self.assertEqual([e["openai_name"] for e in bridge.entries], ["mcp_good_do_thing"])
        self.assertEqual(len(bridge.openai_tools()), 1)
        self.assertEqual(bridge.openai_tools()[0]["function"]["parameters"]["type"], "object")

        # "all" policy exposes write tools too
        self.assertEqual(len(bridge_all.entries), 2)


class TestCircuitBreaker(unittest.TestCase):
    def _flaky_bridge(self):
        calls = {"n": 0}

        class Client:
            def call_tool(self, name, args):
                calls["n"] += 1
                raise McpToolError("HTTP 400 from MCP server")

        entry = {
            "openai_name": "mcp_aws_search",
            "server": "aws-docs",
            "tool": "search",
            "description": "search",
            "input_schema": {"type": "object", "properties": {}},
            "client": Client(),
        }
        second = {
            "openai_name": "mcp_deepwiki_ask",
            "server": "deepwiki",
            "tool": "ask",
            "description": "ask",
            "input_schema": {"type": "object", "properties": {}},
            "client": Client(),
        }
        return McpToolBridge(entries=[entry, second], clients=[], failures=[], tool_timeout=30.0), calls

    def test_broken_server_drops_from_surface(self):
        bridge, calls = self._flaky_bridge()
        for _ in range(3):
            with self.assertRaises(McpToolError):
                bridge.call("mcp_aws_search", {})
        # circuit open: server's tools vanish and it is no longer "known"
        self.assertFalse(bridge.knows("mcp_aws_search"))
        names = {t["function"]["name"] for t in bridge.openai_tools()}
        self.assertNotIn("mcp_aws_search", names)
        self.assertIn("mcp_deepwiki_ask", names)

    def test_other_server_unaffected(self):
        bridge, calls = self._flaky_bridge()
        with self.assertRaises(McpToolError):
            bridge.call("mcp_aws_search", {})
        self.assertTrue(bridge.knows("mcp_deepwiki_ask"))


class TestAgentMcpIntegration(unittest.TestCase):
    def test_mcp_tool_call_flows_through_loop(self):
        bridge = _bridge()
        gateway = _FakeRecordingGateway([
            _result(tool_calls=[_tool_call("mcp_github_list_prs", {})]),
            _result(tool_calls=[_tool_call("submit_answer", {"answer": "PR #12 is open [1]"})]),
        ])
        retrieval = _RecordingRetrieval()
        config = AIConfig()
        result = AgenticRagService(
            config=config, gateway=gateway, retrieval=retrieval, history=SimpleNamespace(),
        ).run_turn(
            conversation=SimpleNamespace(organization_id="o", workspace_id=None, user_id="u"),
            recent_turns=[], older_summary="", standalone="any open PRs?",
            budget=PromptBudget.resolve(config), document_ids=None,
            query="any open PRs?", mcp_bridge=bridge,
        )
        self.assertIn("PR #12", result.answer)
        # MCP attribution footer is appended for MCP-grounded answers
        self.assertIn("generated using MCP data from github", result.answer)

        mcp_calls = [s for s in result.steps if s["metadata"].get("tool") == "mcp"]
        self.assertEqual(len(mcp_calls), 2)  # TOOL_CALL + TOOL_RESULT audit rows
        self.assertEqual(mcp_calls[0]["metadata"]["mcp_server"], "github")

        # The gateway saw the MCP tool schema alongside the built-ins.
        sent_tools = gateway.complete_calls[0]["tools"]
        names = {t["function"]["name"] for t in sent_tools}
        self.assertIn("mcp_github_list_prs", names)
        self.assertIn("search_documents", names)

        # The system prompt mentions the MCP surface.
        self.assertIn("MCP integrations", gateway.complete_calls[0]["system"])

    def test_mcp_server_failure_is_recoverable(self):
        class ExplodingBridge:
            healthy = True
            server_names = ["github"]
            entries = [{"openai_name": "mcp_github_x", "server": "github", "tool": "x"}]

            def openai_tools(self):
                return [{"type": "function", "function": {
                    "name": "mcp_github_x", "description": "x",
                    "parameters": {"type": "object", "properties": {}}}}]

            def knows(self, name):
                return name == "mcp_github_x"

            def describe_call(self, name, args):
                return {"tool": "mcp", "mcp_server": "github", "mcp_tool": "x", "arguments": args}

            def call(self, name, args):
                raise McpToolError("server exploded")

            def close(self):
                pass

        gateway = _FakeRecordingGateway([
            _result(tool_calls=[_tool_call("mcp_github_x", {})]),
            _result(tool_calls=[_tool_call("submit_answer", {"answer": "fell back"})]),
        ])
        retrieval = _RecordingRetrieval()
        config = AIConfig()
        result = AgenticRagService(
            config=config, gateway=gateway, retrieval=retrieval, history=SimpleNamespace(),
        ).run_turn(
            conversation=SimpleNamespace(organization_id="o", workspace_id=None, user_id="u"),
            recent_turns=[], older_summary="", standalone="q",
            budget=PromptBudget.resolve(config), document_ids=None,
            query="q", mcp_bridge=ExplodingBridge(),
        )
        self.assertEqual(result.answer, "fell back")
        # failed MCP calls must NOT earn the attribution footer
        self.assertNotIn("generated using MCP data", result.answer)

    def test_mcp_result_counts_as_ask_user_evidence(self):
        # After a successful MCP call, ask_user is legitimate without any
        # document search (previously the gate demanded search_documents).
        gateway = _FakeRecordingGateway([
            _result(tool_calls=[_tool_call("mcp_github_list_prs", {})]),
            _result(tool_calls=[_tool_call("ask_user", {
                "question": "Which repository should I filter to?",
                "partial_answer": "Open PRs: PR #12: Fix login",
            })]),
        ])
        retrieval = _RecordingRetrieval()
        config = AIConfig()
        result = AgenticRagService(
            config=config, gateway=gateway, retrieval=retrieval, history=SimpleNamespace(),
        ).run_turn(
            conversation=SimpleNamespace(organization_id="o", workspace_id=None, user_id="u"),
            recent_turns=[], older_summary="", standalone="any open PRs?",
            budget=PromptBudget.resolve(config), document_ids=None,
            query="any open PRs?", mcp_bridge=_bridge(),
        )
        self.assertEqual(result.needs_info, "Which repository should I filter to?")
        self.assertIn("PR #12", result.answer)  # partial answer preserved

    def test_no_bridge_runs_as_before(self):
        gateway = _FakeRecordingGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q"})]),
            _result(tool_calls=[_tool_call("submit_answer", {"answer": "from docs [1]"})]),
        ])
        retrieval = _RecordingRetrieval()
        config = AIConfig()
        result = AgenticRagService(
            config=config, gateway=gateway, retrieval=retrieval, history=SimpleNamespace(),
        ).run_turn(
            conversation=SimpleNamespace(organization_id="o", workspace_id=None, user_id="u"),
            recent_turns=[], older_summary="", standalone="q",
            budget=PromptBudget.resolve(config), document_ids=None, query="q",
            mcp_bridge=None,
        )
        # no MCP surface in the prompt; the scripted search still audits normally
        self.assertNotIn("MCP integrations", gateway.complete_calls[0]["system"])
        self.assertEqual(len(result.steps), 2)
        self.assertEqual(result.answer, "from docs")
        self.assertFalse(any(s["metadata"].get("tool") == "mcp" for s in result.steps))


class _FakeRecordingGateway:
    """Scripted gateway capturing the kwargs of each complete() call."""

    provider_name = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.complete_calls: list[dict] = []

    def complete(self, **kwargs):
        self.complete_calls.append(kwargs)
        return self.responses.pop(0)

    def embed_query(self, text, model, timeout, dimensions=None):
        return [0.0, 0.1, 0.2, 0.3]


class _RecordingRetrieval:
    def __init__(self):
        self.calls = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        from services.ai.rag.retrieval import RetrievalResult
        return RetrievalResult(chunks=[_chunk(1)])

    def list_available_documents(self, **kwargs):
        return []


if __name__ == "__main__":
    unittest.main()
