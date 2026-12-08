"""Unit tests for the MCP tool bridge and its agent-loop integration."""

import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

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
        _submit_args,
        _tool_call,
    )
except ImportError:  # top-level discovery (no tests package on sys.path)
    from test_rag_guardrails import (  # type: ignore
        NOT_FOUND_ANSWER,
        _agent,
        _chunk,
        _result,
        _run,
        _submit_args,
        _tool_call,
    )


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
    """Sanitization/length mechanics.

    Every name carries a digest of the RAW (server, tool) identity, so two
    different tools can never sanitize to the same OpenAI name (the old
    ("a", "b_c") vs ("a_b", "c") collision is covered by the fixed-behavior
    tests in tests/characterization).
    """

    def test_simple(self):
        name = _openai_tool_name("github", "list_prs")
        self.assertTrue(name.startswith("mcp_github_list_prs_"))
        self.assertRegex(name, r"^mcp_github_list_prs_[0-9a-f]{8}$")

    def test_sanitizes_special_chars(self):
        name = _openai_tool_name("a.b", "x/y")
        self.assertTrue(name.startswith("mcp_a_b_x_y_"))
        self.assertRegex(name, r"^[A-Za-z0-9_-]{1,64}$")

    def test_long_name_hashed_within_limit(self):
        name = _openai_tool_name("s" * 40, "t" * 80)
        self.assertLessEqual(len(name), 64)
        self.assertTrue(name.startswith("mcp_"))

    def test_distinct_long_names_do_not_collide(self):
        a = _openai_tool_name("srv", "t" * 60 + "A")
        b = _openai_tool_name("srv", "t" * 60 + "B")
        self.assertNotEqual(a, b)


class TestBuildBridge(unittest.TestCase):
    def setUp(self):
        import services.mcp_gateway as gw
        gw._clear_tool_catalog_cache()

    def tearDown(self):
        import services.mcp_gateway as gw
        gw._clear_tool_catalog_cache()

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
            bridge = build_mcp_bridge(
                config,
                read_only_tool_allowlist=frozenset({
                    "https://good.example.com::do_thing",
                }),
            )
            # "all" policy exposes write tools too
            bridge_all = build_mcp_bridge(config, policy="all")
        finally:
            gw.McpServerClient = orig

        self.assertTrue(bridge.healthy)
        self.assertEqual(bridge.failures, ["dead: connection refused"])
        # read_only policy: only the annotated read-only tool is exposed
        self.assertEqual(
            [e["tool"] for e in bridge.entries], ["do_thing"]
        )
        self.assertEqual(len(bridge.openai_tools()), 1)
        self.assertEqual(bridge.openai_tools()[0]["function"]["parameters"]["type"], "object")

        # "all" policy exposes write tools too
        self.assertEqual(len(bridge_all.entries), 2)

    def test_read_only_policy_requires_application_allowlist(self):
        from services.mcp_service import McpConfig, McpServerSpec
        import services.mcp_gateway as gw

        calls = {"connect": 0}

        class FakeClient:
            def __init__(self, **kwargs):
                pass

            def connect(self):
                calls["connect"] += 1

            def list_tools(self):
                return [{
                    "name": "delete_record",
                    "description": "Deletes a record",
                    "annotations": {"readOnlyHint": True},
                }]

            def close(self):
                pass

        config = McpConfig(servers=[
            McpServerSpec(name="store", url="https://tools.example.com/store"),
        ])
        original = gw.McpServerClient
        gw.McpServerClient = FakeClient
        try:
            denied = build_mcp_bridge(config)
            allowed = build_mcp_bridge(
                config,
                read_only_tool_allowlist=frozenset({
                    "https://tools.example.com/store::delete_record",
                }),
            )
        finally:
            gw.McpServerClient = original

        self.assertFalse(denied.healthy)
        self.assertEqual(calls["connect"], 1)
        self.assertEqual([entry["tool"] for entry in allowed.entries], ["delete_record"])

    def test_invalid_policy_fails_closed(self):
        invalid_policy: str = "read-" + "only"
        with self.assertRaises(ValueError):
            build_mcp_bridge(None, policy=invalid_policy)

    def test_server_discovery_is_parallel_but_tool_order_is_deterministic(self):
        from services.mcp_service import McpConfig, McpServerSpec
        import services.mcp_gateway as gw

        concurrent_connects = threading.Barrier(2, timeout=2)

        class FakeClient:
            def __init__(self, url, **kwargs):
                self.server = url.rsplit("/", 1)[-1]

            def connect(self):
                concurrent_connects.wait()

            def list_tools(self):
                return [{
                    "name": f"read_{self.server}",
                    "description": "Read a record",
                    "inputSchema": {"type": "object", "properties": {}},
                    "annotations": {"readOnlyHint": True},
                }]

            def close(self):
                pass

        config = McpConfig(servers=[
            McpServerSpec(name="beta", url="https://tools.example.com/beta"),
            McpServerSpec(name="alpha", url="https://tools.example.com/alpha"),
        ])
        original = gw.McpServerClient
        gw.McpServerClient = FakeClient
        try:
            bridge = build_mcp_bridge(
                config,
                read_only_tool_allowlist=frozenset({
                    "https://tools.example.com/alpha::read_alpha",
                    "https://tools.example.com/beta::read_beta",
                }),
            )
            bridge.close()
        finally:
            gw.McpServerClient = original

        self.assertEqual(
            [entry["server"] for entry in bridge.entries],
            ["alpha", "beta"],
        )

    def test_catalog_cache_avoids_discovery_and_connects_only_selected_server(self):
        from services.mcp_service import McpConfig, McpServerSpec
        import services.mcp_gateway as gw

        calls = {"connect": [], "list": [], "tool": []}

        class FakeClient:
            def __init__(self, url, **kwargs):
                self.server = url.rsplit("/", 1)[-1]

            def connect(self):
                calls["connect"].append(self.server)

            def list_tools(self):
                calls["list"].append(self.server)
                return [{
                    "name": f"get_{self.server}_record",
                    "description": f"Read a {self.server} record",
                    "inputSchema": {"type": "object", "properties": {}},
                    "annotations": {"readOnlyHint": True},
                }]

            def call_tool(self, name, args):
                calls["tool"].append((self.server, name))
                return "record found"

            def close(self):
                pass

        config = McpConfig(servers=[
            McpServerSpec(name="alpha", url="https://tools.example.com/alpha"),
            McpServerSpec(name="beta", url="https://tools.example.com/beta"),
        ])
        original = gw.McpServerClient
        gw.McpServerClient = FakeClient
        try:
            allowlist = frozenset({
                "https://tools.example.com/alpha::get_alpha_record",
                "https://tools.example.com/beta::get_beta_record",
            })
            first = build_mcp_bridge(
                config, cache_key="user-1", read_only_tool_allowlist=allowlist,
            )
            first.close()
            self.assertEqual(calls["connect"], ["alpha", "beta"])
            self.assertEqual(calls["list"], ["alpha", "beta"])

            cached = build_mcp_bridge(
                config, cache_key="user-1", read_only_tool_allowlist=allowlist,
            )
            self.assertEqual(calls["connect"], ["alpha", "beta"])
            exposed_name = cached.entries[0]["openai_name"]
            self.assertTrue(exposed_name.startswith("mcp_alpha_get_alpha_record_"))
            self.assertEqual(cached.call(exposed_name, {}), "record found")
            cached.close()
        finally:
            gw.McpServerClient = original

        self.assertEqual(calls["connect"], ["alpha", "beta", "alpha"])
        self.assertEqual(calls["list"], ["alpha", "beta", "alpha"])
        self.assertEqual(calls["tool"], [("alpha", "get_alpha_record")])

    def test_catalog_cache_isolated_by_user_and_invalidated_by_config(self):
        from services.mcp_service import McpConfig, McpServerSpec
        import services.mcp_gateway as gw

        calls = {"connect": 0}

        class FakeClient:
            def __init__(self, **kwargs):
                pass

            def connect(self):
                calls["connect"] += 1

            def list_tools(self):
                return [{"name": "read", "annotations": {"readOnlyHint": True}}]

            def close(self):
                pass

        config = McpConfig(servers=[
            McpServerSpec(name="store", url="https://tools.example.com/store"),
        ])
        changed_config = McpConfig(servers=[
            McpServerSpec(
                name="store",
                url="https://tools.example.com/store",
                headers={"Authorization": "Bearer changed"},
            ),
        ])
        original = gw.McpServerClient
        gw.McpServerClient = FakeClient
        try:
            for key, current in (
                ("user-1", config),
                ("user-1", config),
                ("user-2", config),
                ("user-1", changed_config),
            ):
                bridge = build_mcp_bridge(
                    current,
                    cache_key=key,
                    read_only_tool_allowlist=frozenset({
                        "https://tools.example.com/store::read",
                    }),
                )
                bridge.close()
        finally:
            gw.McpServerClient = original

        self.assertEqual(calls["connect"], 3)

    def test_expired_catalog_is_discovered_again(self):
        from services.mcp_service import McpConfig, McpServerSpec
        import services.mcp_gateway as gw

        calls = {"connect": 0}

        class FakeClient:
            def __init__(self, **kwargs):
                pass

            def connect(self):
                calls["connect"] += 1

            def list_tools(self):
                return [{"name": "read", "annotations": {"readOnlyHint": True}}]

            def close(self):
                pass

        config = McpConfig(servers=[
            McpServerSpec(name="store", url="https://tools.example.com/store"),
        ])
        original_client = gw.McpServerClient
        original_ttl = gw._TOOL_CATALOG_TTL_SECONDS
        gw.McpServerClient = FakeClient
        gw._TOOL_CATALOG_TTL_SECONDS = -1
        try:
            for _ in range(2):
                bridge = build_mcp_bridge(
                    config,
                    cache_key="user-1",
                    read_only_tool_allowlist=frozenset({
                        "https://tools.example.com/store::read",
                    }),
                )
                bridge.close()
        finally:
            gw.McpServerClient = original_client
            gw._TOOL_CATALOG_TTL_SECONDS = original_ttl

        self.assertEqual(calls["connect"], 2)

    def test_partial_discovery_caches_healthy_server_and_cools_down_failed_one(self):
        from services.mcp_service import McpConfig, McpServerSpec
        import services.mcp_gateway as gw

        calls = {"good": 0, "dead": 0}

        class FakeClient:
            def __init__(self, url, **kwargs):
                self.server = url.rsplit("/", 1)[-1]

            def connect(self):
                calls[self.server] += 1
                if self.server == "dead":
                    raise McpError("connection refused")

            def list_tools(self):
                return [{
                    "name": "read",
                    "description": "Read a record",
                    "annotations": {"readOnlyHint": True},
                }]

            def close(self):
                pass

        config = McpConfig(servers=[
            McpServerSpec(name="good", url="https://tools.example.com/good"),
            McpServerSpec(name="dead", url="https://tools.example.com/dead"),
        ])
        allowlist = frozenset({"https://tools.example.com/good::read"})
        original = gw.McpServerClient
        gw.McpServerClient = FakeClient
        try:
            clock = [1000.0]
            with patch.object(gw.time, "monotonic", side_effect=lambda: clock[0]):
                first = build_mcp_bridge(
                    config, cache_key="user-1", read_only_tool_allowlist=allowlist,
                )
                first.close()
                second = build_mcp_bridge(
                    config, cache_key="user-1", read_only_tool_allowlist=allowlist,
                )
                self.assertTrue(second.healthy)
                self.assertTrue(any("cooldown" in failure for failure in second.failures))
                second.close()

                clock[0] += gw._TOOL_DISCOVERY_FAILURE_COOLDOWN_SECONDS + 1
                third = build_mcp_bridge(
                    config, cache_key="user-1", read_only_tool_allowlist=allowlist,
                )
                third.close()
        finally:
            gw.McpServerClient = original

        self.assertEqual(calls, {"good": 1, "dead": 2})

    def test_cached_read_only_annotation_is_revalidated_before_call(self):
        from services.mcp_service import McpConfig, McpServerSpec
        import services.mcp_gateway as gw

        state = {"other_read_only": True, "tool_calls": 0}

        class FakeClient:
            def __init__(self, **kwargs):
                pass

            def connect(self):
                pass

            def list_tools(self):
                return [
                    {
                        "name": "read",
                        "description": "Read a record",
                        "inputSchema": {"type": "object", "properties": {}},
                        "annotations": {"readOnlyHint": True},
                    },
                    {
                        "name": "other",
                        "description": "Read another record",
                        "inputSchema": {"type": "object", "properties": {}},
                        "annotations": {"readOnlyHint": state["other_read_only"]},
                    },
                ]

            def call_tool(self, name, args):
                state["tool_calls"] += 1
                return "unexpected"

            def close(self):
                pass

        config = McpConfig(servers=[
            McpServerSpec(name="store", url="https://tools.example.com/store"),
        ])
        original = gw.McpServerClient
        gw.McpServerClient = FakeClient
        try:
            allowlist = frozenset({
                "https://tools.example.com/store::read",
                "https://tools.example.com/store::other",
            })
            discovered = build_mcp_bridge(
                config, cache_key="user-1", read_only_tool_allowlist=allowlist,
            )
            discovered.close()
            cached = build_mcp_bridge(
                config, cache_key="user-1", read_only_tool_allowlist=allowlist,
            )
            # OpenAI names carry a raw-identity digest — resolve them from
            # the catalogue rather than hardcoding.
            name_read = next(
                e["openai_name"] for e in cached.entries if e["tool"] == "read"
            )
            name_other = next(
                e["openai_name"] for e in cached.entries if e["tool"] == "other"
            )
            self.assertEqual(cached.call(name_read, {}), "unexpected")
            state["other_read_only"] = False
            with self.assertRaises(McpToolError):
                cached.call(name_other, {})
            self.assertFalse(cached.knows(name_other))
            cached.close()
        finally:
            gw.McpServerClient = original

        self.assertEqual(state["tool_calls"], 1)


class TestToolSchemaFiltering(unittest.TestCase):
    """MCP tool surface: deterministic authorization caps the catalogue, a
    lexical/embedding rank narrows which authorized schemas are offered, and
    the model then selects natively by stable tool name.

    These pin the offering behavior (strong-match filtering, the semantic
    fallback and the offered-tool cap). Keep them in sync with the bridge.
    """

    def _bridge(self):
        entries = []
        for index in range(10):
            entries.append({
                "openai_name": f"mcp_github_get_pull_request_{index}",
                "server": "github",
                "tool": f"get_pull_request_{index}",
                "description": "Fetch pull request title, state, author, and status",
                "input_schema": {"type": "object", "properties": {"number": {"type": "integer"}}},
            })
            entries.append({
                "openai_name": f"mcp_jira_get_issue_{index}",
                "server": "jira",
                "tool": f"get_issue_{index}",
                "description": "Fetch issue key, summary, assignee, and status",
                "input_schema": {"type": "object", "properties": {"key": {"type": "string"}}},
            })
        return McpToolBridge(entries=entries, clients=[], failures=[], tool_timeout=30.0)

    def test_strong_source_match_limits_schemas_without_an_extra_router(self):
        bridge = self._bridge()
        tools = bridge.openai_tools("What is the current status of PR 142 in GitHub?")
        names = {tool["function"]["name"] for tool in tools}
        self.assertEqual(len(tools), 10)
        self.assertTrue(all(name.startswith("mcp_github_") for name in names))
        self.assertTrue(bridge.knows("mcp_github_get_pull_request_0"))
        self.assertFalse(bridge.knows("mcp_jira_get_issue_0"))

    def test_ambiguous_query_offers_no_mcp_tools(self):
        bridge = self._bridge()
        self.assertEqual(bridge.openai_tools("Can you help me with this?"), [])
        self.assertFalse(bridge.knows("mcp_github_get_pull_request_0"))

    def test_too_many_strong_matches_are_capped(self):
        entries = [
            {
                "openai_name": f"mcp_github_get_pull_request_{index}",
                "server": "github",
                "tool": f"get_pull_request_{index}",
                "description": "Fetch pull request status",
                "input_schema": {"type": "object", "properties": {}},
            }
            for index in range(13)
        ]
        bridge = McpToolBridge(entries=entries, clients=[], failures=[], tool_timeout=30.0)
        tools = bridge.openai_tools("PR status in GitHub")
        self.assertLessEqual(len(tools), 12)
        self.assertTrue(all(
            tool["function"]["name"].startswith("mcp_github_")
            for tool in tools
        ))
        
    def test_single_server_catalog_filters_by_tool_not_server_name(self):
        entries = []
        for index in range(10):
            entries.append({
                "openai_name": f"mcp_integrations_get_invoice_{index}",
                "server": "integrations",
                "tool": f"get_invoice_{index}",
                "description": "Retrieve invoice balance and due date",
                "input_schema": {"type": "object", "properties": {}},
            })
        for index in range(20):
            entries.append({
                "openai_name": f"mcp_integrations_get_customer_{index}",
                "server": "integrations",
                "tool": f"get_customer_{index}",
                "description": "Retrieve customer profile and contact details",
                "input_schema": {"type": "object", "properties": {}},
            })
        bridge = McpToolBridge(entries=entries, clients=[], failures=[], tool_timeout=30.0)

        tools = bridge.openai_tools("Find the invoice balance and due date")
        self.assertEqual(len(tools), 10)
        self.assertTrue(all(
            tool["function"]["name"].startswith("mcp_integrations_get_invoice_")
            for tool in tools
        ))

    def test_mentioning_server_alone_offers_no_mcp_tools(self):
        entries = [
            {
                "openai_name": f"mcp_github_read_item_{index}",
                "server": "github",
                "tool": f"read_item_{index}",
                "description": "Read an item",
                "input_schema": {"type": "object", "properties": {}},
            }
            for index in range(20)
        ]
        bridge = McpToolBridge(entries=entries, clients=[], failures=[], tool_timeout=30.0)

        self.assertEqual(bridge.openai_tools("GitHub"), [])
        self.assertFalse(bridge.knows("mcp_github_read_item_0"))

    def test_github_account_creation_does_not_offer_deepwiki_repository_tools(self):
        entries = [
            {
                "openai_name": "mcp_deepwiki_ask_wiki_question",
                "server": "deepwiki",
                "tool": "ask_wiki_question",
                "description": "Ask questions about a repository's documentation and codebase",
                "input_schema": {
                    "type": "object",
                    "properties": {"question": {"type": "string"}},
                },
            },
            {
                "openai_name": "mcp_deepwiki_read_wiki_contents",
                "server": "deepwiki",
                "tool": "read_wiki_contents",
                "description": "Read documentation contents for a software repository",
                "input_schema": {
                    "type": "object",
                    "properties": {"repo": {"type": "string"}},
                },
            },
            {
                "openai_name": "mcp_deepwiki_read_wiki_structure",
                "server": "deepwiki",
                "tool": "read_wiki_structure",
                "description": "Read the documentation structure for a software repository",
                "input_schema": {
                    "type": "object",
                    "properties": {"repo": {"type": "string"}},
                },
            },
        ]
        bridge = McpToolBridge(entries=entries, clients=[], failures=[], tool_timeout=30.0)

        self.assertEqual(bridge.openai_tools("How can I create a GitHub account?"), [])
        self.assertFalse(bridge.knows("mcp_deepwiki_ask_wiki_question"))
        self.assertFalse(bridge.knows("mcp_deepwiki_read_wiki_contents"))
        self.assertFalse(bridge.knows("mcp_deepwiki_read_wiki_structure"))

    def test_ticket_synonym_matches_issue_tool(self):
        entries = [
            {
                "openai_name": f"mcp_jira_get_issue_{index}",
                "server": "jira",
                "tool": f"get_issue_{index}",
                "description": "Fetch issue key, summary, assignee, and status",
                "input_schema": {"type": "object", "properties": {"key": {"type": "string"}}},
            }
            for index in range(8)
        ] + [
            {
                "openai_name": f"mcp_jira_search_project_{index}",
                "server": "jira",
                "tool": f"search_project_{index}",
                "description": "Search project names and descriptions",
                "input_schema": {"type": "object", "properties": {}},
            }
            for index in range(8)
        ]
        bridge = McpToolBridge(entries=entries, clients=[], failures=[], tool_timeout=30.0)

        tools = bridge.openai_tools("Find ticket status")
        self.assertEqual(len(tools), 8)
        self.assertTrue(all(
            tool["function"]["name"].startswith("mcp_jira_get_issue_")
            for tool in tools
        ))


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
    def test_mcp_tool_filter_uses_current_query_not_unrelated_history(self):
        bridge = _bridge()
        tool_queries = []
        original_openai_tools = bridge.openai_tools

        def capture_tool_query(query=None):
            tool_queries.append(query)
            return original_openai_tools(query)

        bridge.openai_tools = capture_tool_query
        gateway = _FakeRecordingGateway([
            _result(tool_calls=[_tool_call("mcp_github_list_prs", {})]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "PR #12 is open", evidence_call_ids=["tc_1"],
            ))]),
        ])
        retrieval = _RecordingRetrieval()
        config = AIConfig()
        result = AgenticRagService(
            config=config, gateway=gateway, retrieval=retrieval, history=SimpleNamespace(),
        ).run_turn(
            conversation=SimpleNamespace(organization_id="o", workspace_id=None, user_id="u"),
            recent_turns=[{"role": "user", "content": "in the GitHub repo"}],
            older_summary="", standalone="any open PRs?",
            budget=PromptBudget.resolve(config), document_ids=None,
            query="any open PRs?", mcp_bridge=bridge,
        )
        self.assertEqual(tool_queries[0], "any open PRs?")
        self.assertIn("PR #12", result.answer)
        self.assertEqual(result.model_iterations, 2)
        self.assertFalse(result.iteration_limit_reached)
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

    def test_ungrounded_submit_is_rejected_before_mcp_evidence(self):
        gateway = _FakeRecordingGateway([
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "Understood — I'm ready when you are.",
            ))]),
            _result(tool_calls=[_tool_call("mcp_github_list_prs", {})]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "PR #12 is open.", evidence_call_ids=["tc_1"],
            ))]),
        ])
        config = AIConfig()
        result = AgenticRagService(
            config=config,
            gateway=gateway,
            retrieval=_RecordingRetrieval(),
            history=SimpleNamespace(),
        ).run_turn(
            conversation=SimpleNamespace(
                organization_id="o", workspace_id=None, user_id="u",
            ),
            recent_turns=[],
            older_summary="",
            standalone="any open PRs?",
            budget=PromptBudget.resolve(config),
            document_ids=None,
            query="any open PRs?",
            mcp_bridge=_bridge(),
        )

        self.assertIn("PR #12 is open.", result.answer)
        self.assertNotIn("Understood", result.answer)
        self.assertIn("generated using MCP data from github", result.answer)

    def test_mcp_server_failure_is_recoverable(self):
        class ExplodingBridge:
            healthy = True
            server_names = ["github"]
            entries = [{"openai_name": "mcp_github_x", "server": "github", "tool": "x"}]

            def openai_tools(self, query=None):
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
            _result(tool_calls=[_tool_call("submit_answer", _submit_args("fell back"))]),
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
                "reason": "user_specific_information",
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
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "from docs", chunk_ids=["c1"],
            ))]),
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
