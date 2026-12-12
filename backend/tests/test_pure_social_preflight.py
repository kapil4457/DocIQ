"""Regression tests for the pure-social preflight and the MCP semantic
tool-selection fallback.

Reported behaviour (real conversation, agentic mode): "Hola!", "Hello" and
"Who are you?" were answered with the canned no-context reply after the
agent loop burned three model calls with zero tool executions, while
"What is CDN?" never reached the connected Cloudflare/MS Learn MCP tools
because the semantic fallback that exists for exactly that query shape was
unreachable (no embed_fn was ever wired into the bridge, and a seeded query
vector was honoured only behind that missing embed_fn).

Run:  cd backend && python -m unittest tests.test_pure_social_preflight -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai.config import AIConfig
from services.ai.gateways.base import GenerationResult
from services.ai.rag.orchestrator import (
    RagOrchestrator,
    _pure_social_intent,
)


class TestPureSocialClassifier(unittest.TestCase):
    def test_pure_greetings_are_small_talk(self):
        for text in (
            "Hola!", "Hello", "Hi", "hi there", "Hey!", "Namaste",
            "Good morning", "good evening.", "How are you?", "What's up?",
            "How's it going?", "Thanks!", "thank you so much", "Bye",
            "see you later",
            # Real-user greetings observed in production trails (a Tier-1
            # miss on these sends them to the router/agent instead).
            "Satsrikal", "Sat Sri Akal", "Ki haal chaal?",
            "How are you doing??", "Hello ji",
        ):
            self.assertEqual(_pure_social_intent(text), "small_talk", text)

    def test_pure_identity_questions_are_small_talk(self):
        for text in (
            "Who are you?", "who are you", "What's your name?",
            "what is your name", "Introduce yourself", "Tell me about yourself",
        ):
            self.assertEqual(_pure_social_intent(text), "small_talk", text)

    def test_pure_capability_questions_are_capability(self):
        for text in (
            "What can u do?", "What can you do?", "what can you help me with?",
            "What do you do?", "what are your capabilities?",
            "what tools do you have?",
        ):
            self.assertEqual(_pure_social_intent(text), "capability", text)

    def test_substantive_messages_are_never_pure_social(self):
        for text in (
            "Hola! What is 401k?",
            "Hello, summarize the Q3 report",
            "Who are you talking about in clause 4?",
            "What can you do about downloads?",
            "Who am I?",  # self-profile: records lookup, not small talk
            "What is CDN?",
            "Thanks, now list my documents",
            "Hi there, what documents do I have?",
            # The pipeline capability test's phrasing stays with the router.
            "what about tool you have access to?",
        ):
            self.assertIsNone(_pure_social_intent(text), text)


class _FakeDb:
    def __init__(self):
        self.messages = []

    def add(self, message):
        self.messages.append(message)

    def commit(self):
        pass

    def rollback(self):
        pass

    def get(self, *_args):
        return SimpleNamespace(
            id="user", tool_calling_enabled=True, mcp_enabled=False,
        )

    def query(self, *_args, **_kwargs):
        class _Q:
            def filter(self, *a, **k):
                return self

            def order_by(self, *a, **k):
                return self

            def first(self):
                return None

            def count(self):
                return 0

        return _Q()


class _FakeGateway:
    provider_name = "fake"

    def __init__(self, text="Hello! How can I help you with your documents today?"):
        self.calls = []
        self._text = text

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        return GenerationResult(
            text=self._text, model="m", provider="p",
            prompt_tokens=10, completion_tokens=5,
        )

    def embed_query(self, text, model=None, timeout=None, dimensions=None):
        return [0.1, 0.2, 0.3]


def _orchestrator(gateway, mode="agentic"):
    orchestrator = RagOrchestrator(AIConfig(rag_mode=mode), db_session_factory=None)
    orchestrator._gateway = gateway
    orchestrator.history.fetch_turns = lambda *a, **k: []
    orchestrator.history.build_history_context = lambda *a, **k: SimpleNamespace(
        recent_turns=[], older_summary=""
    )
    orchestrator.retrieval.search = lambda *a, **k: (
        (_ for _ in ()).throw(AssertionError("retrieval must not run"))
    )
    return orchestrator


def _conversation():
    return SimpleNamespace(
        id="conversation", organization_id="org", workspace_id=None, user_id="user",
    )


class TestPureSocialDispatch(unittest.TestCase):
    def test_agentic_greeting_skips_agent_loop_and_retrieval(self):
        gateway = _FakeGateway()
        orchestrator = _orchestrator(gateway)
        answer = orchestrator.answer_query(
            _FakeDb(), conversation=_conversation(), query="Hola!",
        )
        self.assertEqual(answer.intent, "small_talk")
        self.assertIn("Hello!", answer.content)
        # One light conversational call — no routing call, no agent loop,
        # no embedding, no retrieval, no MCP bridge build.
        self.assertEqual(len(gateway.calls), 1)
        self.assertEqual(gateway.calls[0].get("task"), "light")
        self.assertNotIn("tools", gateway.calls[0])

    def test_agentic_who_are_you_skips_agent_loop(self):
        gateway = _FakeGateway(text="I'm Dox, DocuSama's document assistant.")
        orchestrator = _orchestrator(gateway)
        answer = orchestrator.answer_query(
            _FakeDb(), conversation=_conversation(), query="Who are you ?",
        )
        self.assertEqual(answer.intent, "small_talk")
        self.assertIn("Dox", answer.content)
        self.assertEqual(len(gateway.calls), 1)

    def test_capability_question_is_answered_in_code_with_no_model_call(self):
        gateway = _FakeGateway()
        orchestrator = _orchestrator(gateway)
        answer = orchestrator.answer_query(
            _FakeDb(), conversation=_conversation(), query="What can u do ?",
        )
        self.assertEqual(answer.intent, "small_talk")
        self.assertIn("Dox", answer.content)
        self.assertEqual(gateway.calls, [])  # provider-free short-circuit

    def test_chit_chat_call_has_reasoning_headroom(self):
        # The light call must not starve reasoning-budget models: 256 tokens
        # is consumed by thinking alone on GLM-Flash-class models, which
        # then fails the chain instead of answering. The cap is a ceiling,
        # not a target — a plain reply still stops in a few tokens.
        gateway = _FakeGateway()
        orchestrator = _orchestrator(gateway)
        orchestrator.answer_query(
            _FakeDb(), conversation=_conversation(), query="Hola!",
        )
        self.assertGreaterEqual(gateway.calls[0].get("max_tokens") or 0, 1024)

    def test_greeting_plus_question_still_reaches_the_agent(self):
        # "Hola! What is CDN?" is substantive: the preflight must not swallow
        # it. Agentic mode with a scripted agent would need heavy fakes, so
        # assert the classifier contract the dispatch relies on instead.
        self.assertIsNone(_pure_social_intent("Hola! What is CDN?"))


class TestMcpSemanticFallbackWiring(unittest.TestCase):
    def _bridge(self, **kwargs):
        from services.mcp_gateway import McpToolBridge

        entries = [
            {
                "openai_name": "mcp_cloudflare-docs_search_cloudflare_documentation_b7d49d33",
                "server": "cloudflare-docs",
                "tool": "search_cloudflare_documentation",
                "description": "Search Cloudflare documentation and guides",
                "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
            {
                "openai_name": "mcp_deepwiki_ask_wiki_question_7df79c6d",
                "server": "deepwiki",
                "tool": "ask_wiki_question",
                "description": "Ask a question about a repository",
                "input_schema": {"type": "object", "properties": {"question": {"type": "string"}}},
            },
        ]
        vectors = {
            entries[0]["openai_name"]: [1.0, 0.0],
            entries[1]["openai_name"]: [0.0, 1.0],
        }
        return McpToolBridge(
            entries=entries,
            clients=[],
            failures=[],
            tool_timeout=30.0,
            embedding_loader=lambda: vectors,
            semantic_distance=0.72,
            **kwargs,
        )

    def test_terse_technical_query_offers_semantically_near_tool(self):
        bridge = self._bridge(embed_fn=lambda text: [1.0, 0.0])
        names = {t["function"]["name"] for t in bridge.openai_tools("What is CDN?")}
        self.assertEqual(
            names, {"mcp_cloudflare-docs_search_cloudflare_documentation_b7d49d33"},
        )

    def test_seeded_query_vector_works_without_embed_fn(self):
        # The cache probe may already have embedded the query; the bridge
        # must honour that seed instead of demanding an embed_fn first.
        bridge = self._bridge(
            embed_fn=None, seed_query_embedding=[1.0, 0.0],
        )
        names = {t["function"]["name"] for t in bridge.openai_tools("What is CDN?")}
        self.assertEqual(
            names, {"mcp_cloudflare-docs_search_cloudflare_documentation_b7d49d33"},
        )
        self.assertTrue(bridge.knows(
            "mcp_cloudflare-docs_search_cloudflare_documentation_b7d49d33",
        ))

    def test_no_embed_fn_and_no_seed_offers_nothing(self):
        bridge = self._bridge(embed_fn=None)
        self.assertEqual(bridge.openai_tools("What is CDN?"), [])

    def test_generic_query_offers_nothing_even_with_embeddings(self):
        bridge = self._bridge(embed_fn=lambda text: [1.0, 0.0])
        self.assertEqual(bridge.openai_tools("Can you help me with this?"), [])


class TestOrchestratorMcpEmbedFn(unittest.TestCase):
    def test_embed_fn_delegates_to_gateway_with_configured_dimensions(self):
        orchestrator = _orchestrator(_FakeGateway())
        embed_fn = orchestrator._mcp_embed_fn()
        self.assertIsNotNone(embed_fn)
        self.assertEqual(embed_fn("What is CDN?"), [0.1, 0.2, 0.3])


class _ScriptedGateway:
    """Responses popped in order; routing and light calls share one queue."""

    provider_name = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)

    def embed_query(self, text, model=None, timeout=None, dimensions=None):
        return [0.1, 0.2, 0.3]


def _routing_result(intent, confidence):
    payload = {
        "standalone_question": "social turn",
        "intent": intent,
        "source": "documents",
        "confidence": confidence,
        "subqueries": [],
    }
    return GenerationResult(
        text="", model="m", provider="p", structured=payload,
    )


class TestTier2RoutedSmallTalk(unittest.TestCase):
    """Tier 2: short turns the Tier-1 phrase list misses (paraphrased
    social chat) get ONE typed router call; only a confident small_talk
    decision short-circuits the agent loop. Everything else falls through
    to the agent exactly as before (fail-open to document_qa)."""

    def test_paraphrased_greeting_dispatches_without_agent_loop(self):
        gateway = _ScriptedGateway([
            _routing_result("small_talk", 0.92),
            GenerationResult(
                text="Going well, thanks for asking! How can I help?",
                model="m", provider="p",
            ),
        ])
        orchestrator = _orchestrator(gateway)
        answer = orchestrator.answer_query(
            _FakeDb(), conversation=_conversation(),
            query="How's your day going today?",
        )
        self.assertEqual(answer.intent, "small_talk")
        self.assertIn("Going well", answer.content)
        self.assertEqual(len(gateway.calls), 2)
        self.assertEqual(gateway.calls[0].get("task"), "routing")
        self.assertEqual(gateway.calls[1].get("task"), "light")

    def test_long_turn_never_pays_for_the_router_call(self):
        gateway = _ScriptedGateway([])
        orchestrator = _orchestrator(gateway)
        decision = orchestrator._routed_small_talk(
            "How is your day going today my friend, hope you are well",
            recent_turns=[],
        )
        self.assertIsNone(decision)
        self.assertEqual(gateway.calls, [])

    def test_low_confidence_small_talk_falls_through_to_agent(self):
        gateway = _ScriptedGateway([_routing_result("small_talk", 0.3)])
        orchestrator = _orchestrator(gateway)
        self.assertIsNone(
            orchestrator._routed_small_talk("How's it hanging?", recent_turns=[]),
        )

    def test_substantive_short_query_is_not_swallowed(self):
        gateway = _ScriptedGateway([_routing_result("document_qa", 0.95)])
        orchestrator = _orchestrator(gateway)
        self.assertIsNone(
            orchestrator._routed_small_talk("What is CDN?", recent_turns=[]),
        )


class TestForcedStageKeepsSocialTerminalReachable(unittest.TestCase):
    """Tier 3 safety net: when the loop stagnates with NO evidence checked,
    the forced stage must demand *a* tool (tool_choice="required") instead
    of naming submit_answer — otherwise a model that keeps answering social
    turns in plain text can never pick reply_conversationally and the turn
    is structurally doomed to the no-context canned reply."""

    def test_stagnant_no_evidence_turn_forces_any_tool_not_submit(self):
        from tests.test_rag_guardrails import (
            FakeGateway, StubRetrieval, _agent, _result, _run, _tool_call,
        )

        gateway = FakeGateway([
            _result(text="Hey there! Great to see you."),
            _result(text="Hey there! Great to see you."),
            _result(tool_calls=[_tool_call("reply_conversationally", {
                "message": "Hey there! Great to see you.",
            })]),
        ])
        result = _run(
            _agent(gateway, StubRetrieval()),
            standalone="how's your day going?",
        )
        self.assertEqual(result.intent, "small_talk")
        self.assertIn("Great to see you", result.answer)
        self.assertEqual(len(gateway.complete_calls), 3)
        # Iterations 1-2: free choice. Iteration 3 (stagnant): forced —
        # and with nothing checked it must be "required", not submit-only.
        self.assertEqual(gateway.complete_calls[0].get("tool_choice"), "auto")
        self.assertEqual(gateway.complete_calls[2].get("tool_choice"), "required")


class TestAgentPreEvidenceBudget(unittest.TestCase):
    """Pre-evidence loop iterations must give reasoning-budget models room
    to think *and* emit a tool call. A 1024 ceiling is consumed by thinking
    alone on DeepSeek/GLM-Flash-class models (observed `generation_failed`
    turn), and a first-call output-cap error propagates as a failed turn."""

    def test_first_loop_call_has_reasoning_headroom(self):
        from tests.test_rag_guardrails import (
            FakeGateway, StubRetrieval, _agent, _chunk, _result, _run, _tool_call,
        )

        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "status": "not_found", "blocks": [],
            })]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "status": "not_found", "blocks": [],
            })]),
        ])
        _run(
            _agent(gateway, StubRetrieval(results=[[_chunk(1)]])),
            standalone="What is the notice period?",
        )
        self.assertGreaterEqual(
            gateway.complete_calls[0].get("max_tokens") or 0, 2048,
        )


if __name__ == "__main__":
    unittest.main()
