"""Regression tests for the RAG response-generation guardrail fixes.

Covers (no DB required — pure logic + fake gateway):
1. _is_pure_not_found no longer destroys cited partial answers (answer.py).
2. Agentic loop: empty submit_answer is rejected, terminal calls stop
   processing later calls in the same batch, ask_user wins over a trailing
   submit, not-found-with-markers is preserved (agent.py).
3. AnswerService.generate still replaces pure not-found and still extracts
   [NEEDS_INFO] (answer.py).

Run:  cd backend && python -m unittest tests.test_rag_guardrails -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai.config import AIConfig
from services.ai.gateways.base import GatewayCancelled, GenerationResult
from services.ai.rag.answer import (
    NOT_FOUND_ANSWER,
    AnswerService,
    _is_pure_not_found,
)
from services.ai.rag.agent import AgenticRagService
from services.ai.rag.agent import _partial_json_string
from services.ai.rag.guards import (
    contains_substantive_question,
    is_greetingish_short,
)
from services.ai.rag.retrieval import RetrievalResult, RetrievedChunk
from services.ai.tokens import PromptBudget


def _chunk(no: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"c{no}",
        document_id=f"d{no}",
        version_id=f"v{no}",
        document_name=f"Doc {no}",
        content=f"Content of document {no}: the notice period is 30 days.",
        distance=0.1 * no,
        pages=[1],
        source_engine="unstructured",
    )


class FakeGateway:
    """Scripted gateway: complete() pops one canned GenerationResult per call.
    Captures a per-call snapshot of messages (run_turn mutates the list)."""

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
    def __init__(self, results=None, documents=None):
        self.results = list(results or [])
        self.documents = list(documents or [])
        self.calls: list[dict] = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        return RetrievalResult(chunks=self.results.pop(0) if self.results else [])

    def list_available_documents(self, **kwargs):
        return list(self.documents)


def _tool_call(name: str, args: str | dict, call_id: str = "tc_1") -> dict:
    import json

    if isinstance(args, dict):
        args = json.dumps(args)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": args},
    }


def _result(text: str = "", tool_calls=None) -> GenerationResult:
    return GenerationResult(
        text=text,
        model="fake-model",
        prompt_tokens=10,
        completion_tokens=5,
        provider="fake",
        tool_calls=tool_calls,
    )


def _agent(gateway, retrieval) -> AgenticRagService:
    return AgenticRagService(
        config=AIConfig(),
        gateway=gateway,
        retrieval=retrieval,
        history=SimpleNamespace(),
    )


def _run(agent, standalone="What is the notice period?", query=None):
    conversation = SimpleNamespace(organization_id="org-1", workspace_id="ws-1")
    return agent.run_turn(
        conversation=conversation,
        recent_turns=[],
        older_summary="",
        standalone=standalone,
        budget=PromptBudget.resolve(AIConfig()),
        document_ids=None,
        query=query if query is not None else standalone,
    )


# --- 1. _is_pure_not_found -----------------------------------------------------


class TestIsPureNotFound(unittest.TestCase):
    def test_cited_partial_answer_is_preserved(self):
        # Regression: this used to be replaced wholesale by the canned reply.
        answer = (
            "The agreement does not specify a deadline, but the notice "
            "period is 30 days [2]."
        )
        self.assertFalse(_is_pure_not_found(answer))

    def test_exact_protocol_is_pure(self):
        self.assertTrue(_is_pure_not_found(NOT_FOUND_ANSWER))

    def test_marker_free_short_not_found_is_pure(self):
        self.assertTrue(_is_pure_not_found("This information is not found in the documents."))

    def test_long_not_found_is_not_pure(self):
        self.assertFalse(_is_pure_not_found("not found in the sources. " + "x" * 400))

    def test_partial_json_answer_decodes_streamed_escapes(self):
        self.assertEqual(
            _partial_json_string(
                '{"answer":"Line one\\nLine two \\"quoted\\"',
                "answer",
            ),
            'Line one\nLine two "quoted"',
        )

    def test_unrelated_answer_is_not_pure(self):
        self.assertFalse(_is_pure_not_found("The notice period is 30 days."))


# --- 2. Agentic loop -----------------------------------------------------------


class TestAgenticLoop(unittest.TestCase):
    def test_submit_answer_does_not_stream_provisional_text(self):
        answer = (
            "The notice period is thirty days [1]. Contact user@example.com "
            "for details about the policy and its application."
        )
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "notice period"})]),
            _result(tool_calls=[_tool_call("submit_answer", {"answer": answer})]),
        ])
        streamed = []
        config = AIConfig()
        with patch.dict("os.environ", {
            "RAG_GUARDRAILS_ENABLED": "true",
            "RAG_GUARDRAILS_OUTPUT_PII": "true",
            "RAG_GUARDRAILS_OUTPUT_PII_ACTION": "mask",
        }):
            result = AgenticRagService(
                config=config, gateway=gateway,
                retrieval=StubRetrieval(results=[[_chunk(1)]]),
                history=SimpleNamespace(),
            ).run_turn(
                conversation=SimpleNamespace(organization_id="org", workspace_id=None),
                recent_turns=[], older_summary="", standalone="What is the notice period?",
                budget=PromptBudget.resolve(config), document_ids=None,
                query="What is the notice period?",
                on_token=streamed.append,
            )

        # No provisional draft streaming: the client only receives the
        # reasoning chain (progress events), never delta/reset draft tokens.
        self.assertEqual(streamed, [])
        self.assertIn("thirty days", result.answer)
        # Output PII screening is applied by the orchestrator layer on the
        # final persisted answer (services/ai/rag/orchestrator.py) — covered
        # by the orchestrator tests. At run_turn level the raw answer passes
        # through with its citation stripped.

    def test_empty_submit_rejected_then_real_answer_lands(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("submit_answer", {"answer": ""})]),
            _result(tool_calls=[_tool_call("search_documents", {"query": "notice period"})]),
            _result(tool_calls=[_tool_call("submit_answer", {"answer": "The penalty is 2% [1]."})]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        self.assertIn("2%", result.answer)
        self.assertNotIn("[1]", result.answer)
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(result.citations[0]["chunk_ids"], ["c1"])
        self.assertEqual(result.status, "complete")

    def test_submit_stops_later_calls_in_same_batch(self):
        # [submit_answer, search_documents]: the search after an accepted
        # submit must not execute or pollute the audit trail.
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[
                _tool_call("submit_answer", {"answer": "Final [1]"}),
                _tool_call("search_documents", {"query": "never executed"}),
            ]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        self.assertEqual(result.answer, "Final")
        self.assertEqual(len(retrieval.calls), 1)  # second search skipped

    def test_ask_user_wins_over_trailing_submit(self):
        # [ask_user, submit_answer]: the accepted clarifying question must not
        # be overridden by a submit in the same batch.
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[
                _tool_call("ask_user", {"question": "Which fiscal year?"}),
                _tool_call("submit_answer", {"answer": "Overriding answer"}),
            ]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        self.assertEqual(result.needs_info, "Which fiscal year?")
        self.assertNotEqual(result.answer, "Overriding answer")

    def test_query_data_results_allow_a_clarifying_question(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("query_data", {
                "sql": "SELECT name FROM scoped_documents LIMIT 1",
            })]),
            _result(tool_calls=[_tool_call("ask_user", {
                "question": "Which date range should I use?",
                "partial_answer": "I found the document record.",
            })]),
        ])
        with patch(
            "services.ai.rag.sql_tool.run_scoped_query",
            return_value=SimpleNamespace(
                rows=[{"name": "Policy"}], row_count=1, truncated=False,
            ),
        ):
            retrieval = StubRetrieval(results=[])
            retrieval.db_session_factory = lambda: None
            result = _agent(gateway, retrieval).run_turn(
                conversation=SimpleNamespace(
                    organization_id="org-1", workspace_id="ws-1", user_id="user-1",
                ),
                recent_turns=[],
                older_summary="",
                standalone="When was this document uploaded?",
                budget=PromptBudget.resolve(AIConfig()),
                document_ids=None,
                query="When was this document uploaded?",
            )

        self.assertEqual(result.needs_info, "Which date range should I use?")
        self.assertIn("I found the document record.", result.answer)

    def test_not_found_with_marker_is_preserved_not_replaced(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "answer": (
                    "I won't be able to help with this one, as it isn't covered "
                    "by the knowledge base in this workspace. [1]"
                ),
            })]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        # Marker present → not "pure" → model text kept, citation validated.
        self.assertIn("won't be able to help", result.answer)
        self.assertEqual(len(result.citations), 1)

    def test_pure_not_found_replaced_with_canned_reply(self):
        # With sources in the pool, the first not-found claim gets one
        # verification nudge; a repeated not-found is then accepted.
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "answer": NOT_FOUND_ANSWER,
            })]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "answer": NOT_FOUND_ANSWER,
            })]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        self.assertEqual(result.answer, NOT_FOUND_ANSWER)
        self.assertEqual(result.citations, [])

    def test_not_found_with_sources_gets_one_verification_nudge(self):
        # A flaky not-found after a successful search gets exactly ONE nudge
        # to reconsider; a real answer then lands with citations.
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "answer": NOT_FOUND_ANSWER,
            })]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "answer": "The reimbursement limit is 5000 per claim [1].",
            })]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        self.assertNotEqual(result.answer, NOT_FOUND_ANSWER)
        self.assertEqual(len(result.citations), 1)

    def test_malformed_json_args_do_not_blank_the_answer(self):
        # submit_answer with unparseable JSON used to persist an empty answer.
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call("submit_answer", "{not json")]),
            _result(tool_calls=[_tool_call("submit_answer", {"answer": "Recovered [1]."})]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        self.assertIn("Recovered", result.answer)

    def test_turn_sources_exposed_for_audit_row(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call("submit_answer", {"answer": "Done [1]"})]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        self.assertEqual(len(result.turn_sources), 1)
        self.assertEqual(result.turn_sources[0]["chunk_id"], "c1")
        self.assertEqual(result.turn_sources[0]["source_no"], 1)


# --- 3. AnswerService.generate --------------------------------------------------


class TestAnswerService(unittest.TestCase):
    def _generate(self, text: str, n_chunks: int = 2):
        gateway = FakeGateway([_result(text=text)])
        service = AnswerService(gateway, AIConfig())
        return service.generate(
            query="q",
            history=[],
            older_summary="",
            retrieval=RetrievalResult(chunks=[_chunk(i) for i in range(1, n_chunks + 1)]),
            budget=PromptBudget.resolve(AIConfig()),
            timeout=5.0,
        )

    def test_cited_partial_answer_preserved(self):
        result = self._generate(
            "The agreement does not specify a deadline, but the notice period is 30 days [2]."
        )
        self.assertIn("30 days", result.answer)
        self.assertNotEqual(result.answer, NOT_FOUND_ANSWER)
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(result.citations[0]["chunk_ids"], ["c2"])

    def test_pure_not_found_replaced_with_canned(self):
        result = self._generate(NOT_FOUND_ANSWER)
        self.assertEqual(result.answer, NOT_FOUND_ANSWER)
        self.assertEqual(result.citations, [])

    def test_needs_info_still_extracted(self):
        result = self._generate(
            "The notice period is 30 days [2]\n[NEEDS_INFO] Which fiscal year applies?"
        )
        self.assertEqual(result.needs_info, "Which fiscal year applies?")
        self.assertIn("30 days", result.answer)
        self.assertEqual(len(result.citations), 1)

    def test_uncited_answer_is_flagged_incomplete(self):
        result = self._generate("The notice period is 30 days.")
        # Attributing this answer to every source is a KNOWN DEFECT —
        # the desired behavior (no fabricated citations) is an xfail in
        # tests/characterization/test_known_defect_regressions.py. Only the
        # degradation signal is a contract here; do not assert the
        # all-sources citation list as correct.
        self.assertFalse(result.citations_complete)

    def test_generate_does_not_stream_provisional_answer_text(self):
        text = (
            "The notice period is thirty days [1]. More details are stated below "
            "with the relevant terms, conditions, and exceptions."
        )
        gateway = FakeGateway([_result(text=text)])
        streamed = []
        service = AnswerService(gateway, AIConfig())
        result = service.generate(
            query="q",
            history=[],
            older_summary="",
            retrieval=RetrievalResult(chunks=[_chunk(1)]),
            budget=PromptBudget.resolve(AIConfig()),
            timeout=5.0,
            on_token=streamed.append,
        )

        # No provisional draft streaming: on_token stays silent; the answer
        # is delivered once, complete, with citations validated in code.
        self.assertEqual(streamed, [])
        self.assertIn("thirty days", result.answer)


# --- 4. Acknowledgment gate (orchestrator) --------------------------------------


class TestSubstantiveRequestGuards(unittest.TestCase):
    """MIGRATION-RETIRE (structured-output migration): heuristic greeting/substantive gate.

    Typed planning replaces this short-circuit. Keep green during the
    migration, then delete/replace — do not preserve as a routing contract.
    """

    def test_greeting_only(self):
        self.assertTrue(is_greetingish_short("hey"))
        self.assertTrue(is_greetingish_short("good morning"))

    def test_greeting_prefix_does_not_hide_content_request(self):
        for query in (
            "hey explain this clause",
            "hi review the agreement",
            "hello extract the renewal date",
            "hey find the termination section",
            "hi verify clause 4.2",
        ):
            with self.subTest(query=query):
                self.assertFalse(is_greetingish_short(query))
                self.assertTrue(contains_substantive_question(query))

    def test_imperative_content_requests_are_substantive(self):
        for query in (
            "review the contract",
            "analyse the risk section",
            "extract all renewal dates",
            "identify the termination clause",
            "translate clause 4.2",
        ):
            with self.subTest(query=query):
                self.assertTrue(contains_substantive_question(query))


class TestAcknowledgmentGate(unittest.TestCase):
    def test_acknowledgments_detected(self):
        from services.ai.rag.orchestrator import _is_pure_acknowledgment

        for q in ("thanks!", "Thank you.", "ok", "Got it", "sounds good"):
            self.assertTrue(_is_pure_acknowledgment(q), q)

    def test_answers_are_not_acknowledgments(self):
        from services.ai.rag.orchestrator import _is_pure_acknowledgment

        for q in ("Q1 2024", "yes, the supplier agreement", "the notice period is 30 days", ""):
            self.assertFalse(_is_pure_acknowledgment(q), q)


# --- 5. Greeting acknowledgment on canned replies -------------------------------


class TestGreetingAcknowledgment(unittest.TestCase):
    """MIGRATION-RETIRE (structured-output migration): greeting-prefix heuristic.

    Deterministic greeting decoration may survive, but the routing decision
    that triggers it moves to typed planning.
    """

    def test_greeting_prefix_prepended(self):
        from services.ai.rag.answer import with_greeting

        for q in ("Hola amigos!! what is the reimbursement limit ?", "Hi, what is X?", "Good morning team — penalties?"):
            self.assertEqual(with_greeting(q, "X"), "Hi there! X", q)

    def test_no_greeting_unchanged(self):
        from services.ai.rag.answer import with_greeting

        for q in ("what is the reimbursement limit?", "Hibernation is a state...", "History of Rome", None):
            self.assertEqual(with_greeting(q, "X"), "X", q)

    def test_agent_canned_not_found_acknowledges_greeting(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call("submit_answer", {"answer": NOT_FOUND_ANSWER})]),
            _result(tool_calls=[_tool_call("submit_answer", {"answer": NOT_FOUND_ANSWER})]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        agent = _agent(gateway, retrieval)
        conversation = SimpleNamespace(organization_id="org-1", workspace_id="ws-1")
        result = agent.run_turn(
            conversation=conversation,
            recent_turns=[],
            older_summary="",
            standalone="What is the reimbursement limit?",
            budget=PromptBudget.resolve(AIConfig()),
            document_ids=None,
            query="Hola amigos!! what is the reimbursement limit ?",
        )
        self.assertTrue(result.answer.startswith("Hi there! "))
        self.assertIn("isn't covered by the knowledge base", result.answer)


# --- 6. Capability-question gate (orchestrator) ----------------------------------


class TestCapabilityGate(unittest.TestCase):
    """MIGRATION-RETIRE (structured-output migration): regex capability-question gate.

    Replaced by typed planning; keep only as a current-behavior net until
    then.
    """

    def test_capability_questions_match(self):
        from services.ai.rag.orchestrator import _CAPABILITY_RE

        for q in (
            "what can you do?",
            "what can you help me with ??",
            "why ? what can you help me with ?? list it all",
            "hey, what do you do",
            "how can you help me?",
            "how can you help me with anything?",
            "list your capabilities",
            "list all what you can do",
            "what are you for?",
            "what can I ask you about?",
            "what's your purpose",
            "what capabilities do you have",
            "what do you offer",
            "what about tool you have access to?",
            "what tools do you have access to?",
            "which integrations can you use?",
        ):
            self.assertTrue(_CAPABILITY_RE.match(q.strip()), q)

    def test_document_questions_do_not_match(self):
        from services.ai.rag.orchestrator import _CAPABILITY_RE

        for q in (
            "how can you help me understand clause 4.2?",
            "what can you tell me about the reimbursement policy?",
            "why does clause 4.2 exist?",
            "how do you handle terminations in the agreement?",
            "what does the supplier agreement say about notice periods?",
        ):
            self.assertFalse(_CAPABILITY_RE.match(q.strip()), q)

    def test_tool_capability_answer_skips_retrieval_and_model_generation(self):
        from services.ai.rag.orchestrator import RagOrchestrator

        class FakeDb:
            def __init__(self):
                self.messages = []

            def add(self, message):
                self.messages.append(message)

            def commit(self):
                pass

        class FakeGateway:
            provider_name = "unused"

            def complete(self, **kwargs):
                raise AssertionError("capability response should not call the model")

        config = AIConfig()
        orchestrator = RagOrchestrator(config, db_session_factory=None)
        orchestrator._gateway_lazy = lambda: FakeGateway()
        orchestrator.history.fetch_turns = lambda *args, **kwargs: []
        orchestrator.history.build_history_context = lambda *args, **kwargs: (
            self.fail("capability response should not build model history")
        )
        db = FakeDb()

        answer = orchestrator.answer_query(
            db,
            conversation=SimpleNamespace(
                id="conversation",
                organization_id="org",
                workspace_id=None,
                user_id="user",
            ),
            query="what about tool you have access to?",
        )

        self.assertIn("MCP integrations", answer.content)
        self.assertIn("compare document versions", answer.content)
        self.assertEqual(answer.intent, "small_talk")
        self.assertEqual(len(db.messages), 2)

    def test_typo_greetings_are_not_substantive(self):
        from services.ai.rag.guards import contains_substantive_question, is_greetingish_short

        for q in ("wad up ?", "hey how are things", "sup ?", "hola amigos !!"):
            self.assertFalse(contains_substantive_question(q), q)
            self.assertTrue(is_greetingish_short(q), q)

        # Longer or document-vocabulary messages must NOT match.
        for q in ("what is the reimbursement limit ?", "wad up about the notice period ?", "explain the notice period"):
            self.assertTrue(contains_substantive_question(q), q)
            self.assertFalse(is_greetingish_short(q), q)

    def test_contains_substantive_question_excludes_capability(self):
        from services.ai.rag.orchestrator import _contains_substantive_question

        self.assertFalse(
            _contains_substantive_question("why ? what can you help me with ?? list it all")
        )
        self.assertTrue(
            _contains_substantive_question("how can you help me understand clause 4.2?")
        )


# --- 7. Unified router (pipeline mode) ------------------------------------------


class TestUnifiedRouter(unittest.TestCase):
    """MIGRATION-RETIRE (structured-output migration): parser for the legacy router's
    free-text JSON decision. Typed output makes these fail-open parsing
    cases obsolete.
    """

    def _router(self, reply_text: str, raises: Exception | None = None):
        from services.ai.rag.router import RouterService

        class GW:
            def __init__(self, text, exc):
                self.text, self.exc = text, exc
                self.calls = []

            def complete(self, **kw):
                self.calls.append(kw)
                if self.exc:
                    raise self.exc
                return GenerationResult(text=self.text, model="m", provider="p")

        return RouterService(GW(reply_text, raises), AIConfig())

    def test_parses_structured_decision(self):
        reply = (
            '```json\n{"standalone_question": "What are the penalties in '
            'clause 4.2 of the supplier agreement?", "intent": "document_qa",'
            ' "is_compound": true, "confidence": 0.9}\n```'
        )
        decision = self._router(reply).route(
            "what about clause 4.2?",
            [{"role": "user", "content": "show me the supplier agreement"}],
        )
        self.assertIn("clause 4.2 of the supplier agreement", decision.standalone_question)
        self.assertEqual(decision.intent, "document_qa")
        self.assertTrue(decision.is_compound)
        self.assertEqual(decision.router, "unified")

    def test_routes_external_state_to_mcp_with_available_tool_context(self):
        router = self._router(
            '{"standalone_question": "What is the current status of PR 142?",'
            '"intent": "document_qa", "is_compound": false, "confidence": 0.9,'
            '"source": "mcp"}'
        )
        tools = [{
            "server": "github",
            "name": "get_pull_request",
            "description": "Get current pull request state and review status",
        }]

        decision = router.route(
            "What is the current status of PR 142?",
            [],
            available_mcp_tools=tools,
        )

        self.assertEqual(decision.source, "mcp")
        self.assertIn("github/get_pull_request", router.gateway.calls[0]["messages"][0]["content"])

    def test_unknown_intent_fails_open_to_document_qa(self):
        decision = self._router(
            '{"standalone_question": "x", "intent": "weird", "is_compound": false}'
        ).route("hello?", [])
        self.assertEqual(decision.intent, "document_qa")

    def test_unparseable_output_falls_back_to_raw_query(self):
        decision = self._router("I think it is about documents.").route("what is the reimbursement limit?", [])
        self.assertEqual(decision.standalone_question, "what is the reimbursement limit?")
        self.assertEqual(decision.intent, "document_qa")
        self.assertFalse(decision.is_compound)
        self.assertEqual(decision.router, "unified_fallback")

    def test_provider_error_fails_open(self):
        decision = self._router("", raises=RuntimeError("boom")).route("notice period?", [])
        self.assertEqual(decision.standalone_question, "notice period?")
        self.assertEqual(decision.intent, "document_qa")
        self.assertEqual(decision.router, "unified_fallback")

    def test_provider_error_with_mcp_tools_escalates_source_to_uncertain(self):
        decision = self._router("", raises=RuntimeError("boom")).route(
            "current PR status?",
            [],
            available_mcp_tools=[{
                "server": "github",
                "name": "get_pull_request",
                "description": "Current pull request state",
            }],
        )
        self.assertEqual(decision.source, "uncertain")

    def test_cancellation_is_not_swallowed_by_fail_open(self):
        cancelled = GatewayCancelled("client disconnected")
        with self.assertRaises(GatewayCancelled) as raised:
            self._router("", raises=cancelled).route("notice period?", [])
        self.assertIs(raised.exception, cancelled)

    def test_clamps_confidence(self):
        decision = self._router(
            '{"standalone_question": "x", "intent": "document_qa", "confidence": 5}'
        ).route("x", [])
        self.assertEqual(decision.confidence, 1.0)


class TestPipelineMcpRouting(unittest.TestCase):
    """MIGRATION-RETIRE (structured-output migration): legacy source-aware router dispatch.

    Replaced by the typed TurnDecision source; do not preserve these
    keyword-trigger expectations as requirements.
    """

    def test_legacy_router_uses_source_aware_call_when_mcp_tools_exist(self):
        from services.ai.rag.orchestrator import RagOrchestrator

        class GW:
            def __init__(self):
                self.calls = []

            def complete(self, **kwargs):
                self.calls.append(kwargs)
                return GenerationResult(
                    text=(
                        '{"standalone_question": "Current PR status?", '
                        '"intent": "document_qa", "is_compound": false, '
                        '"confidence": 0.9, "source": "mcp"}'
                    ),
                    model="m",
                    provider="p",
                )

        config = SimpleNamespace(rag_router="legacy", intent_timeout=8.0)
        orchestrator = RagOrchestrator(config, db_session_factory=None)
        gateway = GW()
        orchestrator._gateway = gateway

        decision = orchestrator._route(
            "Current PR status?",
            [],
            "",
            None,
            available_mcp_tools=[{
                "server": "github",
                "name": "get_pull_request",
                "description": "Get current pull request state",
            }],
        )

        self.assertEqual(decision.source, "mcp")
        self.assertEqual(len(gateway.calls), 1)

    def test_pipeline_mcp_decision_dispatches_to_agentic_loop(self):
        from services.ai.rag.orchestrator import RagOrchestrator
        from services.ai.rag.router import RoutingDecision

        config = AIConfig(rag_mode="pipeline", rag_router="unified")
        orchestrator = RagOrchestrator(config, db_session_factory=None)
        gateway = SimpleNamespace(provider_name="test")
        orchestrator._gateway_lazy = lambda: gateway
        orchestrator.history.fetch_turns = lambda *args, **kwargs: []
        orchestrator.history.build_history_context = lambda *args, **kwargs: SimpleNamespace(
            recent_turns=[],
            older_summary="",
        )
        orchestrator._pending_needs_info = lambda *args, **kwargs: None
        orchestrator._cache_probe = lambda *args, **kwargs: (None, None)
        decision = RoutingDecision(
            standalone_question="What is the current status of PR 142?",
            intent="document_qa",
            is_compound=False,
            confidence=0.9,
            router="unified",
            source="mcp",
        )
        routed = {}

        def route(*args, **kwargs):
            routed.update(kwargs)
            return decision

        answer = SimpleNamespace(content="mcp answer")

        def answer_agentic(*args, **kwargs):
            routed["agentic_query"] = kwargs["query"]
            return answer

        orchestrator._route = route
        orchestrator._answer_agentic = answer_agentic

        class FakeBridge:
            healthy = True

            def routing_catalog(self):
                return [{
                    "server": "github",
                    "name": "get_pull_request",
                    "description": "Get current pull request state",
                }]

            def close(self):
                pass

        class FakeDb:
            def add(self, _message):
                pass

            def commit(self):
                pass

            def get(self, *_args):
                return SimpleNamespace(id="user")

        with patch(
            "services.mcp_service.get_active_mcp_config",
            return_value=object(),
        ), patch(
            "services.mcp_gateway.build_mcp_bridge",
            return_value=FakeBridge(),
        ):
            result = orchestrator.answer_query(
                FakeDb(),
                conversation=SimpleNamespace(
                    id="conversation",
                    organization_id="org",
                    workspace_id=None,
                    user_id="user",
                ),
                query="What is the current status of PR 142?",
            )

        self.assertIs(result, answer)
        self.assertEqual(routed["available_mcp_tools"][0]["server"], "github")
        self.assertEqual(
            routed["agentic_query"],
            "What is the current status of PR 142?",
        )


# --- 8. Agentic conversational routing ------------------------------------------


class TestAgenticConversationalRouting(unittest.TestCase):
    """MIGRATION-RETIRE (structured-output migration): prose-coverage answer acceptance.

    These assertions encode which plain-text responses were "close enough"
    under the old heuristics; typed answer drafts replace the acceptance
    rules.
    """

    def test_reply_conversationally_accepted_for_capability_question(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("reply_conversationally", {
                "message": "I search your uploaded documents and answer questions about them with cited sources.",
            })]),
        ])
        retrieval = StubRetrieval()
        result = _run(
            _agent(gateway, retrieval),
            standalone="what can you help me with ??",
        )
        self.assertEqual(retrieval.calls, [])  # no search happened
        self.assertIn("documents", result.answer)
        self.assertEqual(result.citations, [])
        self.assertEqual(result.intent, "small_talk")

    def test_reply_conversationally_rejected_for_substantive_question(self):
        # SAFETY NET: a substantive question must never be answered
        # conversationally — the model is forced to search.
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("reply_conversationally", {
                "message": "Sure, the reimbursement limit is 5000.",
            })]),
            _result(tool_calls=[_tool_call("search_documents", {"query": "what is the reimbursement limit"})]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "answer": "From the documents: the reimbursement limit is 5000 per claim [1].",
            })]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval), standalone="what is the reimbursement limit ?")

        self.assertEqual(len(retrieval.calls), 1)  # forced search happened
        self.assertEqual(result.intent, "document_qa")
        self.assertIn("reimbursement limit", result.answer)

    def test_plain_thanks_answered_conversationally(self):
        # "thanks" carries no question signal — the model may reply
        # conversationally without a forced search (fixes the old failure
        # where "thanks" produced the canned not-found reply).
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("reply_conversationally", {
                "message": "You're welcome — happy to help whenever you need it.",
            })]),
        ])
        retrieval = StubRetrieval()
        result = _run(_agent(gateway, retrieval), standalone="thanks!")
        self.assertEqual(result.intent, "small_talk")
        self.assertEqual(retrieval.calls, [])

    def test_plain_text_answer_accepted_for_small_talk(self):
        # Regression: the grounding gate used to trap conversational text
        # answers in the search-nudge loop until the cap produced a canned
        # reply. A plain-text answer to a deterministically non-document
        # message must be accepted as the conversational reply.
        gateway = FakeGateway([_result(text="Hey there! Ready to dig into your documents.")])
        retrieval = StubRetrieval()
        result = _run(_agent(gateway, retrieval), standalone="what's up ?")
        self.assertEqual(result.intent, "small_talk")
        self.assertEqual(retrieval.calls, [])
        self.assertIn("documents", result.answer)

    def test_plain_text_answer_to_substantive_question_still_nudged(self):
        gateway = FakeGateway([
            _result(text="Sure, the reimbursement limit is 5000."),  # no search → leak attempt
            _result(tool_calls=[_tool_call("search_documents", {"query": "what is the reimbursement limit"})]),
            _result(tool_calls=[_tool_call("submit_answer", {"answer": "From the documents: the reimbursement limit is 5000 per claim [1]."})]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval), standalone="what is the reimbursement limit ?")
        self.assertEqual(len(retrieval.calls), 1)  # forced search happened
        self.assertEqual(result.intent, "document_qa")
        self.assertNotIn("retirement plan", result.answer)

    def test_submit_answer_without_evidence_is_rejected(self):
        generic_response = (
            "Understood — that's how I'll handle every question you send. "
            "I'm ready when you are."
        )
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("submit_answer", {
                "answer": generic_response,
            })]),
            _result(tool_calls=[_tool_call("search_documents", {
                "query": "what about tools?",
            })]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "answer": NOT_FOUND_ANSWER,
            })]),
        ])
        retrieval = StubRetrieval()

        result = _run(
            _agent(gateway, retrieval),
            standalone="what about tools ?",
        )

        self.assertEqual(len(retrieval.calls), 1)
        self.assertEqual(result.answer, NOT_FOUND_ANSWER)
        self.assertNotIn("Understood", result.answer)

    def test_plain_text_answer_with_sources_must_use_submit(self):
        # GROUNDING INVARIANT: a plain-text answer cannot be verified against
        # the retrieved sources, so it must never be accepted as final — the
        # model is redirected to submit_answer (this is the path that let
        # parametric knowledge surface as a final answer after searches).
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(text="The reimbursement limit is a policy figure defined by the company."),
            _result(tool_calls=[_tool_call("submit_answer", {"answer": "From the documents: the reimbursement limit is 5000 per claim [1]."})]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval), standalone="what is the reimbursement limit ?")

        # The parametric text was NOT accepted; the tool-delivered answer was.
        self.assertNotIn("retirement savings plan", result.answer)
        self.assertIn("reimbursement limit is 5000", result.answer)
        self.assertEqual(len(result.citations), 1)

    def test_plain_text_not_found_still_terminates(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(text=NOT_FOUND_ANSWER),  # nudge fires (sources exist)
            _result(text=NOT_FOUND_ANSWER),  # repeated → accepted
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval), standalone="what is the reimbursement limit ?")
        self.assertEqual(result.answer, NOT_FOUND_ANSWER)
        self.assertEqual(result.citations, [])

    def test_list_documents_returns_concise_pages(self):
        docs = [
            {"document_id": f"d{i}", "document_name": f"Doc {i:02d}.pdf",
             "media_type": "pdf", "ingested_at": "2026-12-01T10:00:00+00:00",
             "chunk_count": 10 + i, "about": f"About document {i}"}
            for i in range(30)
        ]
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("list_documents", {})]),
            _result(tool_calls=[_tool_call("list_documents", {"offset": 25})]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "answer": "The workspace has 30 documents [1].",
                "source_nos": [1],
            })]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "answer": "Done listing.",
            })]),
        ])
        retrieval = StubRetrieval(documents=docs)
        result = _run(_agent(gateway, retrieval), standalone="what documents do you have?")

        # Two pages were fetched (25 + 5); the answer text is model-provided.
        self.assertEqual(result.status, "complete")
        tool_results = [s for s in result.steps if s["metadata"].get("tool") == "list_documents"
                        and s["category"].value == "tool_result"]
        self.assertEqual(len(tool_results), 2)
        self.assertEqual(tool_results[0]["metadata"]["total_documents"], 30)
        self.assertEqual(tool_results[0]["metadata"]["returned"], 25)
        self.assertEqual(tool_results[1]["metadata"]["returned"], 5)

    def test_list_documents_empty_scope(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("list_documents", {})]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "answer": NOT_FOUND_ANSWER,
            })]),
        ])
        retrieval = StubRetrieval(documents=[])
        result = _run(_agent(gateway, retrieval), standalone="what documents do you have?")
        self.assertEqual(result.citations, [])

    def test_not_found_without_any_evidence_tool_is_rejected(self):
        # Regression: "What do you know about me?" came back as the canned
        # not-found wording on a zero-tool turn — the model claimed the
        # knowledge base was empty without ever searching. The claim must
        # now force an evidence tool (search) before it is accepted.
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("submit_answer", {
                "answer": NOT_FOUND_ANSWER,
            })]),
            # forced evidence pass: search returns nothing relevant, then the
            # not-found wording becomes acceptable
            _result(tool_calls=[_tool_call("search_documents", {"query": "q"})]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "answer": NOT_FOUND_ANSWER,
            })]),
        ])
        retrieval = StubRetrieval(results=[[]])  # search finds nothing
        result = _run(_agent(gateway, retrieval))
        self.assertEqual(result.answer, NOT_FOUND_ANSWER)
        # exactly one search was forced before acceptance
        self.assertEqual(len(retrieval.calls), 1)

    def test_plain_text_not_found_without_search_is_rejected(self):
        gateway = FakeGateway([
            _result(text=NOT_FOUND_ANSWER),           # no tool call at all
            _result(tool_calls=[_tool_call("search_documents", {"query": "q"})]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "answer": NOT_FOUND_ANSWER,
            })]),
        ])
        retrieval = StubRetrieval(results=[[]])
        result = _run(_agent(gateway, retrieval))
        self.assertEqual(result.answer, NOT_FOUND_ANSWER)
        self.assertEqual(len(retrieval.calls), 1)

    def test_gateway_error_mid_loop_degrades_to_sources(self):
        from services.ai.gateways.base import GatewayError

        class ExplodingGateway(FakeGateway):
            def complete(self, **kwargs):
                if len(self.complete_calls) >= 1:  # first call OK (search), second explodes
                    raise GatewayError("Generation hit the output cap")
                return super().complete(**kwargs)

        gateway = ExplodingGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval), standalone="what is the reimbursement limit?")

        self.assertEqual(len(retrieval.calls), 1)  # search happened
        self.assertIn("generation limit", result.answer)
        self.assertEqual(len(result.citations), 1)  # sources-backed
        self.assertEqual(result.status, "degraded")

    def test_gateway_error_before_any_search_propagates(self):
        from services.ai.gateways.base import GatewayError

        class ExplodingGateway(FakeGateway):
            def complete(self, **kwargs):
                raise GatewayError("Generation hit the output cap")

        with self.assertRaises(GatewayError):
            _run(_agent(ExplodingGateway([]), StubRetrieval()))

    def test_followup_hint_reaches_the_model(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q"})]),
            _result(tool_calls=[_tool_call("submit_answer", {"answer": "Done [1]"})]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        agent = _agent(gateway, retrieval)
        conversation = SimpleNamespace(organization_id="org-1", workspace_id="ws-1")
        agent.run_turn(
            conversation=conversation,
            recent_turns=[],
            older_summary="",
            standalone="Q1 2024",
            budget=PromptBudget.resolve(AIConfig()),
            document_ids=None,
            query="Q1 2024",
            followup_hint="Which fiscal year?",
        )
        first_user = gateway.complete_calls[0]["messages"][-1]["content"]
        self.assertIn("Which fiscal year?", first_user)
        self.assertIn("clarifying question", first_user)


if __name__ == "__main__":
    unittest.main()
