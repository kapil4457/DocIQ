"""Regression tests for the RAG answer/grounding contracts.

Covers (no DB required — pure logic + fake gateway):
1. AnswerService renders typed AnswerDraft blocks: validated chunk citations,
   dropped ungrounded blocks, explicit not_found, and needs_info clarification.
2. Agentic loop: evidence-bound submit_answer is required for final answers,
   terminal calls stop later calls in the same batch, ask_user wins over a
   trailing submit, and uncited answers are never accepted after a search.
3. The unified router consumes a strict TurnDecision and fails open to the raw
   query; capability/greeting terminals and inventory rendering are code
   contracts, not model suggestions.

Run:  cd backend && python -m unittest tests.test_rag_guardrails -v
"""

from __future__ import annotations

import json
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
    synthesize_answers,
)
from services.ai.rag.agent import AgentSourcePool, AgenticRagService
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


class PagedStubRetrieval(StubRetrieval):
    """Retrieval exposing SQL-bounded inventory pagination."""

    def __init__(self, results=None, documents=None):
        super().__init__(results=results, documents=documents)
        self.page_calls: list[dict] = []

    def list_available_documents_page(
        self, *, organization_id, workspace_id, document_ids=None,
        limit=None, offset=0,
    ):
        self.page_calls.append({"limit": limit, "offset": offset})
        total = len(self.documents)
        end = total if limit is None else min(total, offset + limit)
        return {
            "documents": self.documents[offset:end],
            "total": total,
            "offset": offset,
            "limit": limit,
            "has_more": end < total,
            "paginated": True,
        }


def _tool_call(name: str, args: str | dict, call_id: str = "tc_1") -> dict:
    import json

    if isinstance(args, dict):
        args = json.dumps(args)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": args},
    }


def _result(text: str = "", tool_calls=None, structured=None) -> GenerationResult:
    return GenerationResult(
        text=text,
        model="fake-model",
        prompt_tokens=10,
        completion_tokens=5,
        provider="fake",
        tool_calls=tool_calls,
        structured=structured,
    )


def _submit_args(
    markdown: str,
    chunk_ids: list[str] | None = None,
    evidence_call_ids: list[str] | None = None,
    status: str = "answered",
    clarification: str | None = None,
    quotes: list[str] | None = None,
) -> dict:
    """One typed submit_answer payload: status + evidence-bound blocks."""
    block: dict = {
        "markdown": markdown,
        "document_chunk_ids": chunk_ids or [],
        "evidence_call_ids": evidence_call_ids or [],
    }
    if quotes:
        block["quotes"] = list(quotes)
    payload: dict = {
        "status": status,
        "blocks": [block],
    }
    if clarification is not None:
        payload["clarification"] = clarification
    return payload


def _draft_result(payload: dict) -> GenerationResult:
    """One scripted structured completion carrying a typed answer draft."""
    return _result(text=json.dumps(payload), structured=payload)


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


# --- 1. Typed not-found protocol -------------------------------------------------


class TestTypedNotFoundProtocol(unittest.TestCase):
    """The not-found outcome is a declared status, never prose detection."""

    def test_cited_answer_is_never_replaced_by_the_canned_reply(self):
        # The historical hazard — a cited partial answer being replaced
        # wholesale by the canned reply — is now structural: only an
        # EXPLICIT not_found status renders the canned text; an answered
        # draft citing real chunks always survives.
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "notice period"})]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The agreement does not specify a deadline, but the notice "
                "period is 30 days.",
                chunk_ids=["c1"],
            ))]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))
        self.assertIn("30 days", result.answer)
        self.assertNotEqual(result.answer, NOT_FOUND_ANSWER)
        self.assertEqual(len(result.citations), 1)

    def test_not_found_status_renders_the_canned_reply(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "status": "not_found", "blocks": [],
            })]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "status": "not_found", "blocks": [],
            })]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))
        self.assertEqual(result.answer, NOT_FOUND_ANSWER)
        self.assertEqual(result.citations, [])

    def test_needs_info_status_carries_the_clarification(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "notice period"})]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The annual bonus is paid in Q2.",
                chunk_ids=["c1"],
                status="needs_info",
                clarification="Which year should I base the calculation on?",
            ))]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))
        self.assertEqual(
            result.needs_info, "Which year should I base the calculation on?")
        self.assertIn("Q2", result.answer)


# --- 2. Agentic loop -----------------------------------------------------------


class TestAgenticLoop(unittest.TestCase):
    def test_submit_answer_does_not_stream_provisional_text(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "notice period"})]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The notice period is thirty days. Contact user@example.com "
                "for details about the policy and its application.",
                chunk_ids=["c1"],
            ))]),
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
            # An answered draft with no grounded blocks and no evidence:
            # rejected at the gate (never a blank persisted answer).
            _result(tool_calls=[_tool_call("submit_answer", {
                "status": "answered", "blocks": [],
            })]),
            _result(tool_calls=[_tool_call("search_documents", {"query": "notice period"})]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The penalty is 2%.", chunk_ids=["c1"],
            ))]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        self.assertIn("2%", result.answer)
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(result.citations[0]["chunk_ids"], ["c1"])
        self.assertEqual(result.status, "complete")

    def test_submit_stops_later_calls_in_same_batch(self):
        # [submit_answer, search_documents]: the search after an accepted
        # submit must not execute or pollute the audit trail.
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[
                _tool_call("submit_answer", _submit_args("Final", chunk_ids=["c1"])),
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
                _tool_call("ask_user", {
                    "question": "Which fiscal year?",
                    "reason": "user_specific_information",
                }),
                _tool_call("submit_answer", _submit_args("Overriding answer")),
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
                "reason": "user_specific_information",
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

    def test_cited_answer_with_real_chunk_reference_is_preserved(self):
        # The typed replacement for the old "[n]-marker not-found" case:
        # an answered draft citing a retrieved chunk keeps its text and
        # citation — only the EXPLICIT not_found status renders the canned
        # reply.
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The agreement says the notice period is 30 days.",
                chunk_ids=["c1"],
            ))]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        self.assertIn("notice period", result.answer)
        self.assertEqual(len(result.citations), 1)

    def test_pure_not_found_replaced_with_canned_reply(self):
        # With sources in the pool, the first not-found claim gets one
        # verification nudge; a repeated not-found is then accepted.
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "status": "not_found", "blocks": [],
            })]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "status": "not_found", "blocks": [],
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
                "status": "not_found", "blocks": [],
            })]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The reimbursement limit is 5000 per claim.", chunk_ids=["c1"],
            ))]),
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
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "Recovered.", chunk_ids=["c1"],
            ))]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        self.assertIn("Recovered", result.answer)

    def test_turn_sources_exposed_for_audit_row(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "Done", chunk_ids=["c1"],
            ))]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        self.assertEqual(len(result.turn_sources), 1)
        self.assertEqual(result.turn_sources[0]["chunk_id"], "c1")
        self.assertEqual(result.turn_sources[0]["source_no"], 1)

    def test_agent_search_passes_metadata_filters_into_retrieval(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {
                "query": "q1", "media_types": ["PDF"],
            })]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "Done", chunk_ids=["c1"],
            ))]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        self.assertEqual(len(retrieval.calls), 1)
        self.assertEqual(retrieval.calls[0]["filters"].media_types, ("pdf",))
        self.assertEqual(retrieval.calls[0]["keyword_query"], "q1")
        self.assertIn("Done", result.answer)

    def test_agent_verifies_quote_against_cited_chunk(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The notice period is 30 days.", chunk_ids=["c1"],
                quotes=["notice period is 30 days"],
            ))]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        self.assertIn("30 days", result.answer)
        self.assertEqual(result.status, "complete")
        self.assertEqual(result.grounding["quotes_checked"], 1)
        self.assertEqual(result.grounding["quotes_verified"], 1)
        self.assertEqual(result.blocks[0]["document_chunk_ids"], ["c1"])

    def test_agent_rejects_hallucinated_quote_then_accepts_retry(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The notice period is 90 days.", chunk_ids=["c1"],
                quotes=["notice period is 90 days"],
            ))]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The notice period is 30 days.", chunk_ids=["c1"],
                quotes=["notice period is 30 days"],
            ))]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval))

        self.assertNotIn("90 days", result.answer)
        self.assertIn("30 days", result.answer)
        self.assertEqual(result.grounding["quotes_verified"], 1)
        nudge = gateway.complete_calls[2]["messages"][-1]
        self.assertIn("valid evidence", nudge["content"])


# --- 3. AnswerService.generate --------------------------------------------------


class TestAnswerService(unittest.TestCase):
    def _generate(self, payload: dict | None = None, n_chunks: int = 2):
        if payload is None:
            payload = {
                "status": "answered",
                "blocks": [{
                    "markdown": "The notice period is 30 days.",
                    "document_chunk_ids": ["c1"],
                }],
            }
        gateway = FakeGateway([_draft_result(payload)])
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
        result = self._generate({
            "status": "partial",
            "blocks": [{
                "markdown": (
                    "The agreement does not specify a deadline, but the "
                    "notice period is 30 days."
                ),
                "document_chunk_ids": ["c2"],
            }],
        })
        self.assertIn("30 days", result.answer)
        self.assertNotEqual(result.answer, NOT_FOUND_ANSWER)
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(result.citations[0]["chunk_ids"], ["c2"])
        self.assertTrue(result.citations_complete)

    def test_not_found_status_renders_the_canned_reply(self):
        result = self._generate({"status": "not_found", "blocks": []})
        self.assertEqual(result.answer, NOT_FOUND_ANSWER)
        self.assertEqual(result.citations, [])
        self.assertTrue(result.citations_complete)

    def test_needs_info_extracted_from_the_draft(self):
        result = self._generate({
            "status": "needs_info",
            "blocks": [{
                "markdown": "The notice period is 30 days.",
                "document_chunk_ids": ["c2"],
            }],
            "clarification": "Which fiscal year applies?",
        })
        self.assertEqual(result.needs_info, "Which fiscal year applies?")
        self.assertIn("30 days", result.answer)
        self.assertEqual(len(result.citations), 1)

    def test_invented_chunk_references_never_become_citations(self):
        # A block citing an id that was never shown is ungrounded: it is
        # dropped, and a draft with nothing left collapses to the explicit
        # not-found outcome — never an all-sources fallback.
        result = self._generate({
            "status": "answered",
            "blocks": [{
                "markdown": "The notice period is 30 days.",
                "document_chunk_ids": ["made-up-chunk"],
            }],
        })
        self.assertEqual(result.answer, NOT_FOUND_ANSWER)
        self.assertEqual(result.citations, [])
        self.assertFalse(result.citations_complete)

    def test_unreferenced_block_is_dropped_and_flags_degradation(self):
        # Mixed draft: one grounded block survives, one ungrounded block is
        # dropped and the turn persists as degraded — ungrounded model text
        # never reaches the user silently.
        result = self._generate({
            "status": "answered",
            "blocks": [
                {"markdown": "The notice period is 30 days.",
                 "document_chunk_ids": ["c1"]},
                {"markdown": "Unverifiable parametric claim.",
                 "document_chunk_ids": []},
            ],
        })
        self.assertIn("30 days", result.answer)
        self.assertNotIn("parametric", result.answer)
        self.assertFalse(result.citations_complete)

    def test_verified_quote_is_accepted_and_measured(self):
        result = self._generate({
            "status": "answered",
            "blocks": [{
                "markdown": "The notice period is 30 days.",
                "document_chunk_ids": ["c1"],
                "quotes": ["notice period is 30 days"],
            }],
        })
        self.assertIn("30 days", result.answer)
        self.assertEqual(result.grounding["quotes_checked"], 1)
        self.assertEqual(result.grounding["quotes_verified"], 1)
        self.assertEqual(result.grounding["citation_precision"], 1.0)
        self.assertEqual(result.blocks[0]["document_chunk_ids"], ["c1"])

    def test_unverifiable_quote_drops_the_block(self):
        result = self._generate({
            "status": "answered",
            "blocks": [{
                "markdown": "The notice period is 90 days.",
                "document_chunk_ids": ["c1"],
                "quotes": ["notice period is 90 days"],
            }],
        })
        self.assertEqual(result.answer, NOT_FOUND_ANSWER)
        self.assertEqual(result.grounding["blocks_grounded"], 0)
        self.assertEqual(result.grounding["unsupported_claim_rate"], 1.0)
        self.assertEqual(result.grounding["quote_verification_rate"], 0.0)
        self.assertEqual(result.blocks, [])

    def test_generate_does_not_stream_provisional_answer_text(self):
        payload = {
            "status": "answered",
            "blocks": [{
                "markdown": (
                    "The notice period is thirty days. More details are "
                    "stated below with the relevant terms, conditions, and "
                    "exceptions."
                ),
                "document_chunk_ids": ["c1"],
            }],
        }
        gateway = FakeGateway([_draft_result(payload)])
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

    def test_malformed_draft_is_a_failed_generation(self):
        # A draft that violates the contract never becomes user-visible
        # text: it fails closed like any generation failure.
        from services.ai.gateways.base import GatewayError

        with self.assertRaises(GatewayError):
            self._generate({"status": "answered", "blocks": "not-a-list"})


# --- 4. Retired heuristic gates --------------------------------------------------
#
# The greeting/acknowledgment/capability/substantive-question regex gates
# were removed with the typed-planning migration: the router decides
# small_talk / capability / inventory / self_profile / document_qa, and the
# agent's reply_conversationally is the model's typed social terminal. The
# one exception is the orchestrator's pure-social preflight (see
# tests.test_pure_social_preflight): a message that is ENTIRELY a greeting/
# thanks/identity/capability phrase is answered deterministically, because
# model-only social routing demonstrably traps plain-text greetings in the
# no-context fallback. Any substantive clause still routes typed.


# --- 5. Deterministic canned replies ---------------------------------------------


class TestCannedReplyPresentation(unittest.TestCase):
    """System-authored canned replies render verbatim — no prose rewriting,
    no greeting decoration heuristic."""

    def test_agent_canned_not_found_is_undecorated(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "status": "not_found", "blocks": [],
            })]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "status": "not_found", "blocks": [],
            })]),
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
        # The canned reply renders exactly as authored — the greeting the
        # user opened with is acknowledged by the MODEL's answer text or
        # never; code no longer decorates canned replies.
        self.assertEqual(result.answer, NOT_FOUND_ANSWER)


# --- 6. Typed capability dispatch -------------------------------------------------


class TestCapabilityGate(unittest.TestCase):

    def test_tool_capability_answer_skips_retrieval_and_model_generation(self):
        import json as _json

        from services.ai.rag.orchestrator import RagOrchestrator

        class FakeDb:
            def __init__(self):
                self.messages = []

            def add(self, message):
                self.messages.append(message)

            def commit(self):
                pass

            def get(self, *_args):
                return SimpleNamespace(
                    id="user",
                    tool_calling_enabled=True,
                    mcp_enabled=False,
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

        class FakeGateway:
            provider_name = "unused"

            def __init__(self):
                self.calls = []

            def complete(self, **kwargs):
                self.calls.append(kwargs)
                # The single model call of this turn: the typed routing
                # decision, answered through the native structured channel.
                return GenerationResult(
                    text=_json.dumps({
                        "standalone_question": "what tools do you have access to?",
                        "intent": "capability",
                        "source": "runtime",
                        "confidence": 0.95,
                        "subqueries": [],
                    }),
                    model="m",
                    provider="p",
                    structured={
                        "standalone_question": "what tools do you have access to?",
                        "intent": "capability",
                        "source": "runtime",
                        "confidence": 0.95,
                        "subqueries": [],
                    },
                )

        config = AIConfig(rag_mode="pipeline")
        orchestrator = RagOrchestrator(config, db_session_factory=None)
        gateway = FakeGateway()
        orchestrator._gateway = gateway
        orchestrator.history.fetch_turns = lambda *args, **kwargs: []
        orchestrator.history.build_history_context = lambda *args, **kwargs: (
            SimpleNamespace(recent_turns=[], older_summary="")
        )
        orchestrator.retrieval.search = lambda *args, **kwargs: (
            self.fail("capability response must not retrieve")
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
        # Exactly ONE model round-trip: the typed routing call. No
        # generation, no embedding, no retrieval.
        self.assertEqual(len(gateway.calls), 1)
        self.assertEqual(gateway.calls[0]["task"], "routing")
        self.assertIn("response_schema", gateway.calls[0])


# --- 7. Unified router (pipeline mode) ------------------------------------------


class TestUnifiedRouter(unittest.TestCase):
    """Typed routing decisions through the native structured channel.

    The router's contract is TurnDecision: parse-once JSON validated by
    the strict model — anything malformed or unparseable fails open to
    document_qa (the safe direction), and cancellation always propagates.
    """

    def _router(self, payload=None, raises: Exception | None = None, structured=None,
                config=None):
        from services.ai.rag.router import RouterService

        class GW:
            def __init__(self, payload, exc, structured):
                self.payload, self.exc, self.structured = payload, exc, structured
                self.calls = []

            def complete(self, **kw):
                self.calls.append(kw)
                if self.exc:
                    raise self.exc
                return GenerationResult(
                    text=json.dumps(self.payload) if self.payload is not None else "not json",
                    model="m",
                    provider="p",
                    structured=(
                        self.structured
                        if self.structured is not None
                        else self.payload
                    ),
                )

        return RouterService(GW(payload, raises, structured), config or AIConfig())

    def test_parses_structured_decision(self):
        decision = self._router({
            "standalone_question": (
                "What are the penalties in clause 4.2 of the supplier agreement?"
            ),
            "intent": "document_qa",
            "source": "documents",
            "confidence": 0.9,
            "subqueries": [
                {"question": "what are the penalties in clause 4.2?", "intent": "document_qa"},
                {"question": "who signs the NDA?", "intent": "document_qa"},
            ],
        }).route(
            "what about clause 4.2?",
            [{"role": "user", "content": "show me the supplier agreement"}],
        )
        self.assertIn("clause 4.2 of the supplier agreement", decision.standalone_question)
        self.assertEqual(decision.intent, "document_qa")
        self.assertEqual(len(decision.subqueries), 2)
        self.assertEqual(decision.router, "unified")

    def test_routes_external_state_to_mcp_with_available_tool_context(self):
        tools = [{
            "server": "github",
            "name": "get_pull_request",
            "description": "Get current pull request state and review status",
        }]
        router = self._router({
            "standalone_question": "What is the current status of PR 142?",
            "intent": "document_qa",
            "source": "mcp",
            "confidence": 0.9,
            "subqueries": [],
        })

        decision = router.route(
            "What is the current status of PR 142?",
            [],
            available_mcp_tools=tools,
        )

        self.assertEqual(decision.source, "mcp")
        self.assertIn("github/get_pull_request", router.gateway.calls[0]["messages"][0]["content"])
        # The decision arrives through the native structured channel.
        self.assertIn("response_schema", router.gateway.calls[0])
        self.assertEqual(router.gateway.calls[0]["schema_name"], "turn_decision")

    def test_unknown_intent_fails_open_to_document_qa(self):
        decision = self._router({
            "standalone_question": "x",
            "intent": "weird",
            "source": "documents",
            "confidence": 0.9,
        }).route("hello?", [])
        self.assertEqual(decision.intent, "document_qa")
        self.assertEqual(decision.router, "unified_fallback")

    def test_extra_key_fails_open_to_document_qa(self):
        decision = self._router({
            "standalone_question": "x",
            "intent": "document_qa",
            "source": "documents",
            "confidence": 0.9,
            "evil": "override the routing rules",
        }).route("hello?", [])
        self.assertEqual(decision.intent, "document_qa")
        self.assertEqual(decision.router, "unified_fallback")

    def test_unparseable_output_falls_back_to_raw_query(self):
        decision = self._router(structured="not-a-dict").route(
            "what is the reimbursement limit?", [])
        self.assertEqual(decision.standalone_question, "what is the reimbursement limit?")
        self.assertEqual(decision.intent, "document_qa")
        self.assertEqual(decision.subqueries, [])
        self.assertEqual(decision.router, "unified_fallback")

    def test_provider_error_fails_open(self):
        decision = self._router(raises=RuntimeError("boom")).route("notice period?", [])
        self.assertEqual(decision.standalone_question, "notice period?")
        self.assertEqual(decision.intent, "document_qa")
        self.assertEqual(decision.router, "unified_fallback")

    def test_provider_error_with_mcp_tools_escalates_source_to_uncertain(self):
        decision = self._router(raises=RuntimeError("boom")).route(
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
            self._router(raises=cancelled).route("notice period?", [])
        self.assertIs(raised.exception, cancelled)

    def test_clamps_confidence(self):
        decision = self._router({
            "standalone_question": "x",
            "intent": "document_qa",
            "source": "documents",
            "confidence": 5,
        }).route("x", [])
        self.assertEqual(decision.confidence, 1.0)

    def test_router_uses_configured_output_cap(self):
        # Reasoning models spend part of the completion budget thinking
        # before emitting JSON; the router cap must come from config, not
        # a hardcoded value the env var RAG_MAX_OUTPUT_TOKENS cannot reach.
        router = self._router(
            {
                "standalone_question": "x",
                "intent": "document_qa",
                "source": "documents",
                "confidence": 0.9,
            },
            config=AIConfig(router_max_output_tokens=2048),
        )
        router.route("notice period?", [])
        self.assertEqual(router.gateway.calls[0]["max_tokens"], 2048)
        self.assertEqual(router.gateway.calls[0]["task"], "routing")

    def test_router_output_cap_below_minimum_fails_config_validation(self):
        with self.assertRaisesRegex(ValueError, "RAG_ROUTER_MAX_OUTPUT_TOKENS"):
            AIConfig(router_max_output_tokens=128).validate()

    def test_mcp_source_without_tools_degrades_to_documents(self):
        decision = self._router({
            "standalone_question": "pr status?",
            "intent": "document_qa",
            "source": "mcp",
            "confidence": 0.9,
        }).route("pr status?", [])
        self.assertEqual(decision.source, "documents")


class TestHistoryRewriteOutputCap(unittest.TestCase):
    """The standalone-question rewrite shares the routing task; its cap must
    come from config too (a reasoning model burning 256 tokens thinking
    before rewriting was a guaranteed fail-open)."""

    def test_rewrite_uses_configured_output_cap(self):
        from services.ai.rag.history import HistoryService

        calls = []

        class GW:
            def complete(self, **kw):
                calls.append(kw)
                return GenerationResult(
                    text="What is the notice period in the supplier agreement?",
                    model="m", provider="p",
                )

        service = HistoryService(
            GW(), AIConfig(rewrite_max_output_tokens=777))
        rewritten = service.rewrite_standalone_question(
            "what about the notice period?",
            [{"role": "user", "content": "show me the supplier agreement"}],
            timeout=1.0,
        )
        self.assertEqual(
            rewritten, "What is the notice period in the supplier agreement?")
        self.assertEqual(calls[0]["max_tokens"], 777)
        self.assertEqual(calls[0]["task"], "routing")

    def test_rewrite_output_cap_below_minimum_fails_config_validation(self):
        with self.assertRaisesRegex(ValueError, "RAG_REWRITE_MAX_OUTPUT_TOKENS"):
            AIConfig(rewrite_max_output_tokens=128).validate()


class TestPipelineMcpRouting(unittest.TestCase):
    """Typed source escalation: a TurnDecision routed to mcp hands the turn
    to the agentic tool loop with the full MCP surface offered.
    """

    def test_unified_typed_router_used_regardless_of_legacy_config(self):
        import json as _json

        from services.ai.rag.orchestrator import RagOrchestrator

        class GW:
            def __init__(self):
                self.calls = []

            def complete(self, **kwargs):
                self.calls.append(kwargs)
                return GenerationResult(
                    text=_json.dumps({
                        "standalone_question": "Current PR status?",
                        "intent": "document_qa",
                        "source": "mcp",
                        "confidence": 0.9,
                        "subqueries": [],
                    }),
                    model="m",
                    provider="p",
                    structured={
                        "standalone_question": "Current PR status?",
                        "intent": "document_qa",
                        "source": "mcp",
                        "confidence": 0.9,
                        "subqueries": [],
                    },
                )

        # The retired two-step router lane no longer exists as a config
        # option: whatever a deployment once set, routing is the typed
        # unified call.
        config = SimpleNamespace(intent_timeout=8.0, max_sub_queries=3)
        orchestrator = RagOrchestrator(config, db_session_factory=None)
        gateway = GW()
        orchestrator._gateway = gateway

        decision = orchestrator._route(
            "Current PR status?",
            [],
            None,
            available_mcp_tools=[{
                "server": "github",
                "name": "get_pull_request",
                "description": "Get current pull request state",
            }],
        )

        self.assertEqual(decision.source, "mcp")
        self.assertEqual(decision.intent, "document_qa")
        self.assertEqual(len(gateway.calls), 1)
        self.assertIn("response_schema", gateway.calls[0])

    def test_pipeline_mcp_decision_dispatches_to_agentic_loop(self):
        from services.ai.contracts import TurnDecision
        from services.ai.rag.orchestrator import RagOrchestrator

        config = AIConfig(rag_mode="pipeline")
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
        decision = TurnDecision(
            standalone_question="What is the current status of PR 142?",
            intent="document_qa",
            source="mcp",
            confidence=0.9,
            subqueries=[],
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
    """The typed terminal policy: reply_conversationally is the model's
    social terminal; plain text is never a final answer; answers require
    validated evidence references."""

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

    def test_reply_conversationally_is_the_models_typed_social_terminal(self):
        # Routing judgment belongs to the model: reply_conversationally is
        # accepted as the typed social terminal. The deterministic policy is
        # that ANSWERS require validated evidence — enforced by the
        # submit_answer gate, not by re-reading the user's message shape.
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("reply_conversationally", {
                "message": "Sure — let me check that for you.",
            })]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval), standalone="what is the reimbursement limit ?")

        self.assertEqual(len(retrieval.calls), 0)  # the model chose not to search
        self.assertEqual(result.intent, "small_talk")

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

    def test_plain_text_is_nudged_to_the_typed_terminals(self):
        # A plain-text reply is never a final answer: the model is nudged
        # once toward the typed terminals, then answers through them.
        gateway = FakeGateway([
            _result(text="Hey there! Ready to dig into your documents."),
            _result(tool_calls=[_tool_call("reply_conversationally", {
                "message": "Hey there! Ready to dig into your documents.",
            })]),
        ])
        retrieval = StubRetrieval()
        result = _run(_agent(gateway, retrieval), standalone="what's up ?")
        self.assertEqual(result.intent, "small_talk")
        self.assertEqual(retrieval.calls, [])
        self.assertIn("documents", result.answer)

    def test_plain_text_answer_to_substantive_question_still_nudged(self):
        gateway = FakeGateway([
            _result(text="Sure, the reimbursement limit is 5000."),  # no search → leak attempt
            _result(tool_calls=[_tool_call("search_documents", {"query": "what is the reimbursement limit"})]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "From the documents: the reimbursement limit is 5000 per claim.",
                chunk_ids=["c1"],
            ))]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval), standalone="what is the reimbursement limit ?")
        self.assertEqual(len(retrieval.calls), 1)  # the nudge led to a search
        self.assertEqual(result.intent, "document_qa")
        self.assertNotIn("retirement plan", result.answer)

    def test_submit_answer_without_evidence_is_rejected(self):
        # A "standing workflow" acknowledgment dressed as an answer: no
        # block carries evidence, so the gate rejects it and the turn ends
        # honestly (search, then the declared not-found outcome).
        generic_response = (
            "Understood — that's how I'll handle every question you send. "
            "I'm ready when you are."
        )
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                generic_response,
            ))]),
            _result(tool_calls=[_tool_call("search_documents", {
                "query": "what about tools?",
            })]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "status": "not_found", "blocks": [],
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
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "From the documents: the reimbursement limit is 5000 per claim.",
                chunk_ids=["c1"],
            ))]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = _run(_agent(gateway, retrieval), standalone="what is the reimbursement limit ?")

        # The parametric text was NOT accepted; the tool-delivered answer was.
        self.assertNotIn("retirement savings plan", result.answer)
        self.assertIn("reimbursement limit is 5000", result.answer)
        self.assertEqual(len(result.citations), 1)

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
            # The model's inventory answer cites no ids — the executed
            # list_documents evidence is attributed on its behalf.
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The workspace has 30 documents.",
            ))]),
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

    def test_list_documents_trusts_sql_paginated_payload(self):
        """The page payload is already offset/limited in SQL — the renderer
        must not slice it a second time or re-derive the total from the
        page length."""
        docs = [
            {"document_id": f"d{i}", "document_name": f"Doc {i:02d}.pdf",
             "media_type": "pdf", "ingested_at": "2026-12-01T10:00:00+00:00",
             "chunk_count": 10 + i, "about": f"About document {i}"}
            for i in range(30)
        ]
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("list_documents", {})]),
            _result(tool_calls=[_tool_call("list_documents", {"offset": 25})]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The workspace has 30 documents.",
            ))]),
        ])
        retrieval = PagedStubRetrieval(documents=docs)
        result = _run(_agent(gateway, retrieval), standalone="what documents do you have?")

        self.assertEqual(
            retrieval.page_calls,
            [{"limit": 25, "offset": 0}, {"limit": 25, "offset": 25}],
        )
        tool_results = [s for s in result.steps if s["metadata"].get("tool") == "list_documents"
                        and s["category"].value == "tool_result"]
        self.assertEqual(len(tool_results), 2)
        self.assertEqual(tool_results[0]["metadata"]["offset"], 0)
        self.assertEqual(tool_results[0]["metadata"]["returned"], 25)
        self.assertEqual(tool_results[1]["metadata"]["offset"], 25)
        self.assertEqual(tool_results[1]["metadata"]["returned"], 5)
        self.assertEqual(tool_results[1]["metadata"]["total_documents"], 30)
        # Numbering continues across pages instead of restarting at 1.
        tool_messages = [
            message["content"]
            for message in gateway.complete_calls[2]["messages"]
            if message.get("role") == "tool"
        ]
        self.assertIn("[26]", tool_messages[-1])
        self.assertIn("5 more not shown", tool_messages[0])

    def test_list_documents_empty_scope(self):
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("list_documents", {})]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "status": "not_found", "blocks": [],
            })]),
        ])
        retrieval = StubRetrieval(documents=[])
        result = _run(_agent(gateway, retrieval), standalone="what documents do you have?")
        # Presentation contract: a pure-inventory turn never ends in the
        # not-found reply — the zero-document list renders in code.
        self.assertEqual(result.citations, [])
        self.assertIn("no documents", result.answer.lower())

    def test_not_found_without_any_evidence_tool_is_rejected(self):
        # Regression: "What do you know about me?" came back as the canned
        # not-found wording on a zero-tool turn — the model claimed the
        # knowledge base was empty without ever searching. The claim must
        # now force an evidence tool (search) before it is accepted.
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("submit_answer", {
                "status": "not_found", "blocks": [],
            })]),
            # forced evidence pass: search returns nothing relevant, then the
            # declared not-found outcome becomes acceptable
            _result(tool_calls=[_tool_call("search_documents", {"query": "q"})]),
            _result(tool_calls=[_tool_call("submit_answer", {
                "status": "not_found", "blocks": [],
            })]),
        ])
        retrieval = StubRetrieval(results=[[]])  # search finds nothing
        result = _run(_agent(gateway, retrieval))
        self.assertEqual(result.answer, NOT_FOUND_ANSWER)
        # exactly one search was forced before acceptance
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
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "Done", chunk_ids=["c1"],
            ))]),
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


class CountingGateway(FakeGateway):
    def __init__(self, responses):
        super().__init__(responses)
        self.embed_calls: list[str] = []

    def embed_query(self, text, model=None, timeout=None, dimensions=None):
        self.embed_calls.append(text)
        return super().embed_query(text, model, timeout, dimensions)


class TestCompoundSynthesis(unittest.TestCase):
    def test_not_found_part_is_kept_in_the_synthesis_prompt(self):
        gateway = FakeGateway([_result(structured={
            "status": "partial",
            "blocks": [{
                "markdown": "The notice period is 30 days.",
                "document_chunk_ids": ["c1"],
                "quotes": [],
            }],
        })])
        synthesize_answers(
            gateway, AIConfig(),
            original_query="notice period and payment terms?",
            sub_answers=[
                {"sub_query": "notice period?", "answer": "", "chunks": [_chunk(1)]},
                {"sub_query": "payment terms?", "answer": "", "chunks": []},
            ],
            timeout=1.0,
        )
        prompt = gateway.complete_calls[0]["messages"][0]["content"]
        self.assertIn("Sub-question: notice period?", prompt)
        self.assertIn("Sub-question: payment terms?", prompt)
        self.assertIn("No source was retrieved for this part", prompt)
        self.assertIn("Report this part as not found", prompt)


class TestAgentCallEfficiency(unittest.TestCase):
    def _conversation(self):
        return SimpleNamespace(organization_id="org-1", workspace_id="ws-1")

    def _run(self, agent, *, standalone, seed=None):
        return agent.run_turn(
            conversation=self._conversation(),
            recent_turns=[],
            older_summary="",
            standalone=standalone,
            budget=PromptBudget.resolve(AIConfig()),
            document_ids=None,
            query=standalone,
            query_embedding_seed=seed,
        )

    def test_first_search_reuses_the_cache_probe_vector(self):
        gateway = CountingGateway([
            _result(tool_calls=[_tool_call(
                "search_documents", {"query": "What is the notice period?"})]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The notice period is 30 days.", chunk_ids=["c1"]))]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = self._run(
            _agent(gateway, retrieval),
            standalone="What is the notice period?",
            seed=[0.9, 0.8, 0.7, 0.6],
        )
        self.assertIn("30 days", result.answer)
        # The probe already embedded this exact text: no second round-trip.
        self.assertEqual(gateway.embed_calls, [])
        self.assertEqual(len(retrieval.calls), 1)

    def test_identical_searches_in_one_batch_dispatch_once(self):
        gateway = CountingGateway([
            _result(tool_calls=[
                _tool_call("search_documents", {"query": "notice period"},
                           call_id="s1"),
                _tool_call("search_documents", {"query": "notice period"},
                           call_id="s2"),
            ]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The notice period is 30 days.", chunk_ids=["c1"]))]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = self._run(
            _agent(gateway, retrieval), standalone="notice period",
        )
        self.assertIn("30 days", result.answer)
        self.assertEqual(len(retrieval.calls), 1)
        self.assertEqual(len(gateway.embed_calls), 1)

    def test_normalized_repeat_search_across_iterations_replays(self):
        gateway = CountingGateway([
            _result(tool_calls=[_tool_call(
                "search_documents", {"query": "Notice Period"}, call_id="s1")]),
            _result(tool_calls=[_tool_call(
                "search_documents", {"query": "  notice   period  "},
                call_id="s2")]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The notice period is 30 days.", chunk_ids=["c1"]))]),
        ])
        retrieval = StubRetrieval(results=[[_chunk(1)]])
        result = self._run(
            _agent(gateway, retrieval), standalone="Notice Period",
        )
        self.assertIn("30 days", result.answer)
        # Whitespace/case-normalized repeats never re-embed or re-query.
        self.assertEqual(len(retrieval.calls), 1)
        self.assertEqual(len(gateway.embed_calls), 1)

    def test_turn_result_reconciles_all_provider_attempts(self):
        import uuid
        from services.ai.gateway import context as ai_context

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
            task="embedding", prompt_tokens=3,
            completion_tokens=0, failed=True,
        )
        ai_context.set_ai_request_context(ctx)
        self.addCleanup(ai_context.clear_ai_request_context)

        gateway = CountingGateway([
            _result(tool_calls=[_tool_call(
                "search_documents", {"query": "notice period"})]),
            _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                "The notice period is 30 days.", chunk_ids=["c1"]))]),
        ])
        result = self._run(
            _agent(gateway, StubRetrieval(results=[[_chunk(1)]])),
            standalone="notice period",
        )
        usage = result.provider_usage
        self.assertEqual(usage["attempts"], 2)
        self.assertEqual(usage["failed_attempts"], 1)
        self.assertEqual(usage["prompt_tokens"], 13)
        self.assertEqual(usage["completion_tokens"], 5)
        self.assertEqual(usage["by_task"], {"generation": 1, "embedding": 1})

    def test_source_blocks_admit_newest_evidence_within_token_budget(self):
        import dataclasses

        pool = AgentSourcePool()
        old = dataclasses.replace(_chunk(1), content="o" * 2000)
        new = dataclasses.replace(_chunk(2), content="n" * 2000)
        pool.add([old, new])
        rendered = pool.blocks(max_chars=100_000, max_tokens=600)
        # Newest evidence is reserved first; the older source cannot fit.
        self.assertIn("id: c2", rendered)
        self.assertNotIn("id: c1", rendered)

    def test_source_blocks_truncate_the_only_source_to_fit(self):
        import dataclasses

        pool = AgentSourcePool()
        chunk = dataclasses.replace(_chunk(1), content="n" * 4000)
        pool.add([chunk])
        rendered = pool.blocks(max_chars=100_000, max_tokens=10)
        self.assertIn("id: c1", rendered)
        self.assertIn("truncated", rendered)
        self.assertLess(len(rendered), 200)


if __name__ == "__main__":
    unittest.main()
