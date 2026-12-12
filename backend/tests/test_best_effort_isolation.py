"""Best-effort DB isolation + terminal failure normalization — DB-free tests.

Injected DB failures in best-effort work (cache probes/stores, history
summaries, tool audit rows) must never poison the request session: each
failure site explicitly rolls back, and the main turn continues to a
complete answer. Every NON-gateway terminal failure still leaves a failed
ANSWER record for the turn instead of vanishing mid-turn.
"""

from __future__ import annotations

import os
import sys
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("JWT_SECRET_KEY", "unit-test-secret")

from services.ai.config import AIConfig  # noqa: E402
from services.ai.rag.agent import AgenticRagService  # noqa: E402
from services.ai.rag.history import HistoryService  # noqa: E402
from services.ai.rag.orchestrator import RagOrchestrator  # noqa: E402
from services.ai.rag.retrieval import RetrievalResult, RetrievedChunk  # noqa: E402
from services.ai.tokens import PromptBudget  # noqa: E402
from services.ai.gateways.base import (  # noqa: E402
    BaseGateway,
    GatewayError,
    GenerationResult,
)
from database.models.chat import MessageCategory  # noqa: E402


def _config() -> AIConfig:
    return AIConfig(semantic_cache_enabled=True, semantic_cache_bypass=False)


class _ChainNone:
    """Chainable query stub: no rows anywhere."""

    def filter(self, *a, **k):
        return self

    def order_by(self, *a, **k):
        return self

    def first(self):
        return None

    def count(self):
        return 0


class FakeDb:
    """In-memory message journal used by the orchestrator/agent harnesses."""

    def __init__(self):
        self.messages: list = []
        self.rollbacks = 0

    def add(self, message):
        self.messages.append(message)

    def commit(self):
        pass

    def rollback(self):
        self.rollbacks += 1

    def get(self, model, pk):
        return None

    def query(self, *a, **k):
        return _ChainNone()


def _chunk(no: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chunk-{no}",
        document_id=uuid.uuid4(),
        version_id=uuid.uuid4(),
        document_name=f"Doc {no}",
        content=f"content {no}",
        distance=0.1,
        pages=[no],
    )


class FakeGateway(BaseGateway):
    provider_name = "fake"

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.complete_calls = 0

    def complete(self, **kwargs):
        self.complete_calls += 1
        if self.responses:
            return self.responses.pop(0)
        return GenerationResult(text="done", model="fake-model")

    def embed_query(self, text, model, timeout, dimensions=None, cancel_event=None):
        return [0.0, 0.1, 0.2, 0.3]


class StubRetrieval:
    def __init__(self, results=None):
        self.results = list(results or [])

    def search(self, **kwargs):
        return RetrievalResult(chunks=self.results.pop(0) if self.results else [])

    def list_available_documents(self, **kwargs):
        return []


def _conversation():
    return SimpleNamespace(
        id=uuid.uuid4(),
        organization_id="org-1",
        workspace_id="ws-1",
        user_id=uuid.uuid4(),
    )


# ---------------------------------------------------------------------------
# Cache probe isolation: an injected DB failure rolls back, never poisons
# ---------------------------------------------------------------------------


class _ScriptedExecuteDb(FakeDb):
    """Session whose execute() follows a script: each entry is either a
    value (returned through every terminal shape) or an exception to raise."""

    def __init__(self, script):
        super().__init__()
        self.script = list(script)
        self.raised: list = []

    def execute(self, *a, **k):
        entry = self.script.pop(0) if self.script else RuntimeError("no script")
        if isinstance(entry, Exception):
            self.raised.append(entry)
            raise entry

        class _Result:
            def one(self):
                return entry

            def scalar(self):
                return entry

            def scalar_one_or_none(self):
                return entry

            def first(self):
                return entry

        return _Result()


class TestCacheProbeIsolation(unittest.TestCase):
    def test_count_failure_rolls_back_and_never_breaks_the_probe(self):
        # The cache probe's DB reads fail mid-transaction. Each failure is
        # rolled back and the probe continues as a miss; the embedding it
        # already paid for is still returned for downstream reuse.
        db = _ScriptedExecuteDb([RuntimeError("relation is broken")])
        orchestrator = RagOrchestrator(_config(), db_session_factory=None)
        orchestrator._gateway = FakeGateway()

        hit, embedding = orchestrator._cache_probe(
            db,
            conversation=_conversation(),
            query="What is the notice period?",
            started=0.0,
            retrieval_metadata={},
        )
        self.assertIsNone(hit)
        self.assertEqual(embedding, [0.0, 0.1, 0.2, 0.3])
        self.assertGreaterEqual(db.rollbacks, 1)

    def test_lookup_failure_rolls_back_exactly_once_and_misses(self):
        # Watermark + exact miss + count succeed (5 entries), the SEMANTIC
        # lookup then fails: one explicit rollback, miss, embedding dropped.
        db = _ScriptedExecuteDb([
            (0, None),      # watermark
            None,           # exact-context miss
            5,              # entry count (not zero → semantic lookup runs)
            RuntimeError("vector index corrupted"),
        ])
        orchestrator = RagOrchestrator(_config(), db_session_factory=None)
        orchestrator._gateway = FakeGateway()

        hit, embedding = orchestrator._cache_probe(
            db,
            conversation=_conversation(),
            query="What is the notice period?",
            started=0.0,
            retrieval_metadata={},
        )
        self.assertIsNone(hit)
        self.assertIsNone(embedding)
        self.assertEqual(db.rollbacks, 1)


# ---------------------------------------------------------------------------
# History summary isolation
# ---------------------------------------------------------------------------


class TestHistorySummaryIsolation(unittest.TestCase):
    def test_summary_generation_failure_rolls_back_and_returns_cached(self):
        db = FakeDb()
        history = HistoryService(gateway=None, config=_config())

        conversation = SimpleNamespace(
            history_summary="cached summary",
            history_summarized_until=None,
        )
        older_turns = [
            {"role": "user", "content": "old question",
             "created_at": "2026-01-01T00:00:00"},
            {"role": "assistant", "content": "old answer",
             "created_at": "2026-01-01T00:01:00"},
        ]

        class _BoomGateway(FakeGateway):
            def complete(self, **kwargs):
                raise RuntimeError("summary provider exploded")

        history.gateway = _BoomGateway()
        summary = history._get_or_build_summary(
            db, conversation, older_turns, timeout=1.0
        )
        self.assertEqual(summary, "cached summary")
        self.assertEqual(db.rollbacks, 1)

    def test_summary_commit_failure_rolls_back_and_degrades_to_cached(self):
        class _CommitFailDb(FakeDb):
            def commit(self):
                raise RuntimeError("database is read-only")

        db = _CommitFailDb()
        history = HistoryService(gateway=FakeGateway(), config=_config())
        conversation = SimpleNamespace(
            history_summary="",
            history_summarized_until=None,
        )
        older_turns = [
            {"role": "user", "content": "old",
             "created_at": "2026-01-01T00:00:00"},
        ]
        # The failing commit never raises out of the best-effort summary
        # path; the turn continues without a summary.
        summary = history._get_or_build_summary(
            db, conversation, older_turns, timeout=1.0
        )
        self.assertEqual(summary, "")
        self.assertEqual(db.rollbacks, 1)


# ---------------------------------------------------------------------------
# Tool audit rows: persisted at execution time on an isolated session
# ---------------------------------------------------------------------------


class _AuditJournal:
    """Session factory producing per-call journal sessions. `fail_first`
    makes the next session's commit fail — the audit recorder must roll
    that session back, close it, and keep the turn alive."""

    def __init__(self, fail_first=0):
        self.sessions: list = []
        self.fail_first = fail_first

    def __call__(self):
        session = _AuditSession(self)
        self.sessions.append(session)
        return session


class _AuditSession(FakeDb):
    def __init__(self, journal):
        super().__init__()
        self._journal = journal
        self.closed_count = 0

    def commit(self):
        if self._journal.fail_first > 0:
            self._journal.fail_first -= 1
            raise RuntimeError("audit ledger unavailable")

    def close(self):
        self.closed_count += 1


class TestAgentAuditAtExecutionTime(unittest.TestCase):
    def test_tool_steps_are_recorded_the_moment_they_execute(self):
        from tests.test_rag_guardrails import _result, _tool_call

        agent = AgenticRagService(
            config=_config(),
            gateway=FakeGateway([
                _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
                _result(tool_calls=[_tool_call(
                    "submit_answer",
                    {"answer": "It is 30 days [1]."},
                )]),
            ]),
            retrieval=StubRetrieval(results=[[_chunk(1)]]),
            history=SimpleNamespace(),
        )
        recorded: list = []

        def on_step(step):
            recorded.append(step)

        result = agent.run_turn(
            conversation=_conversation(),
            recent_turns=[],
            older_summary="",
            standalone="What is the notice period?",
            budget=PromptBudget.resolve(_config()),
            document_ids=None,
            on_step=on_step,
        )
        # The search + submit produced tool steps that were handed to the
        # callback IN ORDER at execution time (not after the loop).
        categories = [s["category"] for s in recorded]
        self.assertIn(MessageCategory.TOOL_CALL, categories)
        self.assertIn(MessageCategory.TOOL_RESULT, categories)
        # The in-memory result still carries the full step list.
        self.assertGreaterEqual(len(result.steps), len(recorded))

    def test_audit_session_failure_rolls_back_and_closes_without_poisoning(self):
        from tests.test_rag_guardrails import _result, _tool_call

        journal = _AuditJournal(fail_first=1)
        orchestrator = RagOrchestrator(_config(), db_session_factory=journal)
        # The retrieval service is stubbed: the journal sessions are used
        # ONLY by the execution-time audit recorder under test.
        orchestrator.retrieval = StubRetrieval(results=[[_chunk(1)]])
        gateway = FakeGateway([
            _result(tool_calls=[_tool_call("search_documents", {"query": "q1"})]),
            _result(tool_calls=[_tool_call(
                "submit_answer", {"answer": "It is 30 days [1]."},
            )]),
        ])
        orchestrator._gateway = gateway

        class _HistoryCtx:
            recent_turns = []
            older_summary = ""

        assistant = orchestrator._answer_agentic(
            FakeDb(),
            conversation=_conversation(),
            query="What is the notice period?",
            standalone="What is the notice period?",
            history_context=_HistoryCtx(),
            retrieval_metadata={},
            budget=PromptBudget.resolve(_config()),
            started=0.0,
            document_ids=None,
            mcp_bridge=None,
        )
        # The turn COMPLETED despite the audit ledger failing once: the
        # audit session was rolled back and closed, the answer row stands.
        self.assertEqual(assistant.status, "complete")
        failed_sessions = [s for s in journal.sessions if s.rollbacks > 0]
        self.assertEqual(len(failed_sessions), 1)
        self.assertGreaterEqual(failed_sessions[0].closed_count, 1)


# ---------------------------------------------------------------------------
# Terminal failure normalization
# ---------------------------------------------------------------------------


class TestTerminalFailureNormalization(unittest.TestCase):
    def test_non_gateway_failure_leaves_a_failed_answer_record(self):
        db = FakeDb()
        orchestrator = RagOrchestrator(_config(), db_session_factory=None)
        orchestrator._gateway = FakeGateway()

        def explode(*a, **k):
            raise RuntimeError("usage ledger exploded mid-turn")

        orchestrator.history.fetch_turns = explode

        with self.assertRaises(RuntimeError):
            orchestrator.answer_query(
                db,
                conversation=_conversation(),
                query="What is the notice period?",
            )

        answers = [
            m for m in db.messages if m.category == MessageCategory.ANSWER
        ]
        self.assertEqual(len(answers), 1)
        failed = answers[0]
        self.assertEqual(failed.status, "failed")
        self.assertEqual(failed.metadata_json["error"], "turn_failed")
        self.assertEqual(failed.metadata_json["error_type"], "RuntimeError")
        # The poisoned session was rolled back BEFORE the failure record.
        self.assertGreaterEqual(db.rollbacks, 1)

    def test_gateway_failure_still_leaves_the_failed_answer_record(self):
        db = FakeDb()

        class _DownGateway(FakeGateway):
            def complete(self, **kwargs):
                raise GatewayError("all candidates failed")

        orchestrator = RagOrchestrator(_config(), db_session_factory=None)
        orchestrator._gateway = _DownGateway()

        orchestrator.history.fetch_turns = lambda *a, **k: []
        orchestrator.history.build_history_context = lambda *a, **k: SimpleNamespace(
            recent_turns=[], older_summary=""
        )

        with self.assertRaises(GatewayError):
            orchestrator.answer_query(
                db,
                conversation=_conversation(),
                query="What is the notice period?",
            )

        answers = [
            m for m in db.messages if m.category == MessageCategory.ANSWER
        ]
        self.assertEqual(len(answers), 1)
        self.assertEqual(answers[0].status, "failed")
        self.assertEqual(answers[0].metadata_json["error"], "generation_failed")


if __name__ == "__main__":
    unittest.main()
