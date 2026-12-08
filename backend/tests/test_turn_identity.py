"""Turn identity and lifecycle — DB-free unit tests.

Covers the turn contract pieces that do not need Postgres:
  * TurnContext identity/deadline math;
  * idempotency-key normalization;
  * the (conversation, key) request record lifecycle — replay of a
    completed record, fast-fail on an active one, retry after failure,
    and the concurrent-insert race (IntegrityError backstop);
  * per-conversation serialization — one active turn per conversation,
    independent conversations unaffected, lock released on every exit;
  * the chat service turn flow with a patched orchestrator — direct
    result references (user/assistant ids, turn sources), turn context
    propagation, and zero-execution replay.

The real-Postgres half (advisory locks, the unique constraint, parallel
turns across connections) lives in tests/test_turn_lifecycle_db.py
(RUN_DB_TESTS=1).
"""

from __future__ import annotations

import sys
import threading
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy.exc import IntegrityError  # noqa: E402

from database.models.chat import (  # noqa: E402
    TURN_STATUS_ACTIVE,
    TURN_STATUS_COMPLETE,
    TURN_STATUS_FAILED,
    ChatMessage,
    ChatTurnRequest,
)
import services.chat_service as chat_service_module  # noqa: E402
from services import turn_context as tc  # noqa: E402
from services.turn_context import (  # noqa: E402
    TurnContext,
    TurnInProgressError,
    conversation_turn_guard,
    find_turn_request,
    finish_turn_request,
    normalize_idempotency_key,
    register_turn_request,
)
from core.exception_handler import AppError, ConflictError  # noqa: E402


# ---------------------------------------------------------------------------
# TurnContext
# ---------------------------------------------------------------------------


class TestTurnContext(unittest.TestCase):
    def test_carries_the_turn_contract_fields(self):
        cancel = threading.Event()
        scope = SimpleNamespace(sharing_class="user")
        ctx = TurnContext(
            turn_id=uuid.uuid4(),
            request_id=uuid.uuid4(),
            conversation_id=uuid.uuid4(),
            user_message_id=uuid.uuid4(),
            idempotency_key="req-1",
            deadline=time.monotonic() + 30.0,
            cancel_event=cancel,
            scope=scope,
            mode="agentic",
        )
        self.assertFalse(ctx.expired())
        self.assertGreater(ctx.remaining_seconds(), 29.0)
        self.assertAlmostEqual(ctx.bounded_timeout(120.0), ctx.remaining_seconds(), places=5)
        self.assertIs(ctx.cancel_event, cancel)
        self.assertIs(ctx.scope, scope)
        self.assertEqual(ctx.mode, "agentic")

    def test_deadline_math_is_immutable_and_optional(self):
        ctx = TurnContext(
            turn_id=uuid.uuid4(),
            request_id=uuid.uuid4(),
            conversation_id=uuid.uuid4(),
        )
        self.assertIsNone(ctx.remaining_seconds())
        self.assertFalse(ctx.expired())
        self.assertEqual(ctx.bounded_timeout(45.0), 45.0)
        expired = TurnContext(
            turn_id=uuid.uuid4(),
            request_id=uuid.uuid4(),
            conversation_id=uuid.uuid4(),
            deadline=time.monotonic() - 1.0,
        )
        self.assertTrue(expired.expired())
        self.assertEqual(expired.bounded_timeout(45.0), 0.0)


class TestIdempotencyKeyNormalization(unittest.TestCase):
    def test_blank_and_missing_keys_are_absent(self):
        self.assertIsNone(normalize_idempotency_key(None))
        self.assertIsNone(normalize_idempotency_key(""))
        self.assertIsNone(normalize_idempotency_key("   "))

    def test_key_is_stripped_and_bounded(self):
        self.assertEqual(normalize_idempotency_key("  abc-123  "), "abc-123")
        long_key = "k" * 500
        self.assertEqual(len(normalize_idempotency_key(long_key)), tc.MAX_IDEMPOTENCY_KEY_CHARS)


# ---------------------------------------------------------------------------
# Stub session for the turn-request record helpers
# ---------------------------------------------------------------------------


def _expr_value(expr):
    right = getattr(expr, "right", None)
    return getattr(right, "value", None)


def _expr_column(expr):
    return str(getattr(expr, "left", ""))


class _TurnRequestQuery:
    def __init__(self, db) -> None:
        self._db = db
        self._criteria: dict[str, object] = {}

    def filter(self, *exprs):
        for expr in exprs:
            self._criteria[_expr_column(expr)] = _expr_value(expr)
        return self

    def first(self):
        # `miss_first` simulates the concurrent-insert race: the initial
        # lookup sees nothing, a rival request inserts, and only the
        # post-IntegrityError re-read finds the winner's record.
        if getattr(self._db, "miss_first", False):
            self._db.miss_first = False
            return None
        conversation_id = self._criteria.get("chat_turn_requests.conversation_id")
        key = self._criteria.get("chat_turn_requests.idempotency_key")
        for row in self._db.rows:
            if (
                str(getattr(row, "conversation_id", None)) == str(conversation_id)
                and getattr(row, "idempotency_key", None) == key
            ):
                return row
        return None


class FakeTurnDb:
    """Minimal session shape used by the turn-request helpers: an add/commit
    journal plus a (conversation, key) lookup over the COMMITTED rows (an
    added row only becomes visible after commit, exactly like a real
    session's transaction)."""

    def __init__(self, rows=None, fail_first_commit_with=None):
        self.rows: list = list(rows or [])
        self.pending: list = []
        self.commits = 0
        self.rollbacks = 0
        self._fail_commit = fail_first_commit_with
        self.closed = False

    def add(self, row):
        self.pending.append(row)

    def commit(self):
        if self._fail_commit is not None:
            failure, self._fail_commit = self._fail_commit, None
            self.pending.clear()
            raise failure
        self.commits += 1
        self.rows.extend(self.pending)
        self.pending.clear()

    def rollback(self):
        self.rollbacks += 1
        self.pending.clear()

    def close(self):
        self.closed = True

    def query(self, model):
        name = getattr(model, "__name__", None) or "ChatTurnRequest"
        if name == "ChatTurnRequest":
            return _TurnRequestQuery(self)
        raise AssertionError(f"unexpected query model {name}")


def _record(db, *, status, key="req-1", assistant_id=None, user_id=None):
    row = ChatTurnRequest(
        conversation_id=uuid.UUID(int=1),
        idempotency_key=key,
        user_id=user_id or uuid.UUID(int=99),
        turn_id=uuid.UUID(int=7),
        status=status,
        user_message_id=user_id,
        assistant_message_id=assistant_id,
    )
    db.rows.append(row)  # pre-committed fixture row
    return row


class TestTurnRequestRecords(unittest.TestCase):
    def setUp(self):
        self.db = FakeTurnDb()
        self.conversation_id = uuid.UUID(int=1)

    def test_no_key_means_no_record_and_no_replay_protection(self):
        row = register_turn_request(
            self.db, conversation_id=self.conversation_id, user_id=uuid.UUID(int=99),
            idempotency_key=None, turn_id=uuid.UUID(int=7),
            user_message_id=uuid.UUID(int=42), query="q",
        )
        self.assertIsNone(row)
        self.assertEqual(self.db.commits, 0)

    def test_fresh_key_registers_active_record(self):
        row = register_turn_request(
            self.db, conversation_id=self.conversation_id, user_id=uuid.UUID(int=99),
            idempotency_key="req-1", turn_id=uuid.UUID(int=7),
            user_message_id=uuid.UUID(int=42), query="q",
        )
        self.assertIsNotNone(row)
        self.assertEqual(row.status, TURN_STATUS_ACTIVE)
        self.assertEqual(self.db.commits, 1)

    def test_complete_record_is_returned_unchanged_for_replay(self):
        existing = _record(self.db, status=TURN_STATUS_COMPLETE,
                           assistant_id=uuid.UUID(int=55))
        row = register_turn_request(
            self.db, conversation_id=self.conversation_id, user_id=uuid.UUID(int=99),
            idempotency_key="req-1", turn_id=uuid.UUID(int=8),
            user_message_id=uuid.UUID(int=42), query="q",
        )
        self.assertIs(row, existing)
        self.assertEqual(row.status, TURN_STATUS_COMPLETE)

    def test_active_record_fails_fast(self):
        _record(self.db, status=TURN_STATUS_ACTIVE)
        with self.assertRaises(TurnInProgressError):
            register_turn_request(
                self.db, conversation_id=self.conversation_id, user_id=uuid.UUID(int=99),
                idempotency_key="req-1", turn_id=uuid.UUID(int=8),
                user_message_id=uuid.UUID(int=42), query="q",
            )

    def test_failed_record_is_reset_for_a_deliberate_retry(self):
        row = _record(self.db, status=TURN_STATUS_FAILED)
        result = register_turn_request(
            self.db, conversation_id=self.conversation_id, user_id=uuid.UUID(int=99),
            idempotency_key="req-1", turn_id=uuid.UUID(int=8),
            user_message_id=uuid.UUID(int=42), query="q",
        )
        self.assertIs(result, row)
        self.assertEqual(row.status, TURN_STATUS_ACTIVE)
        self.assertEqual(row.turn_id, uuid.UUID(int=8))
        self.assertIsNone(row.assistant_message_id)

    def test_concurrent_insert_race_rolls_back_and_re_reads(self):
        # The rival's record is invisible to the FIRST lookup (it inserts
        # in the window between our miss and our commit), so our insert
        # fails on the unique constraint and we re-read the winner.
        self.db._fail_commit = IntegrityError("INSERT", {}, Exception("dup"))
        _record(self.db, status=TURN_STATUS_ACTIVE)
        self.db.miss_first = True
        with self.assertRaises(TurnInProgressError):
            register_turn_request(
                self.db, conversation_id=self.conversation_id, user_id=uuid.UUID(int=99),
                idempotency_key="req-1", turn_id=uuid.UUID(int=8),
                user_message_id=uuid.UUID(int=42), query="q",
            )
        self.assertEqual(self.db.rollbacks, 1)

    def test_finish_records_result_references_and_is_best_effort(self):
        row = _record(self.db, status=TURN_STATUS_ACTIVE)
        finish_turn_request(
            self.db, row, status=TURN_STATUS_COMPLETE,
            assistant_message_id=uuid.UUID(int=55),
            user_message_id=uuid.UUID(int=56),
        )
        self.assertEqual(row.status, TURN_STATUS_COMPLETE)
        self.assertEqual(row.assistant_message_id, uuid.UUID(int=55))
        self.assertEqual(row.user_message_id, uuid.UUID(int=56))

        # A failing update rolls back and never raises into the turn.
        self.db._fail_commit = RuntimeError("db down")
        finish_turn_request(self.db, row, status=TURN_STATUS_FAILED)
        self.assertEqual(self.db.rollbacks, 1)

    def test_turn_in_progress_is_a_409_conflict(self):
        self.assertTrue(issubclass(TurnInProgressError, ConflictError))
        self.assertTrue(issubclass(TurnInProgressError, AppError))


# ---------------------------------------------------------------------------
# Per-conversation serialization
# ---------------------------------------------------------------------------


class _NoBindDb:
    """Stub session: no get_bind → the guard skips the Postgres advisory
    attempt and relies on the in-process registry (unit mode)."""

    def get_bind(self):
        raise NotImplementedError("no bind in unit tests")


class TestConversationTurnGuard(unittest.TestCase):
    def test_second_turn_for_same_conversation_fails_fast(self):
        db = _NoBindDb()
        cid = uuid.uuid4()
        with conversation_turn_guard(db, cid):
            with self.assertRaises(TurnInProgressError):
                with conversation_turn_guard(db, cid):
                    self.fail("a second concurrent turn must never start")

    def test_guard_releases_on_success_and_on_exception(self):
        db = _NoBindDb()
        cid = uuid.uuid4()
        with conversation_turn_guard(db, cid):
            pass
        with conversation_turn_guard(db, cid):
            pass

        with self.assertRaises(ValueError):
            with conversation_turn_guard(db, cid):
                raise ValueError("boom")
        # Released despite the exception — the next turn can start.
        with conversation_turn_guard(db, cid):
            pass

    def test_independent_conversations_proceed_in_parallel(self):
        db = _NoBindDb()
        cid_a, cid_b = uuid.uuid4(), uuid.uuid4()
        with conversation_turn_guard(db, cid_a):
            with conversation_turn_guard(db, cid_b):
                self.assertEqual(tc.in_flight_turns(), 2)
        self.assertEqual(tc.in_flight_turns(), 0)

    def test_concurrent_threads_one_winner_per_conversation(self):
        db = _NoBindDb()
        cid = uuid.uuid4()
        winners = []
        rejected = []
        barrier = threading.Barrier(4)

        def attempt(index: int):
            barrier.wait()
            try:
                with conversation_turn_guard(db, cid):
                    winners.append(index)
                    time.sleep(0.05)
            except TurnInProgressError:
                rejected.append(index)

        threads = [threading.Thread(target=attempt, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertEqual(len(winners), 1)
        self.assertEqual(len(rejected), 3)


# ---------------------------------------------------------------------------
# Chat service turn flow (patched orchestrator, scripted session)
# ---------------------------------------------------------------------------


def _column_of(expr):
    return str(getattr(expr, "left", ""))


def _value_of(expr):
    right = getattr(expr, "right", None)
    if right is None:
        return None
    value = getattr(right, "value", None)
    if value is not None:
        return value
    # SQLAlchemy renders `col == False/True` as the false()/true() SQL
    # constructs rather than bind parameters.
    kind = type(right).__name__
    if kind == "False_":
        return False
    if kind == "True_":
        return True
    return None


class _ScriptedQuery:
    def __init__(self, db, model_name):
        self._db = db
        self._model = model_name
        self._criteria: dict[str, object] = {}

    def filter(self, *exprs):
        for expr in exprs:
            self._criteria[_column_of(expr)] = _value_of(expr)
        return self

    def order_by(self, *a, **k):
        return self

    def first(self):
        return self._db.resolve(self._model, self._criteria)


class _ScriptedChatDb:
    """Session shape for the patched-orchestrator chat flow: conversation
    lookup, turn-record lookup and turn-scoped QUERY/RETRIEVAL row lookups."""

    def __init__(self, conversation, records=None, query_row=None, retrieval_row=None):
        self.conversation = conversation
        self.records = list(records or [])
        self.query_row = query_row
        self.retrieval_row = retrieval_row
        self.added: list = []
        self.commits = 0

    def add(self, row):
        self.added.append(row)
        # Turn-request records become visible to the (conversation, key)
        # lookup once added — the scripted session has no transaction
        # isolation to emulate beyond this.
        if isinstance(row, ChatTurnRequest):
            self.records.append(row)

    def commit(self):
        self.commits += 1

    def get(self, model, pk, *a, **k):
        name = getattr(model, "__name__", "")
        if name == "ChatMessage":
            return getattr(self, "assistant_by_id", {}).get(str(pk))
        return None

    def query(self, model, *a, **k):
        if getattr(model, "__name__", None) == "ChatConversation":
            return _ScriptedQuery(self, "ChatConversation")
        if getattr(model, "__name__", None) == "ChatTurnRequest":
            return _ScriptedQuery(self, "ChatTurnRequest")
        entity = getattr(getattr(model, "parent", None), "entity", None)
        entity_name = getattr(entity, "__name__", "") if entity is not None else ""
        if entity_name == "ChatMessage":
            return _ScriptedQuery(self, "ChatMessage.column")
        if getattr(model, "__name__", None) == "ChatMessage":
            return _ScriptedQuery(self, "ChatMessage")
        raise AssertionError(f"unexpected query model {model!r}")

    def resolve(self, model_name, criteria):
        if model_name == "ChatConversation":
            marker = str(criteria.get("chat_conversations.id"))
            if marker == str(self.conversation.id) and criteria.get(
                "chat_conversations.is_deleted"
            ) is False:
                return self.conversation
            return None
        if model_name == "ChatTurnRequest":
            key = criteria.get("chat_turn_requests.idempotency_key")
            for row in self.records:
                if row.idempotency_key == key:
                    return row
            return None
        if model_name == "ChatMessage.column":
            # _turn_query_message_id: select the QUERY row id by turn. The
            # scripted query_row is the (id,) tuple .first() returns.
            if (
                criteria.get("chat_messages.category") == "query"
                and criteria.get("chat_messages.turn_id") is not None
            ):
                return tuple(self.query_row)
            return None
        if model_name == "ChatMessage":
            if criteria.get("chat_messages.category") == "retrieval":
                return self.retrieval_row
            return None
        return None

    # -- helper used by the scripted resolver -----------------------------


def _conversation():
    return SimpleNamespace(
        id=uuid.UUID(int=1),
        organization_id=uuid.UUID(int=10),
        workspace_id=None,
        user_id=uuid.UUID(int=99),
        title="t",
    )


def _assistant_row():
    return SimpleNamespace(
        id=uuid.UUID(int=555),
        conversation_id=uuid.UUID(int=1),
        content="the answer",
        citations={"sources": [{"source_no": 1, "chunk_id": "c1"}]},
        status="complete",
    )


def _user_row(user_id=99):
    return SimpleNamespace(
        id=uuid.UUID(int=user_id),
        organizationId=uuid.UUID(int=10),
        role="participant",
    )


class TestChatServiceTurnFlow(unittest.TestCase):
    def _run_turn(self, db, *, user=None, query="What is the notice period?",
                  idempotency_key=None):
        user = user or _user_row()
        captured = {}

        class _StubOrchestrator:
            def __init__(self, config, db_session_factory=None):
                pass

            def answer_query(self, db, **kwargs):
                captured.update(kwargs)
                captured["db"] = db
                return _assistant_row()

        import unittest.mock as mock

        scope = SimpleNamespace(sharing_class="user")
        with mock.patch.object(chat_service_module, "turn_scope_from_conversation",
                               return_value=scope), \
                mock.patch.object(chat_service_module, "RagOrchestrator",
                                  _StubOrchestrator):
            result = chat_service_module.send_message_handler(
                db, db.conversation.id, user, query, None,
                idempotency_key=idempotency_key,
            )
        return result, captured

    def test_turn_context_and_direct_result_references(self):
        db = _ScriptedChatDb(
            _conversation(),
            query_row=(uuid.UUID(int=42),),
            retrieval_row=SimpleNamespace(
                metadata_json={"sources": [{"source_no": 1, "chunk_id": "c1"}]}
            ),
        )
        result, captured = self._run_turn(db)

        # Direct references: this turn's ids, never latest-row discovery.
        self.assertEqual(result["user_message_id"], uuid.UUID(int=42))
        self.assertEqual(result["assistant_message_id"], _assistant_row().id)
        self.assertEqual(result["citations"], [{"source_no": 1, "chunk_id": "c1"}])
        self.assertEqual(result["retrieved"], [{"source_no": 1, "chunk_id": "c1"}])
        self.assertFalse(result["replayed"])
        self.assertIsNotNone(result["turn_id"])

        # The orchestrator received one cancellation source, an absolute
        # deadline, and the resolved scope.
        ctx = captured["turn_context"]
        self.assertIsNotNone(ctx.turn_id)
        self.assertIsNotNone(ctx.request_id)
        self.assertIsNotNone(ctx.deadline)
        self.assertIsNotNone(ctx.cancel_event)
        self.assertEqual(ctx.conversation_id, db.conversation.id)
        self.assertEqual(ctx.scope.sharing_class, "user")
        self.assertTrue(ctx.mode)

    def test_scope_revalidation_precedes_replay(self):
        import unittest.mock as mock

        record = ChatTurnRequest(
            conversation_id=uuid.UUID(int=1),
            idempotency_key="req-9",
            user_id=uuid.UUID(int=99),
            turn_id=uuid.UUID(int=7),
            status=TURN_STATUS_COMPLETE,
            user_message_id=uuid.UUID(int=42),
            assistant_message_id=uuid.UUID(int=555),
        )
        db = _ScriptedChatDb(
            _conversation(), records=[record],
            query_row=(uuid.UUID(int=42),),
            retrieval_row=SimpleNamespace(metadata_json={"sources": []}),
        )
        db.assistant_by_id = {str(uuid.UUID(int=555)): _assistant_row()}

        class _ExplodingOrchestrator:
            def __init__(self, *a, **k):
                raise AssertionError("replay must not execute a second turn")

        with mock.patch.object(chat_service_module, "turn_scope_from_conversation",
                               return_value=SimpleNamespace(sharing_class="user")), \
                mock.patch.object(chat_service_module, "RagOrchestrator",
                                  _ExplodingOrchestrator):
            result = chat_service_module.send_message_handler(
                db, db.conversation.id, _user_row(), "What is the notice period?",
                None, idempotency_key="req-9",
            )

        self.assertTrue(result["replayed"])
        self.assertEqual(result["assistant_message_id"], uuid.UUID(int=555))
        self.assertEqual(result["user_message_id"], uuid.UUID(int=42))
        self.assertEqual(result["turn_id"], uuid.UUID(int=7))

        # And a revoked member never reaches the replay at all: scope
        # revalidation raises before the record lookup.
        with mock.patch.object(
            chat_service_module, "turn_scope_from_conversation",
            side_effect=PermissionError("revoked"),
        ):
            with self.assertRaises(PermissionError):
                chat_service_module.send_message_handler(
                    db, db.conversation.id, _user_row(),
                    "What is the notice period?", None,
                    idempotency_key="req-9",
                )

    def test_active_record_fails_fast_with_409(self):
        import unittest.mock as mock

        record = ChatTurnRequest(
            conversation_id=uuid.UUID(int=1),
            idempotency_key="req-8",
            user_id=uuid.UUID(int=99),
            turn_id=uuid.UUID(int=7),
            status=TURN_STATUS_ACTIVE,
        )
        db = _ScriptedChatDb(_conversation(), records=[record])

        with mock.patch.object(chat_service_module, "turn_scope_from_conversation",
                               return_value=SimpleNamespace(sharing_class="user")):
            with self.assertRaises(TurnInProgressError):
                chat_service_module.send_message_handler(
                    db, db.conversation.id, _user_row(),
                    "What is the notice period?", None,
                    idempotency_key="req-8",
                )

    def test_failed_turn_marks_record_failed_and_retries(self):
        import unittest.mock as mock

        db = _ScriptedChatDb(
            _conversation(),
            query_row=(uuid.UUID(int=42),),
            retrieval_row=SimpleNamespace(metadata_json={"sources": []}),
        )

        class _FailingThenWorkingOrchestrator:
            calls = 0

            def __init__(self, config, db_session_factory=None):
                pass

            def answer_query(self, db, **kwargs):
                _FailingThenWorkingOrchestrator.calls += 1
                if _FailingThenWorkingOrchestrator.calls == 1:
                    raise RuntimeError("provider exploded")
                return _assistant_row()

        with mock.patch.object(chat_service_module, "turn_scope_from_conversation",
                               return_value=SimpleNamespace(sharing_class="user")), \
                mock.patch.object(chat_service_module, "RagOrchestrator",
                                  _FailingThenWorkingOrchestrator):
            with self.assertRaises(RuntimeError):
                chat_service_module.send_message_handler(
                    db, db.conversation.id, _user_row(),
                    "What is the notice period?", None,
                    idempotency_key="req-retry",
                )
            # The record exists and is marked failed.
            record = find_turn_request(
                db, uuid.UUID(int=1), "req-retry"
            )
            self.assertEqual(record.status, TURN_STATUS_FAILED)

            # A deliberate retry with the same key executes again.
            result = chat_service_module.send_message_handler(
                db, db.conversation.id, _user_row(),
                "What is the notice period?", None,
                idempotency_key="req-retry",
            )
            self.assertFalse(result["replayed"])
            self.assertEqual(_FailingThenWorkingOrchestrator.calls, 2)
            self.assertEqual(record.status, TURN_STATUS_COMPLETE)


if __name__ == "__main__":
    unittest.main()
