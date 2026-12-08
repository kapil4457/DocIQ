"""Turn lifecycle integration — real-Postgres tests (RUN_DB_TESTS=1).

Pins the concurrency and replay contract against a live database:
  * idempotent replay — the same (conversation, Idempotency-Key) returns the
    ORIGINAL result with no second orchestrator call;
  * one active turn per conversation — a concurrent duplicate fails with
    409 across real connections (in-process registry + advisory lock);
  * independent conversations proceed in PARALLEL;
  * turn identity — every row of one turn (QUERY/RETRIEVAL/ANSWER) carries
    the same turn_id, and the response references are resolved directly;
  * the unique (conversation_id, idempotency_key) constraint backstops a
    lost race at the database level.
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

if os.getenv("RUN_DB_TESTS") != "1":
    raise unittest.SkipTest("RUN_DB_TESTS=1 required (Postgres integration mode)")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("JWT_SECRET_KEY", "integration-test-secret")

from core.exception_handler import AppError  # noqa: E402
from database.db_engine import init_db, SessionLocal  # noqa: E402
from database.models.chat import (  # noqa: E402
    TURN_STATUS_ACTIVE,
    TURN_STATUS_COMPLETE,
    ChatMessage,
    ChatTurnRequest,
    MessageCategory,
)
from database.models.organization import Organization  # noqa: E402
from database.models.user import User  # noqa: E402
from database.models.workspace import Workspace, WorkspaceMember  # noqa: E402
from services.chat_service import (  # noqa: E402
    create_conversation_handler,
    send_message_handler,
)
from services.turn_context import (  # noqa: E402
    TurnInProgressError,
    find_turn_request,
    register_turn_request,
)

init_db()


def _mk_org(db) -> uuid.UUID:
    org_id = uuid.uuid4()
    db.add(Organization(
        id=org_id, name=f"org-{org_id.hex[:6]}",
        supportEmail=f"{org_id.hex[:10]}@test.local",
        createdBy=org_id, modifiedBy=org_id,
    ))
    db.flush()
    return org_id


def _mk_user(db, org_id, name="owner") -> uuid.UUID:
    uid = uuid.uuid4()
    db.add(User(
        id=uid, name=name, email=f"{uid.hex[:10]}@test.local", password="x",
        organizationId=org_id, role="participant",
        createdBy=uid, modifiedBy=uid,
    ))
    db.flush()
    return uid


def _mk_workspace(db, org_id, owner_id) -> uuid.UUID:
    wid = uuid.uuid4()
    db.add(Workspace(id=wid, name=f"ws-{wid.hex[:6]}", organizationId=org_id,
                     userId=owner_id, createdBy=owner_id, modifiedBy=owner_id))
    db.flush()
    db.add(WorkspaceMember(workspaceId=wid, userId=owner_id,
                           createdBy=owner_id, modifiedBy=owner_id))
    db.flush()
    return wid


class _StubOrchestrator:
    """Deterministic turn executor: records invocations and their turn
    contexts, persists a QUERY row + ANSWER row carrying the turn id.

    `gate` is an optional per-test synchronization hook (set BEFORE threads
    start, cleared after they join — never patched, because two threads
    patching the same class attribute concurrently corrupt the restore)."""

    calls: list = []
    lock = threading.Lock()
    gate = None

    def __init__(self, config, db_session_factory=None):
        pass

    def answer_query(self, db, *, conversation, query, document_ids=None,
                     on_event=None, on_token=None, cancel_event=None,
                     turn_context=None):
        with _StubOrchestrator.lock:
            _StubOrchestrator.calls.append({
                "conversation_id": str(conversation.id),
                "query": query,
                "turn_context": turn_context,
            })
        gate = _StubOrchestrator.gate
        if gate is not None:
            gate()
        turn_id = turn_context.turn_id if turn_context is not None else None
        if turn_id is not None:
            db.add(ChatMessage(
                conversation_id=conversation.id,
                turn_id=turn_id,
                role="user",
                category=MessageCategory.QUERY,
                content=query,
                status="complete",
            ))
        answer = ChatMessage(
            conversation_id=conversation.id,
            turn_id=turn_id,
            role="assistant",
            category=MessageCategory.ANSWER,
            content=f"answer to: {query}",
            citations={"sources": []},
            status="complete",
        )
        db.add(answer)
        db.commit()
        return answer


def _reset_stub_calls():
    _StubOrchestrator.calls.clear()
    _StubOrchestrator.gate = None


def _user_row(db, uid):
    user = db.get(User, uid)
    db.refresh(user)
    return user


class TestTurnLifecycleDb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db = SessionLocal()
        try:
            cls.org_id = _mk_org(db)
            cls.owner_id = _mk_user(db, cls.org_id, "turn-owner")
            cls.ws_id = _mk_workspace(db, cls.org_id, cls.owner_id)
            db.commit()
        finally:
            db.close()

    def setUp(self):
        _reset_stub_calls()
        db = SessionLocal()
        try:
            payload = SimpleNamespace(workspaceId=self.ws_id, title="t")
            user = _user_row(db, self.owner_id)
            conversation = create_conversation_handler(db, user, payload)
            db.commit()
            self.conversation_id = conversation.id
        finally:
            db.close()

    def _send(self, query="What is the notice period?", key=None, db=None):
        own_db = db is None
        db = db or SessionLocal()
        try:
            user = _user_row(db, self.owner_id)
            with patch("services.chat_service.RagOrchestrator", _StubOrchestrator):
                return send_message_handler(
                    db, self.conversation_id, user, query, None,
                    idempotency_key=key,
                )
        finally:
            if own_db:
                db.close()

    # -- replay ---------------------------------------------------------------

    def test_replay_returns_the_original_result_without_reexecution(self):
        db = SessionLocal()
        try:
            first = self._send(key="replay-1", db=db)
            self.assertFalse(first["replayed"])
            self.assertEqual(len(_StubOrchestrator.calls), 1)

            second = self._send(
                query="What is the notice period? (retry)", key="replay-1", db=db
            )
            self.assertTrue(second["replayed"])
            # SAME result references, zero orchestrator executions.
            self.assertEqual(
                second["assistant_message_id"], first["assistant_message_id"]
            )
            self.assertEqual(second["user_message_id"], first["user_message_id"])
            self.assertEqual(second["turn_id"], first["turn_id"])
            self.assertEqual(len(_StubOrchestrator.calls), 1)
            # The replayed answer is the original content, not the retry
            # query's.
            self.assertEqual(second["assistant"].content, first["assistant"].content)

            # A DIFFERENT key executes a fresh turn.
            third = self._send(key="replay-2", db=db)
            self.assertFalse(third["replayed"])
            self.assertEqual(len(_StubOrchestrator.calls), 2)
        finally:
            db.close()

    def test_replay_record_holds_direct_result_references(self):
        self._send(key="refs-1")
        db = SessionLocal()
        try:
            record = find_turn_request(db, self.conversation_id, "refs-1")
            self.assertIsNotNone(record)
            self.assertEqual(record.status, TURN_STATUS_COMPLETE)
            self.assertIsNotNone(record.user_message_id)
            self.assertIsNotNone(record.assistant_message_id)
            query_row = db.get(ChatMessage, record.user_message_id)
            answer_row = db.get(ChatMessage, record.assistant_message_id)
            self.assertEqual(query_row.category, MessageCategory.QUERY)
            self.assertEqual(answer_row.category, MessageCategory.ANSWER)
            self.assertEqual(query_row.turn_id, record.turn_id)
            self.assertEqual(answer_row.turn_id, record.turn_id)
        finally:
            db.close()

    # -- serialization ----------------------------------------------------------

    def test_concurrent_same_conversation_turn_conflicts(self):
        started = threading.Event()
        release = threading.Event()
        outcomes: dict[str, list] = {"ok": [], "conflict": []}

        # Block the first turn INSIDE the orchestrator (a class-level gate —
        # NOT a patched method: concurrent patches of the same class
        # attribute from two threads corrupt the restore).
        _StubOrchestrator.gate = lambda: (
            started.set(),
            release.wait(timeout=20),
        )

        def attempt(tag, key):
            db = SessionLocal()
            try:
                user = _user_row(db, self.owner_id)
                with patch("services.chat_service.RagOrchestrator", _StubOrchestrator):
                    try:
                        send_message_handler(
                            db, self.conversation_id, user,
                            f"turn {tag}", None, idempotency_key=key,
                        )
                        outcomes["ok"].append(tag)
                    except TurnInProgressError:
                        outcomes["conflict"].append(tag)
            finally:
                db.close()

        first = threading.Thread(target=attempt, args=("a", "concurrent-a"))
        first.start()
        self.assertTrue(started.wait(timeout=15))
        # A second turn for the SAME conversation while the first executes:
        # it must never interleave — it fails fast with the 409 conflict.
        second = threading.Thread(target=attempt, args=("b", "concurrent-b"))
        second.start()
        second.join(timeout=20)
        release.set()
        first.join(timeout=20)
        _StubOrchestrator.gate = None

        self.assertEqual(outcomes["ok"], ["a"])
        self.assertEqual(outcomes["conflict"], ["b"])

    def test_independent_conversations_run_in_parallel(self):
        # Two conversations, both executing concurrently — per-conversation
        # serialization must not serialize the WORLD.
        db = SessionLocal()
        try:
            other_conversation_id = create_conversation_handler(
                db, _user_row(db, self.owner_id),
                SimpleNamespace(workspaceId=self.ws_id, title="t2"),
            ).id
            db.commit()
        finally:
            db.close()

        both_started = threading.Barrier(2, timeout=20)
        both_inside = threading.Event()
        outcomes: dict[str, list] = {"ok": []}

        # Overlap the two turns INSIDE the orchestrator (class-level gate,
        # set before the threads start — no concurrent patching).
        _StubOrchestrator.gate = lambda: (
            both_started.wait(),
            both_inside.set(),
        )

        def attempt(conversation_id):
            db = SessionLocal()
            try:
                user = _user_row(db, self.owner_id)
                with patch("services.chat_service.RagOrchestrator", _StubOrchestrator):
                    send_message_handler(
                        db, conversation_id, user,
                        "parallel turn", None, idempotency_key=None,
                    )
                    outcomes["ok"].append(str(conversation_id))
            finally:
                db.close()

        threads = [
            threading.Thread(target=attempt, args=(self.conversation_id,)),
            threading.Thread(target=attempt, args=(other_conversation_id,)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        _StubOrchestrator.gate = None
        # Both turns overlapped in execution and completed.
        self.assertTrue(both_inside.is_set())
        self.assertEqual(len(outcomes["ok"]), 2)

    def test_active_record_from_another_process_fails_fast(self):
        # Simulate another instance's in-flight turn: a pre-existing ACTIVE
        # record makes the duplicate request fail before executing.
        db = SessionLocal()
        try:
            register_turn_request(
                db,
                conversation_id=self.conversation_id,
                user_id=self.owner_id,
                idempotency_key="cross-instance",
                turn_id=uuid.uuid4(),
                user_message_id=None,
                query="q",
            )
            db.commit()
        finally:
            db.close()

        with self.assertRaises(TurnInProgressError):
            self._send(key="cross-instance")

    def test_unique_constraint_backstops_a_lost_race(self):
        db = SessionLocal()
        try:
            first = ChatTurnRequest(
                conversation_id=self.conversation_id,
                idempotency_key="unique-race",
                user_id=self.owner_id,
                turn_id=uuid.uuid4(),
                status=TURN_STATUS_ACTIVE,
            )
            db.add(first)
            db.commit()
            second = ChatTurnRequest(
                conversation_id=self.conversation_id,
                idempotency_key="unique-race",
                user_id=self.owner_id,
                turn_id=uuid.uuid4(),
                status=TURN_STATUS_ACTIVE,
            )
            db.add(second)
            with self.assertRaises(Exception) as raised:
                db.commit()
            self.assertIn("unique", str(raised.exception).lower())
            db.rollback()
        finally:
            db.close()

    # -- turn identity -----------------------------------------------------------

    def test_every_row_of_one_turn_carries_the_same_turn_id(self):
        result = self._send(key="identity-1")
        turn_id = result["turn_id"]
        self.assertIsNotNone(turn_id)

        db = SessionLocal()
        try:
            rows = (
                db.query(ChatMessage)
                .filter(
                    ChatMessage.conversation_id == self.conversation_id,
                    ChatMessage.turn_id == turn_id,
                )
                .all()
            )
            categories = {row.category for row in rows}
            self.assertIn(MessageCategory.QUERY, categories)
            self.assertIn(MessageCategory.ANSWER, categories)
            for row in rows:
                self.assertEqual(row.turn_id, turn_id)
        finally:
            db.close()

    def test_turn_context_carries_deadline_scope_and_mode(self):
        self._send(key="ctx-1")
        captured = _StubOrchestrator.calls[-1]
        ctx = captured["turn_context"]
        self.assertIsNotNone(ctx.turn_id)
        self.assertIsNotNone(ctx.request_id)
        self.assertIsNotNone(ctx.deadline)
        self.assertGreater(ctx.deadline, time.monotonic())
        self.assertIsNotNone(ctx.cancel_event)
        self.assertEqual(ctx.conversation_id, self.conversation_id)
        self.assertEqual(ctx.scope.organization_id, self.org_id)
        self.assertEqual(ctx.scope.workspace_id, self.ws_id)
        self.assertTrue(ctx.mode)

    def test_failed_turn_is_marked_and_can_be_retried(self):
        class _ExplodingOrchestrator:
            def __init__(self, config, db_session_factory=None):
                pass

            def answer_query(self, db, **kwargs):
                raise RuntimeError("provider exploded")

        db = SessionLocal()
        try:
            user = _user_row(db, self.owner_id)
            with patch("services.chat_service.RagOrchestrator",
                        _ExplodingOrchestrator):
                with self.assertRaises(RuntimeError):
                    send_message_handler(
                        db, self.conversation_id, user, "q", None,
                        idempotency_key="retry-1",
                    )
            record = find_turn_request(db, self.conversation_id, "retry-1")
            self.assertEqual(record.status, "failed")
        finally:
            db.close()

        # The deliberate retry with the same key executes cleanly.
        result = self._send(key="retry-1")
        self.assertFalse(result["replayed"])
        db = SessionLocal()
        try:
            record = find_turn_request(db, self.conversation_id, "retry-1")
            self.assertEqual(record.status, TURN_STATUS_COMPLETE)
        finally:
            db.close()

    def test_turn_in_progress_is_a_client_conflict_error(self):
        self.assertTrue(issubclass(TurnInProgressError, AppError))
        self.assertEqual(TurnInProgressError("").status_code, 409)


if __name__ == "__main__":
    unittest.main()
