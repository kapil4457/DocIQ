"""Turn identity and lifecycle contract for chat/RAG turns.

TurnContext is the immutable execution context of ONE turn: who asked
(turn_id / user_message_id), under which tenancy (the resolved
ConversationScope), how long the turn may run (absolute deadline), how it is
cancelled (cancel_event) and how a retried request maps back to its original
result (idempotency_key). It is resolved by SERVER code before any provider
work starts and propagated to everything the turn touches — persistence, the
policy gateway, embeddings, MCP discovery and tool calls.

Turn serialization: only ONE turn may execute per conversation at a time.
Within one process (the documented single-process deployment), an
in-process registry provides the full-turn mutual exclusion — independent
conversations always proceed in parallel. Across instances, the turn
request record is the serialization boundary: registrations take a
TRANSACTION-scoped advisory lock (auto-released at commit — safe under
connection pooling, unlike session-level locks whose unlock can land on a
different pooled connection than their acquire), and the unique
(conversation_id, idempotency_key) constraint backstops lost races.

Idempotent replay: a request registered with a client idempotency key writes
a unique (conversation_id, idempotency_key) request record holding the turn's
result references. A replay of a COMPLETE record resolves the original user
and assistant messages directly — no second provider or tool call, no
"latest row" guessing. A replay of an ACTIVE record fails fast (409): two
executions of the same logical request must never interleave writes.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.exception_handler import ConflictError
from database.models.chat import (
    TURN_STATUS_ACTIVE,
    TURN_STATUS_COMPLETE,
    ChatTurnRequest,
)
logger = logging.getLogger("app.services.turn_context")

# Advisory-lock namespace: keeps chat turn locks disjoint from any other
# pg advisory use in this database.
_ADVISORY_NAMESPACE = 0x63686174  # "chat"


class TurnInProgressError(ConflictError):
    """Another turn is currently executing for this conversation."""

    default_detail = (
        "A message is already being answered in this conversation; "
        "wait for it to finish and try again."
    )


@dataclass(frozen=True)
class TurnContext:
    """Immutable execution context for one RAG turn.

    `deadline` is an ABSOLUTE time.monotonic() instant propagated to every
    blocking operation of the turn (model calls, embeddings, MCP discovery,
    tool calls). `remaining_seconds()`/`bounded_timeout()` convert it to
    per-operation budgets; None deadline = no turn-level bound (caller
    supplied no deadline — unit harnesses).
    """

    turn_id: uuid.UUID
    request_id: uuid.UUID
    conversation_id: uuid.UUID
    user_message_id: uuid.UUID | None = None
    idempotency_key: str | None = None
    deadline: float | None = None
    cancel_event: threading.Event | None = None
    # Server-resolved tenancy contract (services/conversation_scope.py).
    scope: object | None = None
    # "agentic" | "pipeline" | "" (unknown yet at creation time).
    mode: str = ""

    def remaining_seconds(self) -> float | None:
        if self.deadline is None:
            return None
        return self.deadline - time.monotonic()

    def expired(self) -> bool:
        remaining = self.remaining_seconds()
        return remaining is not None and remaining <= 0

    def bounded_timeout(self, timeout: float) -> float:
        """Clamp a per-operation timeout to the turn deadline (>= 0)."""
        remaining = self.remaining_seconds()
        if remaining is None:
            return max(0.0, float(timeout))
        return max(0.0, min(float(timeout), remaining))


def new_cancel_event() -> threading.Event:
    return threading.Event()


# ---------------------------------------------------------------------------
# Per-conversation turn serialization
# ---------------------------------------------------------------------------

_conversation_locks: dict[str, threading.Lock] = {}
_lock_registry_guard = threading.Lock()
_MAX_TRACKED_LOCKS = 2048


def _conversation_lock(conversation_id) -> threading.Lock:
    key = str(conversation_id)
    with _lock_registry_guard:
        lock = _conversation_locks.get(key)
        if lock is None:
            if len(_conversation_locks) >= _MAX_TRACKED_LOCKS:
                for stale_key in [
                    stale_key
                    for stale_key, stale in _conversation_locks.items()
                    if not stale.locked()
                ]:
                    _conversation_locks.pop(stale_key, None)
            lock = threading.Lock()
            _conversation_locks[key] = lock
        return lock


def _advisory_lock_key(conversation_id) -> tuple[int, int]:
    digest = hashlib.sha256(str(conversation_id).encode("utf-8")).digest()
    first = int.from_bytes(digest[:4], "big", signed=True)
    second = int.from_bytes(digest[4:8], "big", signed=True)
    return _ADVISORY_NAMESPACE & first, second


def _is_postgres(db) -> bool:
    try:
        return db.get_bind().dialect.name == "postgresql"
    except Exception:  # noqa: BLE001 — stub sessions in tests have no bind
        return False


def _try_advisory_xact_lock(db, conversation_id) -> bool | None:
    """Cross-instance registration guard, TRANSACTION-scoped.

    Returns True when this transaction now holds the conversation's
    registration lock (released automatically at commit/rollback — the
    pooling-safe form: the lock can never outlive the transaction that
    acquired it, so an unlock can never land on the wrong connection),
    False when another instance holds it, and None when the database is
    not Postgres or the attempt failed (never an exception) — the
    in-process registry plus the unique constraint remain the primary
    guards and a failing best-effort attempt must not break the turn.
    """
    if not _is_postgres(db):
        return None
    from sqlalchemy import text

    key1, key2 = _advisory_lock_key(conversation_id)
    try:
        return bool(db.execute(
            text("SELECT pg_try_advisory_xact_lock(:k1, :k2)"),
            {"k1": key1, "k2": key2},
        ).scalar())
    except Exception as exc:  # noqa: BLE001 — best-effort cross-instance guard
        logger.debug("Advisory registration lock unavailable: %s", exc)
        return None


@contextmanager
def conversation_turn_guard(db: Session, conversation_id) -> Iterator[None]:
    """Execute exactly one turn per conversation.

    Raises TurnInProgressError when another turn is already running for the
    same conversation. Independent conversations are unaffected — their
    guards use separate keys and proceed in parallel.

    The in-process registry is the full-turn serializer (the documented
    deployment runs one process). Cross-instance duplicate protection rides
    on the turn request record: `register_turn_request` takes a
    transaction-scoped advisory lock and the unique
    (conversation_id, idempotency_key) constraint backstops lost races.
    """
    lock = _conversation_lock(conversation_id)
    if not lock.acquire(blocking=False):
        raise TurnInProgressError()
    try:
        yield
    finally:
        lock.release()
        with _lock_registry_guard:
            if not lock.locked() and _conversation_locks.get(str(conversation_id)) is lock:
                _conversation_locks.pop(str(conversation_id), None)


def in_flight_turns() -> int:
    """Diagnostic: conversations currently holding a turn lock in-process."""
    with _lock_registry_guard:
        return sum(1 for lock in _conversation_locks.values() if lock.locked())


# ---------------------------------------------------------------------------
# Idempotent turn request records
# ---------------------------------------------------------------------------

MAX_IDEMPOTENCY_KEY_CHARS = 128


def normalize_idempotency_key(raw: str | None) -> str | None:
    """Accept a client Idempotency-Key header or None. Blank/oversized keys
    are treated as absent — an unbounded free-text header must never reach
    the unique index."""
    if raw is None:
        return None
    value = raw.strip()
    if not value:
        return None
    return value[:MAX_IDEMPOTENCY_KEY_CHARS]


def find_turn_request(
    db: Session, conversation_id, idempotency_key: str | None
) -> ChatTurnRequest | None:
    if not idempotency_key:
        return None
    return (
        db.query(ChatTurnRequest)
        .filter(
            ChatTurnRequest.conversation_id == conversation_id,
            ChatTurnRequest.idempotency_key == idempotency_key,
        )
        .first()
    )


def register_turn_request(
    db: Session,
    *,
    conversation_id,
    user_id,
    idempotency_key: str | None,
    turn_id: uuid.UUID,
    user_message_id: uuid.UUID,
    query: str,
) -> ChatTurnRequest | None:
    """Insert (or reset) the turn request record for one idempotency key.

    Returns the active record, or None when no key was supplied (no replay
    protection requested — every request is a fresh turn).

    Semantics for an EXISTING record:
      * complete → returned as-is; the caller serves the replay from its
        result references without executing anything.
      * active   → TurnInProgressError (a concurrent duplicate never runs).
      * failed   → reset to active for a deliberate retry of a turn that
        produced no answer.

    Cross-instance races are serialized by a TRANSACTION-scoped advisory
    lock over the conversation (auto-released at the commit/rollback below
    — it cannot outlive this registration). A concurrent insert that still
    wins surfaces as IntegrityError on the unique (conversation_id,
    idempotency_key) constraint; the winner's record is then re-read and
    the same rules apply.
    """
    if not idempotency_key:
        return None
    registered = _try_advisory_xact_lock(db, conversation_id)
    if registered is False:
        # Another instance is registering a turn for this conversation.
        raise TurnInProgressError()
    existing = find_turn_request(db, conversation_id, idempotency_key)
    if existing is not None:
        if existing.status == TURN_STATUS_COMPLETE:
            return existing
        if existing.status == TURN_STATUS_ACTIVE:
            raise TurnInProgressError()
        return _reset_failed_request(db, existing, turn_id=turn_id,
                                      user_message_id=user_message_id)

    record = ChatTurnRequest(
        conversation_id=conversation_id,
        idempotency_key=idempotency_key,
        user_id=user_id,
        turn_id=turn_id,
        status=TURN_STATUS_ACTIVE,
        user_message_id=user_message_id,
        assistant_message_id=None,
    )
    db.add(record)
    try:
        db.commit()
    except IntegrityError:
        # A concurrent request with the same key inserted first.
        db.rollback()
        existing = find_turn_request(db, conversation_id, idempotency_key)
        if existing is None:
            raise TurnInProgressError()
        if existing.status == TURN_STATUS_COMPLETE:
            return existing
        if existing.status == TURN_STATUS_ACTIVE:
            raise TurnInProgressError()
        return _reset_failed_request(db, existing, turn_id=turn_id,
                                      user_message_id=user_message_id)
    return record


def _reset_failed_request(
    db: Session, record: ChatTurnRequest, *, turn_id: uuid.UUID,
    user_message_id: uuid.UUID,
) -> ChatTurnRequest:
    record.status = TURN_STATUS_ACTIVE
    record.turn_id = turn_id
    record.user_message_id = user_message_id
    record.assistant_message_id = None
    db.commit()
    return record


def finish_turn_request(
    db: Session,
    record: ChatTurnRequest | None,
    *,
    status: str,
    assistant_message_id: uuid.UUID | None = None,
    user_message_id: uuid.UUID | None = None,
) -> None:
    """Mark a registered turn request complete/failed with its result
    references. Best-effort with explicit rollback: a failure here never
    changes the answer already persisted for the user."""
    if record is None:
        return
    try:
        record.status = status
        if assistant_message_id is not None:
            record.assistant_message_id = assistant_message_id
        if user_message_id is not None:
            record.user_message_id = user_message_id
        db.commit()
    except Exception as exc:  # noqa: BLE001 — result reference is best-effort
        logger.warning("Turn request record update failed: %s", exc)
        try:
            db.rollback()
        except Exception:  # noqa: BLE001 — rollback must never raise out
            logger.warning("Turn request record rollback failed", exc_info=True)
