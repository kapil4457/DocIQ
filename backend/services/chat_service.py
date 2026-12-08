"""Chat service handlers — conversation CRUD + RAG turn orchestration.

Authorization model:
- Conversations are per-user: only the owner can read/write their threads.
- Retrieval scope comes from the conversation's organization/workspace, so a
  conversation can never see another tenant's documents.
"""

import logging
import threading
import time
import uuid

from sqlalchemy import func
from sqlalchemy.orm import Session

from database.models.chat import (
    ChatConversation,
    ChatMessage,
    MessageCategory,
    TURN_STATUS_ACTIVE,
    TURN_STATUS_COMPLETE,
    TURN_STATUS_FAILED,
)
from services.ai.config import get_ai_config
from services.ai.rag.orchestrator import RagOrchestrator
from services.conversation_scope import (
    ConversationScope,
    resolve_conversation_scope,
    turn_scope_from_conversation,
)
from services.shared import log_event
from services.turn_context import (
    TurnContext,
    TurnInProgressError,
    conversation_turn_guard,
    find_turn_request,
    finish_turn_request,
    normalize_idempotency_key,
    register_turn_request,
)
from core.exception_handler import NotFoundError, ForbiddenError, BadRequestError

logger = logging.getLogger("app.services.chat")

_config = get_ai_config()


def _validate_scope(
    db: Session,
    *,
    user,
    workspace_id,
    document_ids: list[uuid.UUID] | None = None,
    organization_id=None,
) -> ConversationScope:
    """Resolve and authorize the conversation scope.

    One server-resolved contract for every tenancy decision: organization
    membership, workspace existence/soft-delete, workspace membership
    (creator or explicit member) and document visibility. Raises
    NotFoundError/ForbiddenError on any violation and returns the immutable
    scope the turn runs under."""
    return resolve_conversation_scope(
        db,
        user=user,
        workspace_id=workspace_id,
        document_ids=document_ids,
        organization_id=organization_id,
    )


def create_conversation_handler(db: Session, user, payload) -> ChatConversation:
    _validate_scope(db, user=user, workspace_id=payload.workspaceId)
    conversation = ChatConversation(
        organization_id=user.organizationId,
        workspace_id=payload.workspaceId,
        user_id=user.id,
        title=payload.title or "New conversation",
    )
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def list_conversations_handler(
    db: Session, user, workspace_id: uuid.UUID | None = None
) -> list[ChatConversation]:
    """List the calling user's conversations.

    workspace_id filter: only conversations linked to that workspace.
    Without it: all the user's conversations (global + workspace) — the
    /chat hub view.
    """
    query = db.query(ChatConversation).filter(
        ChatConversation.user_id == user.id,
        ChatConversation.is_archived == False,  # noqa: E712
        ChatConversation.is_deleted == False,  # noqa: E712
    )
    if workspace_id is not None:
        query = query.filter(ChatConversation.workspace_id == workspace_id)
    return query.order_by(ChatConversation.createdAt.desc()).limit(100).all()


def _get_owned_conversation(db: Session, conversation_id: uuid.UUID, user) -> ChatConversation:
    """Owner-checked, soft-delete-aware conversation lookup. Soft-deleted
    conversations 404 exactly like missing ones — no delete leaks anywhere."""
    conversation = db.query(ChatConversation).filter(
        ChatConversation.id == conversation_id,
        ChatConversation.is_deleted == False,  # noqa: E712
    ).first()
    if conversation is None:
        raise NotFoundError("Conversation not found")
    if str(conversation.user_id) != str(user.id):
        raise ForbiddenError("You do not have access to this conversation")
    return conversation


def get_messages_handler(db: Session, conversation_id: uuid.UUID, user) -> list[ChatMessage]:
    conversation = _get_owned_conversation(db, conversation_id, user)
    # Tool interaction rows (TOOL_CALL/TOOL_RESULT) are persisted for support/
    # debugging but are not part of the user-facing transcript.
    return (
        db.query(ChatMessage)
        .filter(
            ChatMessage.conversation_id == conversation.id,
            ChatMessage.category != MessageCategory.TOOL_CALL,
            ChatMessage.category != MessageCategory.TOOL_RESULT,
        )
        .order_by(ChatMessage.createdAt.asc(), ChatMessage.id.asc())
        .limit(200)
        .all()
    )


def send_message_handler(
    db: Session,
    conversation_id: uuid.UUID,
    user,
    query: str,
    document_ids: list[uuid.UUID] | None,
    on_event=None,
    on_token=None,
    cancel_event=None,
    idempotency_key: str | None = None,
) -> dict:
    """One RAG turn. Guardrails: query length, ownership, scope, documents.

    The conversation scope is RE-RESOLVED on every turn: a removed workspace
    member, an org-moved user or a soft-deleted workspace loses access on
    their next message — cached answers cannot restore access because scope
    revalidation precedes every cache probe.

    Turn lifecycle (one identity for the whole turn):
      * a fresh `turn_id` stamps every QUERY/RETRIEVAL/TOOL/ANSWER row;
      * only ONE turn executes per conversation at a time — a concurrent
        duplicate fails fast with 409 instead of interleaving writes
        (independent conversations run in parallel);
      * a request retried with the same `Idempotency-Key` returns the
        ORIGINAL result with no second provider or tool call;
      * one absolute deadline bounds the entire turn;
      * the response carries THIS turn's user/assistant ids and sources —
        resolved directly and by turn identity, never by "latest row"
        queries that a concurrent turn could hijack.

    `on_event(label, detail)` receives realtime agentic-progress events for
    the SSE stream; None = non-streaming (default)."""
    conversation = _get_owned_conversation(db, conversation_id, user)

    query = (query or "").strip()
    if not query:
        raise BadRequestError("Query cannot be empty")
    if len(query) > _config.max_query_chars:
        raise BadRequestError(
            f"Query too long (max {_config.max_query_chars} characters)"
        )

    # Per-turn scope revalidation (organization membership, workspace
    # membership and soft-delete state) + document visibility against the
    # exact same scope. This also precedes idempotent replay: a revoked
    # member must not receive their previously generated answer either.
    turn_scope = turn_scope_from_conversation(
        db, conversation=conversation, user=user, document_ids=document_ids,
    )
    idempotency_key = normalize_idempotency_key(idempotency_key)

    # Idempotent replay: the same (conversation, key) resolves the original
    # result references with NO provider, tool or embedding call.
    if idempotency_key:
        existing = find_turn_request(db, conversation.id, idempotency_key)
        if existing is not None and existing.status == TURN_STATUS_COMPLETE:
            replay = _replay_turn_result(db, conversation, existing)
            if replay is not None:
                log_event(
                    logger, "Chat turn replayed from its original result",
                    conversationId=conversation.id, turnId=str(existing.turn_id),
                )
                return replay
            # Stored references no longer resolve (rows pruned by an
            # operator, etc.): mark the record failed so the turn below
            # re-executes on a clean, honestly-tracked record.
            finish_turn_request(db, existing, status=TURN_STATUS_FAILED)
        # An ACTIVE record means a concurrent execution of this very
        # request is in flight — fail fast (at most one side effect).
        if existing is not None and existing.status == TURN_STATUS_ACTIVE:
            raise TurnInProgressError()

    with conversation_turn_guard(db, conversation.id):
        turn_id = uuid.uuid4()
        request_id = uuid.uuid4()
        # Register the turn request record (unique per conversation+key).
        # A record that completed between the checks above is served as a
        # replay; an active one raises; a failed one is reset for retry.
        request_row = register_turn_request(
            db,
            conversation_id=conversation.id,
            user_id=user.id,
            idempotency_key=idempotency_key,
            turn_id=turn_id,
            user_message_id=None,
            query=query,
        )
        if (
            request_row is not None
            and request_row.status == TURN_STATUS_COMPLETE
        ):
            replay = _replay_turn_result(db, conversation, request_row)
            if replay is not None:
                return replay
            # Broken references won the race: claim the record for THIS
            # execution so a concurrent duplicate cannot also run.
            finish_turn_request(db, request_row, status=TURN_STATUS_ACTIVE)

        # One cancellation event and one absolute deadline for the turn.
        effective_cancel = cancel_event or threading.Event()
        if _config.turn_deadline_seconds > 0:
            deadline = time.monotonic() + _config.turn_deadline_seconds
        else:
            deadline = None
        turn_ctx = TurnContext(
            turn_id=turn_id,
            request_id=request_id,
            conversation_id=conversation.id,
            user_message_id=None,
            idempotency_key=idempotency_key,
            deadline=deadline,
            cancel_event=effective_cancel,
            scope=turn_scope,
            mode=_config.rag_mode,
        )

        orchestrator = RagOrchestrator(_config, db_session_factory=lambda: SessionLocal())
        try:
            assistant = orchestrator.answer_query(
                db,
                conversation=conversation,
                query=query,
                document_ids=document_ids,
                on_event=on_event,
                on_token=on_token,
                cancel_event=effective_cancel,
                turn_context=turn_ctx,
            )
        except BaseException:
            finish_turn_request(db, request_row, status=TURN_STATUS_FAILED)
            raise

        user_message_id = _turn_query_message_id(db, conversation.id, turn_id)
        finish_turn_request(
            db, request_row,
            status=TURN_STATUS_COMPLETE,
            assistant_message_id=assistant.id,
            user_message_id=user_message_id,
        )

        return {
            "conversation_id": conversation.id,
            "turn_id": turn_id,
            "user_message_id": user_message_id,
            "assistant_message_id": assistant.id,
            "assistant": assistant,
            # THIS turn's citations, from the answer row itself.
            "citations": (assistant.citations or {}).get("sources", []),
            # THIS turn's retrieval record, resolved by turn identity —
            # never a "latest row" that a concurrent turn could own.
            "retrieved": _turn_retrieval_sources(db, conversation.id, turn_id),
            "replayed": False,
        }


def _replay_turn_result(db: Session, conversation, record) -> dict | None:
    """Resolve a completed turn request's original result, or None when the
    stored references no longer resolve (the answer is then regenerated as
    a fresh turn after the record is reset)."""
    if record.assistant_message_id is None:
        return None
    try:
        assistant = db.get(ChatMessage, record.assistant_message_id)
    except Exception as exc:  # noqa: BLE001 — broken references regenerate
        logger.warning("Turn replay lookup failed: %s", exc)
        return None
    if assistant is None or str(assistant.conversation_id) != str(conversation.id):
        return None
    return {
        "conversation_id": conversation.id,
        "turn_id": record.turn_id,
        "user_message_id": record.user_message_id,
        "assistant_message_id": assistant.id,
        "assistant": assistant,
        "citations": (assistant.citations or {}).get("sources", []),
        "retrieved": _turn_retrieval_sources(db, conversation.id, record.turn_id),
        "replayed": True,
    }


def _turn_query_message_id(db: Session, conversation_id, turn_id) -> uuid.UUID | None:
    """The turn's own QUERY row id (turn identity, not timestamp ordering)."""
    if turn_id is None:
        return None
    row = (
        db.query(ChatMessage.id)
        .filter(
            ChatMessage.conversation_id == conversation_id,
            ChatMessage.turn_id == turn_id,
            ChatMessage.category == MessageCategory.QUERY,
        )
        .first()
    )
    return row[0] if row else None


def _turn_retrieval_sources(db: Session, conversation_id, turn_id) -> list[dict]:
    """The turn's own retrieval record (sources shown for THIS answer)."""
    if turn_id is None:
        return []
    row = (
        db.query(ChatMessage)
        .filter(
            ChatMessage.conversation_id == conversation_id,
            ChatMessage.turn_id == turn_id,
            ChatMessage.category == MessageCategory.RETRIEVAL,
        )
        .order_by(ChatMessage.createdAt.asc(), ChatMessage.id.asc())
        .first()
    )
    if row is None or not row.metadata_json:
        return []
    sources = row.metadata_json.get("sources")
    return sources if isinstance(sources, list) else []


def delete_conversation_handler(db: Session, conversation_id: uuid.UUID, user) -> dict:
    """SOFT delete: mark the conversation deleted; every message row stays
    as-is (no per-message deletion), so history remains fully auditable.
    Soft-deleted conversations 404 on every fetch path."""
    conversation = _get_owned_conversation(db, conversation_id, user)

    message_count = db.query(func.count(ChatMessage.id)).filter(
        ChatMessage.conversation_id == conversation.id
    ).scalar() or 0

    conversation.is_deleted = True
    conversation.deleted_at = func.now()
    db.commit()
    log_event(
        logger,
        "Conversation soft-deleted",
        conversationId=conversation.id,
        deletedBy=str(user.id),
        messageCount=message_count,
    )
    return {
        "message": f"Conversation deleted ({message_count} message(s))",
        "message_count": message_count,
    }


# Late import to avoid circulars with db_engine in tests
def SessionLocal():
    from database.db_engine import SessionLocal as SL
    return SL()
