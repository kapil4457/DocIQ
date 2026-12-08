"""Chat service handlers — conversation CRUD + RAG turn orchestration.

Authorization model:
- Conversations are per-user: only the owner can read/write their threads.
- Retrieval scope comes from the conversation's organization/workspace, so a
  conversation can never see another tenant's documents.
"""

import logging
import uuid

from sqlalchemy import func
from sqlalchemy.orm import Session

from database.models.chat import ChatConversation, ChatMessage, MessageCategory, MessageRole
from services.ai.config import get_ai_config
from services.ai.rag.orchestrator import RagOrchestrator
from services.conversation_scope import (
    ConversationScope,
    resolve_conversation_scope,
    turn_scope_from_conversation,
)
from services.shared import log_event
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
) -> dict:
    """One RAG turn. Guardrails: query length, ownership, scope, documents.

    The conversation scope is RE-RESOLVED on every turn: a removed workspace
    member, an org-moved user or a soft-deleted workspace loses access on
    their next message — cached answers cannot restore access because scope
    revalidation precedes every cache probe.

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
    # exact same scope — the OLD check validated organization only and let a
    # workspace conversation target any org document.
    turn_scope_from_conversation(
        db, conversation=conversation, user=user, document_ids=document_ids,
    )

    orchestrator = RagOrchestrator(_config, db_session_factory=lambda: SessionLocal())
    assistant = orchestrator.answer_query(
        db,
        conversation=conversation,
        query=query,
        document_ids=document_ids,
        on_event=on_event,
        on_token=on_token,
        cancel_event=cancel_event,
    )

    citations = (assistant.citations or {}).get("sources", [])
    retrieved = []
    # Only THIS turn's retrieval record counts. The user message is the first
    # row persisted in a turn, so a retrieval row from an earlier turn is
    # always older than it — e.g. after a chit-chat turn (which writes no
    # retrieval row), the previous QA turn's sources must not resurface.
    last_user = (
        db.query(ChatMessage)
        .filter(
            ChatMessage.conversation_id == conversation.id,
            ChatMessage.role == MessageRole.USER,
        )
        .order_by(ChatMessage.createdAt.desc(), ChatMessage.id.desc())
        .first()
    )
    retrieval_row = (
        db.query(ChatMessage)
        .filter(
            ChatMessage.conversation_id == conversation.id,
            ChatMessage.category == MessageCategory.RETRIEVAL,
        )
        .order_by(ChatMessage.createdAt.desc())
        .first()
    )
    if (
        retrieval_row
        and retrieval_row.metadata_json
        and last_user is not None
        and retrieval_row.createdAt >= last_user.createdAt
    ):
        retrieved = retrieval_row.metadata_json.get("sources", [])

    return {
        "conversation_id": conversation.id,
        "user_message_id": _last_user_message_id(db, conversation.id),
        "assistant": assistant,
        "citations": citations,
        "retrieved": retrieved,
    }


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


def _last_user_message_id(db: Session, conversation_id: uuid.UUID) -> uuid.UUID:
    row = (
        db.query(ChatMessage.id)
        .filter(
            ChatMessage.conversation_id == conversation_id,
            ChatMessage.role == MessageRole.USER,
        )
        .order_by(ChatMessage.createdAt.desc())
        .first()
    )
    return row[0] if row else None


# Late import to avoid circulars with db_engine in tests
def SessionLocal():
    from database.db_engine import SessionLocal as SL
    return SL()
