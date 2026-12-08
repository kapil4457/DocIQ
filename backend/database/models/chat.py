"""Chat conversation and message models for RAG Q&A.

A conversation is one user's Q&A thread scoped to an organization (and
optionally a workspace). A workspace is a tenancy boundary — a conversation
references it; it is not the same thing (one workspace has many conversations,
each with its own history).

Every message carries a `category` so different request/response types
(user queries, answers, retrieval records, future MCP tool calls/results)
can be stored in one table and rendered/routed appropriately by the UI.
"""

import uuid
from datetime import datetime, timezone
from typing import Optional
from enum import Enum as PyEnum

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint, Enum as SAEnum
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from database.models.base_model import Base


class MessageRole(str, PyEnum):
    USER = "user"
    ASSISTANT = "assistant"


# Turn-request lifecycle states (chat_turn_requests.status).
TURN_STATUS_ACTIVE = "active"
TURN_STATUS_COMPLETE = "complete"
TURN_STATUS_FAILED = "failed"


class MessageCategory(str, PyEnum):
    QUERY = "query"              # user question
    ANSWER = "answer"            # generated answer with citations
    RETRIEVAL = "retrieval"      # retrieval audit record (what was searched / found)
    TOOL_CALL = "tool_call"      # future MCP: outbound tool invocation
    TOOL_RESULT = "tool_result"  # future MCP: tool response
    SYSTEM = "system"


class _ChatAuditMixin:
    """Audit columns for chat tables.

    Deliberately NOT the shared AuditMixin: chat rows are system-generated
    (retrieval/tool records have no human author), so the NOT NULL
    createdBy/modifiedBy contract doesn't apply. camelCase names follow the
    rest of the backend schema.
    """

    createdAt: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    modifiedAt: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class ChatConversation(Base, _ChatAuditMixin):
    """One user's chat thread within an organization / workspace."""

    __tablename__ = "chat_conversations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False
    )
    workspace_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(String(300), nullable=False, default="New conversation")
    # Cached condensed summary of older history (token-budget management):
    # regenerated lazily when history outgrows the verbatim budget.
    history_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    history_summarized_until: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    is_archived: Mapped[bool] = mapped_column(default=False, nullable=False)
    # Soft delete: conversations are never hard-deleted; is_deleted hides
    # them from every fetch path. Messages are kept as-is (no per-message
    # deletion) so history remains auditable.
    is_deleted: Mapped[bool] = mapped_column(default=False, nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_chat_conversations_user", "user_id", "organization_id"),
        Index("ix_chat_conversations_workspace", "workspace_id"),
    )


class ChatTurnRequest(Base, _ChatAuditMixin):
    """One turn request per unique (conversation_id, idempotency_key).

    The record has two jobs:
    1. Idempotent replay — a request retried with the same key returns the
       ORIGINAL result references (user/assistant message ids) instead of
       running another provider/tool turn.
    2. Turn-in-progress detection — an active row means a turn is already
       executing for that key; concurrent duplicates fail fast instead of
       interleaving writes.

    Rows are only written when the client supplies an idempotency key.
    """

    __tablename__ = "chat_turn_requests"
    __table_args__ = (
        UniqueConstraint(
            "conversation_id", "idempotency_key",
            name="uq_chat_turn_requests_conversation_key",
        ),
        Index("ix_chat_turn_requests_conversation", "conversation_id", "createdAt"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chat_conversations.id", ondelete="CASCADE"), nullable=False
    )
    # Client-supplied replay key (header Idempotency-Key), truncated/normalized.
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    # The turn this request executed under (chat_messages.turn_id).
    turn_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)
    # active | complete | failed (constants above).
    status: Mapped[str] = mapped_column(String(32), nullable=False, default=TURN_STATUS_ACTIVE)
    # Result references for replay — resolved directly, never by "latest row"
    # queries that could pick up a concurrent turn's messages.
    user_message_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)
    assistant_message_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)


class ChatMessage(Base, _ChatAuditMixin):
    """One message in a conversation — query, answer, retrieval record, or
    (future) MCP tool interaction. Category drives UI rendering and flow logic."""

    __tablename__ = "chat_messages"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chat_conversations.id", ondelete="CASCADE"), nullable=False
    )
    # Identity of the RAG turn this row belongs to. Every row of one turn —
    # QUERY, RETRIEVAL, TOOL_CALL, TOOL_RESULT, ANSWER — carries the SAME
    # id, so a turn's audit trail can be reassembled exactly even when
    # multiple turns overlap in wall-clock time. NULL on rows written before
    # this column existed.
    turn_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)
    role: Mapped[MessageRole] = mapped_column(
        SAEnum(MessageRole, name="chat_message_role", values_callable=lambda e: [m.value for m in e]),
        nullable=False,
    )
    category: Mapped[MessageCategory] = mapped_column(
        SAEnum(MessageCategory, name="chat_message_category", values_callable=lambda e: [m.value for m in e]),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # Assistant answers: list of citation objects —
    # [{document_id, document_name, version_id, version_created_at, pages, chunk_ids, source_no}]
    citations: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)
    # Retrieval/tool metadata: model, top_k, distance stats, chunk refs,
    # tool request/response payloads (future MCP), etc.
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)
    intent: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    # Token usage for the generation/embedding calls that produced this message
    prompt_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    model: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    provider: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    # complete | failed | degraded (e.g. citations could not be parsed)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="complete")

    __table_args__ = (
        Index("ix_chat_messages_conversation", "conversation_id", "createdAt"),
        # Turn-scoped audit reassembly and turn-direct source lookup.
        Index("ix_chat_messages_turn", "conversation_id", "turn_id"),
    )
