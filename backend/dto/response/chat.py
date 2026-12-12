"""Chat response DTOs."""

import uuid
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

from dto.response.base_response import BaseResponse


class CitationDTO(BaseModel):
    source_no: int
    document_id: str
    document_name: str
    version_id: str
    pages: list[int] = []
    chunk_ids: list[str] = []
    source_engine: Optional[str] = None


class RetrievedSourceDTO(BaseModel):
    source_no: int
    chunk_id: str
    document_id: str
    version_id: str
    # Real vector distance when the source was surfaced by vector ranking;
    # None for keyword-only (lexical) hits — never a fabricated value.
    distance: Optional[float] = None
    text_score: Optional[float] = None
    rrf_score: Optional[float] = None
    pages: list[int] = []


class ConversationDTO(BaseModel):
    id: uuid.UUID
    organization_id: uuid.UUID
    workspace_id: Optional[uuid.UUID] = None
    user_id: uuid.UUID
    title: str
    created_at: datetime
    message_count: int = 0


class CreateConversationResponse(BaseResponse):
    conversation: ConversationDTO


class ListConversationsResponse(BaseResponse):
    conversations: list[ConversationDTO]


class MessageDTO(BaseModel):
    id: uuid.UUID
    role: str
    category: str
    content: str
    citations: Optional[dict] = None
    metadata: Optional[dict] = None
    intent: Optional[str] = None
    needs_info: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    latency_ms: Optional[int] = None
    model: Optional[str] = None
    provider: Optional[str] = None
    status: str
    created_at: datetime


class SendMessageResponse(BaseResponse):
    conversation_id: uuid.UUID
    # Identity of the turn that produced this answer — every audit row of
    # the turn (query, retrieval, tool calls, answer) carries it.
    turn_id: Optional[uuid.UUID] = None
    # True when the response is a replay of a completed turn's original
    # result (same Idempotency-Key) rather than a fresh execution.
    replayed: bool = False
    user_message_id: Optional[uuid.UUID] = None
    answer: MessageDTO
    citations: list[CitationDTO] = []
    retrieved: list[RetrievedSourceDTO] = []


class ListMessagesResponse(BaseResponse):
    conversation_id: uuid.UUID
    messages: list[MessageDTO]


class DeleteConversationResponse(BaseResponse):
    conversation_id: uuid.UUID
    deleted_messages: int
