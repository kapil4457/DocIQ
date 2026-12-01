"""Chat request DTOs."""

import uuid
from pydantic import BaseModel, Field


class CreateConversationRequest(BaseModel):
    workspaceId: uuid.UUID | None = Field(
        None, description="Workspace scope for retrieval; null = organization-global chat"
    )
    title: str = Field("New conversation", max_length=300)


class SendMessageRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="The user's question")
    documentIds: list[uuid.UUID] | None = Field(
        None, description="Optional restriction to specific documents (must be within scope)"
    )
