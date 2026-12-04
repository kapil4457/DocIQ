"""DTOs for the document review-actions queue."""

import uuid
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from dto.response.base_response import BaseResponse


class ReviewActionDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: uuid.UUID
    document_id: uuid.UUID
    version_id: uuid.UUID
    action_type: str
    reason: Optional[str] = None
    page_no: Optional[int] = None
    status: str
    details: Optional[dict] = None
    created_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None


class ReviewActionsResponse(BaseResponse):
    actions: list[ReviewActionDTO] = Field(default_factory=list)
    pending_count: int = 0


class ReviewActionUpdateRequest(BaseModel):
    status: str = Field(..., description="'resolved' or 'dismissed'")
