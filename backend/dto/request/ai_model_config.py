"""AI gateway/model config request DTOs (platform super admin only)."""

from pydantic import BaseModel, Field


class UpsertGatewayRequest(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=32, pattern="^[a-zA-Z0-9_-]+$")
    displayName: str | None = Field(None, min_length=1, max_length=64)
    baseUrl: str | None = Field(None, max_length=255)
    apiKey: str | None = None     # stored Fernet-encrypted; omit to keep existing
    isDefault: bool | None = False
    active: bool | None = None


class UpsertModelRequest(BaseModel):
    model: str = Field(min_length=1, max_length=128)
    displayName: str = Field(min_length=1, max_length=128)
    modality: str = Field(pattern="^(chat|embedding)$")
    inputPerM: float = Field(ge=0)
    outputPerM: float = Field(ge=0)
    allowed: bool = True


class UpdateModelRequest(UpsertModelRequest):
    active: bool = True


class SetModelAllowedRequest(BaseModel):
    allowed: bool


class SetOrgTaskConfigRequest(BaseModel):
    task: str = Field(pattern="^(generation|routing|light)$")
    primaryModelId: str
    fallback1ModelId: str | None = None
    fallback2ModelId: str | None = None
