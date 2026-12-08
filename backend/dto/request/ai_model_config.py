"""AI gateway/model config request DTOs (platform super admin only)."""

from pydantic import BaseModel, Field


class CreateGatewayRequest(BaseModel):
    """CREATE-specific contract: a new gateway must be fully identified.

    The shared upsert DTO leaves every field optional, so a create could
    land without a name/display name and surface as a 500. Runtime expects
    exactly one well-formed default gateway; creation is now explicit while
    updates stay partial."""
    name: str = Field(min_length=1, max_length=32, pattern="^[a-zA-Z0-9_-]+$")
    displayName: str = Field(min_length=1, max_length=64)
    baseUrl: str | None = Field(None, max_length=255)
    apiKey: str | None = None     # stored Fernet-encrypted; omit to keep existing
    isDefault: bool = False
    active: bool | None = None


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
