from pydantic import BaseModel, Field


class ChangePasswordRequest(BaseModel):
    currentPassword: str = Field(..., description="Current (possibly temporary) password", min_length=1)
    newPassword: str = Field(..., description="Replacement password", min_length=8, max_length=256)
