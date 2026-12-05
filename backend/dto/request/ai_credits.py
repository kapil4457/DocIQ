"""AI credits request DTOs."""

from pydantic import BaseModel, Field


class SetAiCreditAllocationRequest(BaseModel):
    monthlyDollars: float = Field(ge=0, description="Monthly AI budget in US dollars")
    note: str | None = None
