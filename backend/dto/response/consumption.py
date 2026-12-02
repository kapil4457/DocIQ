"""Response DTOs for AI consumption statistics.

One shared shape for both the /me (own stats) and the organization
endpoints; the org response adds the per-workspace and per-user splits.
All values are aggregates over the requested range (default: current
month, UTC).
"""

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ConsumptionTotals(BaseModel):
    conversations: int = Field(0, description="Distinct conversations active in the range")
    queries: int = Field(0, description="User questions sent")
    answers: int = Field(0, description="Assistant answers generated")
    prompt_tokens: int = Field(0, description="Sum of prompt tokens")
    completion_tokens: int = Field(0, description="Sum of completion tokens")
    total_tokens: int = Field(0, description="Prompt + completion tokens")
    avg_latency_ms: Optional[float] = Field(None, description="Mean answer latency in ms")
    failed: int = Field(0, description="Failed answer rows")
    degraded: int = Field(0, description="Degraded answer rows (partial citations)")
    tool_calls: int = Field(0, description="Agentic tool invocations")


class ModelUsage(BaseModel):
    model: str
    provider: Optional[str] = None
    answers: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class IntentUsage(BaseModel):
    intent: str
    answers: int = 0


class DailyUsage(BaseModel):
    day: date
    queries: int = 0
    answers: int = 0
    total_tokens: int = 0


class WorkspaceUsage(BaseModel):
    workspace_id: Optional[str] = Field(None, description="None = org-global (no workspace)")
    workspace_name: Optional[str] = None
    queries: int = 0
    answers: int = 0
    total_tokens: int = 0


class UserUsage(BaseModel):
    user_id: str
    name: str
    email: str
    role: str
    queries: int = 0
    answers: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    conversations: int = 0
    avg_latency_ms: Optional[float] = None


class ConsumptionResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    from_: datetime = Field(..., alias="from", description="Range start (inclusive, UTC)")
    to: datetime = Field(..., description="Range end (exclusive, UTC)")
    totals: ConsumptionTotals = Field(default_factory=ConsumptionTotals)
    models: list[ModelUsage] = Field(default_factory=list)
    intents: list[IntentUsage] = Field(default_factory=list)
    per_day: list[DailyUsage] = Field(default_factory=list)


class OrgConsumptionResponse(ConsumptionResponse):
    per_workspace: list[WorkspaceUsage] = Field(default_factory=list)
    users: list[UserUsage] = Field(default_factory=list)


class ConsumptionWindow(BaseModel):
    """Parsed range window shared by the handlers."""

    from_: datetime = Field(..., alias="from")
    to: datetime
