"""AI credits response DTOs."""

from pydantic import BaseModel


class AiCreditBalanceResponse(BaseModel):
    # All money fields are US DOLLARS (server stores cents; API exposes
    # dollars with 2-decimal precision).
    monthlyCredits: float | None = None  # None = unlimited (no allocation)
    usedCredits: float = 0.0
    remainingCredits: float | None = None  # may be negative = over budget
    ingestionUsd: float = 0.0
    responseUsd: float = 0.0
    period: str


class AiCreditUsageEntry(BaseModel):
    userId: str
    userName: str
    userEmail: str
    promptTokens: int = 0
    completionTokens: int = 0
    totalTokens: int = 0
    costCents: int = 0
    costUsd: float = 0.0
    ingestionCents: int = 0
    responseCents: int = 0
    ingestionUsd: float = 0.0
    responseUsd: float = 0.0
    calls: int = 0


class AiCreditAllocationEntry(BaseModel):
    userId: str
    monthlyCents: int


class AiCreditOrgSummaryResponse(BaseModel):
    period: str
    activeUsers: int = 0
    seats: int = 0
    totalCostCents: int = 0
    totalCostUsd: float = 0.0
    ingestionCostCents: int = 0
    ingestionCostUsd: float = 0.0
    responseCostCents: int = 0
    responseCostUsd: float = 0.0
    allocations: list[AiCreditAllocationEntry] = []
    usage: list[AiCreditUsageEntry] = []


class MonthlySpendPoint(BaseModel):
    period: str
    totalCostCents: int = 0
    totalCostUsd: float = 0.0
    ingestionCents: int = 0
    ingestionUsd: float = 0.0
    responseCents: int = 0
    responseUsd: float = 0.0
    users: list[dict] = []


class OrgSpendTimeseriesResponse(BaseModel):
    months: list[MonthlySpendPoint] = []


class UserSpendTimeseriesResponse(BaseModel):
    months: list[dict] = []


class AiCreditHistoryEntry(BaseModel):
    task: str
    provider: str
    model: str
    promptTokens: int
    completionTokens: int
    costCents: int = 0
    costUsd: float = 0.0
    category: str = "response"
    failed: bool
    at: str


class AiCreditMeResponse(BaseModel):
    balance: AiCreditBalanceResponse
    history: list[AiCreditHistoryEntry] = []


class AiCreditAllocationHistoryEntry(BaseModel):
    monthlyCents: int
    previousCents: int | None = None
    note: str | None = None
    at: str
    changedByName: str


class AiCreditAllocationHistoryResponse(BaseModel):
    userId: str
    entries: list[AiCreditAllocationHistoryEntry] = []
