"""AI credits API: org super-admin allocation management + user self-service.

Money crosses the API in US DOLLARS (server stores cents).

- PUT  /organization/{org_id}/ai-credits/{user_id}        set member's monthly budget
- GET  /organization/{org_id}/ai-credits                  org summary + per-user usage
- GET  /organization/{org_id}/ai-credits/timeseries       monthly spend graph data
- GET  /ai-credits/me                                     own balance + call history
- GET  /ai-credits/me/timeseries                          own monthly spend graph data
"""

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from core.auth_dependencies import CurrentUser, require_org_super_admin
from core.exception_handler import NotFoundError
from database.db_engine import get_db
from database.models.ai_credit import current_period
from database.models.user import User
from dto.request.ai_credits import SetAiCreditAllocationRequest
from dto.response.ai_credits import (
    AiCreditAllocationEntry,
    AiCreditAllocationHistoryEntry,
    AiCreditAllocationHistoryResponse,
    AiCreditBalanceResponse,
    AiCreditHistoryEntry,
    AiCreditMeResponse,
    AiCreditOrgSummaryResponse,
    AiCreditUsageEntry,
    MonthlySpendPoint,
    OrgSpendTimeseriesResponse,
    UserSpendTimeseriesResponse,
)
from services.ai.credits import service as credits_service
from services.ai.credits.pricing import cents_to_dollars

logger = logging.getLogger("app.api.ai_credits")

router = APIRouter(tags=["AI Credits"])


@router.put("/organization/{organization_id}/ai-credits/{user_id}")
def set_member_allocation(
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    request: SetAiCreditAllocationRequest,
    admin: Annotated[User, Depends(require_org_super_admin)],
    db: Annotated[Session, Depends(get_db)],
):
    allocation = credits_service.set_allocation(
        db, organization_id=organization_id, user_id=user_id,
        monthly_cents=int(round(request.monthlyDollars * 100)), actor_id=admin.id,
        note=request.note,
    )
    return {
        "userId": str(user_id),
        "monthlyDollars": cents_to_dollars(allocation.monthly_credits),
        "note": allocation.note,
        "message": "AI credit allocation saved",
    }


@router.get("/organization/{organization_id}/ai-credits",
            response_model=AiCreditOrgSummaryResponse)
def org_credit_summary(
    organization_id: uuid.UUID,
    admin: Annotated[User, Depends(require_org_super_admin)],
    db: Annotated[Session, Depends(get_db)],
    period: str | None = Query(None, description="YYYY-MM; default = current month"),
):
    summary = credits_service.monthly_org_summary(
        db, organization_id=organization_id, period=period)
    return AiCreditOrgSummaryResponse(
        period=summary["period"],
        activeUsers=summary["activeUsers"],
        seats=summary["seats"],
        totalCostCents=summary["totalCostCents"],
        totalCostUsd=cents_to_dollars(summary["totalCostCents"]),
        ingestionCostCents=summary["ingestionCostCents"],
        ingestionCostUsd=cents_to_dollars(summary["ingestionCostCents"]),
        responseCostCents=summary["responseCostCents"],
        responseCostUsd=cents_to_dollars(summary["responseCostCents"]),
        allocations=[AiCreditAllocationEntry(**a) for a in summary["allocations"]],
        usage=[AiCreditUsageEntry(**{
            **u,
            "costUsd": cents_to_dollars(u["costCents"]),
            "ingestionUsd": cents_to_dollars(u["ingestionCents"]),
            "responseUsd": cents_to_dollars(u["responseCents"]),
        }) for u in summary["usage"]],
    )


@router.get("/organization/{organization_id}/ai-credits/timeseries",
            response_model=OrgSpendTimeseriesResponse)
def org_spend_timeseries(
    organization_id: uuid.UUID,
    admin: Annotated[User, Depends(require_org_super_admin)],
    db: Annotated[Session, Depends(get_db)],
    months: int = Query(6, ge=1, le=24),
):
    points = credits_service.monthly_spend_timeseries(
        db, organization_id=organization_id, months=months)
    return OrgSpendTimeseriesResponse(
        months=[MonthlySpendPoint(
            period=p["period"],
            totalCostCents=p["totalCents"],
            totalCostUsd=cents_to_dollars(p["totalCents"]),
            ingestionCents=p.get("ingestionCents", 0),
            ingestionUsd=cents_to_dollars(p.get("ingestionCents", 0)),
            responseCents=p.get("responseCents", 0),
            responseUsd=cents_to_dollars(p.get("responseCents", 0)),
            users=p["users"],
        ) for p in points],
    )


@router.get("/ai-credits/me", response_model=AiCreditMeResponse)
def my_ai_credits(
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
    period: str | None = Query(None, description="YYYY-MM; default = current month"),
):
    if user.organizationId is None:
        raise NotFoundError("User has no organization")
    period = period or current_period()
    allocation = credits_service.get_allocation(
        db, organization_id=user.organizationId, user_id=user.id)
    used = credits_service.used_cents(
        db, organization_id=user.organizationId, user_id=user.id, period=period)
    monthly = allocation.monthly_credits if allocation else None
    # remaining may be NEGATIVE when the admin lowered the budget below
    # already-spent usage — the overage stays visible for billing.
    remaining = (monthly - used) if monthly is not None else None
    categories = credits_service.used_cents_by_category(
        db, user_id=user.id, period=period)
    history = credits_service.detailed_history(db, user_id=user.id, period=period)
    return AiCreditMeResponse(
        balance=AiCreditBalanceResponse(
            monthlyCredits=cents_to_dollars(monthly) if monthly is not None else None,
            usedCredits=cents_to_dollars(used),
            remainingCredits=cents_to_dollars(remaining) if remaining is not None else None,
            ingestionUsd=cents_to_dollars(categories["ingestion"]),
            responseUsd=cents_to_dollars(categories["response"]),
            period=period,
        ),
        history=[AiCreditHistoryEntry(**{
            **h,
            "costUsd": cents_to_dollars(h["costCents"]),
            "category": credits_service.category_of(h["task"]),
        }) for h in history],
    )


@router.get("/ai-credits/me/timeseries", response_model=UserSpendTimeseriesResponse)
def my_spend_timeseries(
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
    months: int = Query(6, ge=1, le=24),
):
    points = credits_service.user_spend_timeseries(db, user_id=user.id, months=months)
    return UserSpendTimeseriesResponse(
        months=[{
            **p,
            "totalCostUsd": cents_to_dollars(p["costCents"]),
        } for p in points],
    )


@router.get("/organization/{organization_id}/ai-credits/{user_id}/history",
            response_model=AiCreditAllocationHistoryResponse)
def member_allocation_history(
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    admin: Annotated[User, Depends(require_org_super_admin)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(100, ge=1, le=500),
):
    """Audit trail of this member's budget changes: who changed what, when,
    and what it replaced."""
    entries = credits_service.allocation_history(
        db, organization_id=organization_id, user_id=user_id, limit=limit)
    return AiCreditAllocationHistoryResponse(
        userId=str(user_id),
        entries=[AiCreditAllocationHistoryEntry(**e) for e in entries],
    )
