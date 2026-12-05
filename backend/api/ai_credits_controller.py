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
from services.ai.credits.pricing import micros_to_dollars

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
        "monthlyDollars": round(allocation.monthly_credits / 100.0, 2),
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
        totalCostMicros=summary["totalCostMicros"],
        totalCostUsd=micros_to_dollars(summary["totalCostMicros"]),
        ingestionCostMicros=summary["ingestionCostMicros"],
        ingestionCostUsd=micros_to_dollars(summary["ingestionCostMicros"]),
        responseCostMicros=summary["responseCostMicros"],
        responseCostUsd=micros_to_dollars(summary["responseCostMicros"]),
        allocations=[AiCreditAllocationEntry(**a) for a in summary["allocations"]],
        usage=[AiCreditUsageEntry(**{
            **u,
            "costUsd": micros_to_dollars(u["costMicros"]),
            "ingestionUsd": micros_to_dollars(u["ingestionMicros"]),
            "responseUsd": micros_to_dollars(u["responseMicros"]),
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
            totalCostMicros=p["totalMicros"],
            totalCostUsd=micros_to_dollars(p["totalMicros"]),
            ingestionMicros=p.get("ingestionMicros", 0),
            ingestionUsd=micros_to_dollars(p.get("ingestionMicros", 0)),
            responseMicros=p.get("responseMicros", 0),
            responseUsd=micros_to_dollars(p.get("responseMicros", 0)),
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
    used = credits_service.used_micros(
        db, organization_id=user.organizationId, user_id=user.id, period=period)
    monthly_cents = allocation.monthly_credits if allocation else None
    # Budgets are CENTS, spend is MICROS — convert the budget for comparison.
    monthly_micros = monthly_cents * 10_000 if monthly_cents is not None else None
    # remaining may be NEGATIVE when the admin lowered the budget below
    # already-spent usage — the overage stays visible for billing.
    remaining_micros = (monthly_micros - used) if monthly_micros is not None else None
    categories = credits_service.used_micros_by_category(
        db, user_id=user.id, period=period)
    history = credits_service.detailed_history(db, user_id=user.id, period=period)
    return AiCreditMeResponse(
        balance=AiCreditBalanceResponse(
            monthlyCredits=round(monthly_cents / 100.0, 2) if monthly_cents is not None else None,
            usedCredits=micros_to_dollars(used),
            remainingCredits=micros_to_dollars(remaining_micros) if remaining_micros is not None else None,
            ingestionUsd=micros_to_dollars(categories["ingestion"]),
            responseUsd=micros_to_dollars(categories["response"]),
            period=period,
        ),
        history=[AiCreditHistoryEntry(**{
            **h,
            "costUsd": micros_to_dollars(h["costMicros"]),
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
            "totalCostUsd": micros_to_dollars(p["costMicros"]),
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
