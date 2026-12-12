"""AI credits: allocation, balance, enforcement, ledger, org rollups.

Policy:
- 1 credit = 1 US CENT; cost is computed per call from the model price table
  (pricing.py) and locked into the ledger (cost_micros) — token counts stay
  on every row for auditability.
- An org super admin grants each member a monthly budget in DOLLARS
  (stored as integer cents). Balance resets on the 1st of the month
  automatically: the balance is computed from the current UTC period, so no
  cron is needed and past months remain intact in the ledger.
- No allocation row = unlimited (the default until an admin configures a
  member) — existing deployments keep working.
- Enforcement reserves an estimate before each provider call. The allocation
  row lock serializes concurrent reservations AND settlements; successful
  ledger writes replace the reservation with actual usage in the same
  transaction.
- Lowering an allocation below already-spent usage clamps remaining to 0
  (new spend refused) while the ledger preserves the overage for billing —
  the summary reports overage explicitly (used - budget < 0 displayed).

DEFINED POLICY — provider responses that omit usage (implementation belongs
to the gateway resilience work in services/ai/gateway/*):
  A successful provider response with NO usage payload must NEVER settle as
  zero tokens (today policy.py does, giving limited-budget users free
  calls). The defined behavior: (a) the ledger row keeps the SELECTED
  catalog model identity for pricing — never the string 'unknown', which
  silently re-prices at fallback rates; and (b) when usage is missing, the
  row is settled from a clearly-marked estimated-usage policy (estimate from
  request/response sizes) with metadata {usage_estimated: true}, or — when
  no estimate basis exists — the attempt is failed-closed for accounting
  (ledger row written, answer still delivered, discrepancy flagged for
  reconciliation). Zero-token settlement is prohibited in every branch.

Billing model for orgs: at month end, an org is charged by
(number of allocated/active members) × (their usage). The ledger supports
both shapes: group by user for per-member usage, count allocations for
seat costs. See monthly_org_summary(). Aggregates read the LEDGER with
outer joins + identity snapshots so hard-deleted members never disappear
from historical totals.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import case, delete, func, select
from sqlalchemy.orm import aliased
from sqlalchemy.orm import Session

from core.exception_handler import AppError
from database.models.ai_credit import (
    AiCreditAllocation, AiCreditAllocationHistory, AiCreditReservation, AiCreditUsage,
    current_period,
)
from database.models.user import User, UserRole
from services.ai.credits.pricing import cost_micros, estimate_cost_micros, micros_to_dollars, MICROS_PER_DOLLAR

logger = logging.getLogger("app.ai.credits")


class AiCreditsExhaustedError(AppError):
    status_code = 402  # Payment Required
    default_detail = "Your monthly AI budget is exhausted. Ask your organization admin for more."


class NotAnOrgMemberError(AppError):
    status_code = 400
    default_detail = "User is not a member of this organization"


def used_micros(db: Session, *, organization_id: uuid.UUID, user_id: uuid.UUID,
                period: str | None = None) -> int:
    """Sum of cost_micros this user consumed in the period (default: current
    month). Aggregated IN SQL; only legacy rows (pre cost_micros) are loaded
    and repriced from their token counts — never all usage rows."""
    period = period or current_period()
    total = db.execute(
        select(func.coalesce(func.sum(AiCreditUsage.cost_micros), 0)).where(
            AiCreditUsage.organization_id == organization_id,
            AiCreditUsage.user_id == user_id,
            AiCreditUsage.period == period,
            AiCreditUsage.cost_micros.is_not(None),
        )
    ).scalar_one()
    result = int(total or 0)
    legacy = db.execute(
        select(
            AiCreditUsage.prompt_tokens,
            AiCreditUsage.completion_tokens,
            AiCreditUsage.model,
            AiCreditUsage.provider,
        ).where(
            AiCreditUsage.organization_id == organization_id,
            AiCreditUsage.user_id == user_id,
            AiCreditUsage.period == period,
            AiCreditUsage.cost_micros.is_(None),
        )
    ).all()
    for row in legacy:
        result += cost_micros(
            row[3], row[2], int(row[0] or 0), int(row[1] or 0))
    return result


def get_allocation(db: Session, *, organization_id: uuid.UUID,
                   user_id: uuid.UUID) -> AiCreditAllocation | None:
    return db.execute(
        select(AiCreditAllocation).where(
            AiCreditAllocation.organization_id == organization_id,
            AiCreditAllocation.user_id == user_id,
        )
    ).scalar_one_or_none()


def used_micros_by_category(db: Session, *, user_id: uuid.UUID,
                            period: str | None = None) -> dict[str, int]:
    """{ingestion: micros, response: micros} for one member's period."""
    period = period or current_period()
    rows = db.execute(
        select(AiCreditUsage.task,
               func.sum(AiCreditUsage.cost_micros).label("cost_micros"))
        .where(AiCreditUsage.user_id == user_id, AiCreditUsage.period == period)
        .group_by(AiCreditUsage.task)
    ).all()
    by_task = {r[0]: int(r[1] or 0) for r in rows}
    ingestion = sum(v for t, v in by_task.items() if t == INGESTION_TASK)
    return {"ingestion": ingestion, "response": sum(by_task.values()) - ingestion}


# Budgets are stored in cents; spend is micro-dollars — compare in micros.
CENTS_TO_MICROS = MICROS_PER_DOLLAR // 100


def remaining_micros(db: Session, *, organization_id: uuid.UUID,
                     user_id: uuid.UUID) -> int | None:
    """Budget left this month in MICRO-DOLLARS; None = unlimited (no
    allocation). Can be NEGATIVE: the admin lowered the budget below
    already-spent usage — enforcement clamps to 0 but the overage stays
    visible for billing."""
    allocation = get_allocation(db, organization_id=organization_id, user_id=user_id)
    if allocation is None:
        return None
    period = current_period()
    reserved = db.execute(
        select(func.coalesce(func.sum(AiCreditReservation.reserved_micros), 0)).where(
            AiCreditReservation.organization_id == organization_id,
            AiCreditReservation.user_id == user_id,
            AiCreditReservation.period == period,
            AiCreditReservation.expires_at > datetime.now(timezone.utc),
        )
    ).scalar_one()
    return (allocation.monthly_credits * CENTS_TO_MICROS
            - used_micros(db, organization_id=organization_id, user_id=user_id, period=period)
            - int(reserved or 0))


def assert_can_consume(db: Session, *, organization_id: uuid.UUID,
                       user_id: uuid.UUID) -> None:
    """Pre-call enforcement: raise AiCreditsExhaustedError when the user has
    an allocation and no remaining budget (over-budget = blocked)."""
    remaining = remaining_micros(db, organization_id=organization_id, user_id=user_id)
    if remaining is not None and remaining <= 0:
        raise AiCreditsExhaustedError()


def assert_can_afford(db: Session, *, organization_id: uuid.UUID, user_id: uuid.UUID,
                      estimated_micros: int) -> None:
    """Non-reserving affordability check for callers that only need a preview.

    Provider calls must use reserve_budget() so concurrent requests cannot
    all pass against the same balance.
    """
    remaining = remaining_micros(db, organization_id=organization_id, user_id=user_id)
    if remaining is None:
        return
    if remaining <= 0 or estimated_micros > remaining:
        raise AiCreditsExhaustedError(
            f"Monthly AI budget remaining: ${remaining / MICROS_PER_DOLLAR:.2f}. This request "
            f"needs about ${estimated_micros / MICROS_PER_DOLLAR:.2f}. Ask your admin for more.")


def reserve_budget(db: Session, *, organization_id: uuid.UUID, user_id: uuid.UUID,
                   estimated_micros: int, ttl_seconds: int = 600) -> uuid.UUID | None:
    """Atomically hold estimated spend for an in-flight call.

    Locking the allocation serializes reservations for a member. No allocation
    means unlimited usage and therefore no reservation is needed.
    """
    period = current_period()
    allocation = db.execute(
        select(AiCreditAllocation).where(
            AiCreditAllocation.organization_id == organization_id,
            AiCreditAllocation.user_id == user_id,
        ).with_for_update()
    ).scalar_one_or_none()
    if allocation is None:
        return None

    now = datetime.now(timezone.utc)
    db.execute(delete(AiCreditReservation).where(
        AiCreditReservation.organization_id == organization_id,
        AiCreditReservation.user_id == user_id,
        AiCreditReservation.expires_at <= now,
    ))
    remaining = remaining_micros(db, organization_id=organization_id, user_id=user_id)
    if remaining is None or remaining <= 0 or estimated_micros > remaining:
        db.rollback()
        raise AiCreditsExhaustedError(
            f"Monthly AI budget remaining: ${max(remaining or 0, 0) / MICROS_PER_DOLLAR:.2f}. "
            f"This request needs about ${estimated_micros / MICROS_PER_DOLLAR:.2f}. "
            "Ask your admin for more.")

    reservation = AiCreditReservation(
        organization_id=organization_id,
        user_id=user_id,
        period=period,
        reserved_micros=max(0, int(estimated_micros)),
        expires_at=now + timedelta(seconds=max(1, ttl_seconds)),
    )
    db.add(reservation)
    db.commit()
    return reservation.id


def release_reservation(db: Session, reservation_id: uuid.UUID | None) -> None:
    """Release a hold when a provider call fails before usage is recorded."""
    if reservation_id is None:
        return
    try:
        db.execute(delete(AiCreditReservation).where(AiCreditReservation.id == reservation_id))
        db.commit()
    except Exception as exc:  # noqa: BLE001
        logger.error("AI credit reservation release FAILED: %s", exc)
        db.rollback()


def record_usage(db: Session, *, organization_id: uuid.UUID, user_id: uuid.UUID,
                 task: str, provider: str, model: str,
                 prompt_tokens: int, completion_tokens: int,
                 failed: bool = False,
                 reservation_id: uuid.UUID | None = None,
                 usage_id: uuid.UUID | None = None,
                 metadata_json: dict | None = None) -> bool:
    """Write one idempotent provider-attempt ledger event.

    The caller retries failed writes with the same usage_id. Re-query after a
    commit error to handle an ambiguous connection failure without double
    billing.

    Settlement integrity: the allocation row is locked FOR UPDATE for the
    whole settlement, so a concurrent reserve_budget() — which holds the
    same lock while it reads the reserved/used split — can no longer
    observe a settled reservation twice (once as a hold, once as usage) and
    double-subtract from the budget.

    Identity snapshots (user_name/user_email) are captured at call time:
    users are hard-deleted, and the ledger is the billing history.
    """
    try:
        # Serialize settlement against reservations (same lock, same row).
        # No allocation row = unlimited usage = nothing to serialize.
        db.execute(
            select(AiCreditAllocation).where(
                AiCreditAllocation.organization_id == organization_id,
                AiCreditAllocation.user_id == user_id,
            ).with_for_update()
        )
        owner = db.get(User, user_id)
        db.add(AiCreditUsage(
            id=usage_id or uuid.uuid4(),
            organization_id=organization_id,
            user_id=user_id,
            user_name=(owner.name if owner is not None else None),
            user_email=(owner.email if owner is not None else None),
            period=current_period(),
            task=task,
            provider=provider,
            model=model,
            prompt_tokens=int(prompt_tokens or 0),
            completion_tokens=int(completion_tokens or 0),
            cost_micros=cost_micros(provider, model, int(prompt_tokens or 0),
                                    int(completion_tokens or 0)),
            failed=failed,
            metadata_json=metadata_json,
            # AuditMixin NOT NULL columns: the user attributes their own usage.
            createdBy=user_id,
            modifiedBy=user_id,
        ))
        if reservation_id is not None:
            db.execute(delete(AiCreditReservation).where(
                AiCreditReservation.id == reservation_id,
            ))
        db.commit()
        return True
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        if usage_id is not None:
            try:
                if db.get(AiCreditUsage, usage_id) is not None:
                    return True
            except Exception:
                db.rollback()
        logger.error("AI credit ledger write FAILED (usage not recorded!): %s", exc)
        return False


def set_allocation(db: Session, *, organization_id: uuid.UUID, user_id: uuid.UUID,
                   monthly_cents: int, actor_id: uuid.UUID,
                   note: str | None = None) -> AiCreditAllocation:
    """Upsert a member's monthly budget in US CENTS (org super admin only —
    enforced by the API layer's role dependency; the API accepts dollars)."""
    if monthly_cents < 0:
        raise ValueError("monthly_cents must be >= 0")
    # The target must be a member of THIS organization.
    target = db.get(User, user_id)
    if target is None or target.organizationId != organization_id:
        raise NotAnOrgMemberError()
    allocation = get_allocation(db, organization_id=organization_id, user_id=user_id)
    previous = allocation.monthly_credits if allocation else None
    if allocation is None:
        allocation = AiCreditAllocation(
            organization_id=organization_id, user_id=user_id,
            monthly_credits=monthly_cents, note=note,
            createdBy=actor_id, modifiedBy=actor_id,
        )
        db.add(allocation)
    else:
        allocation.monthly_credits = monthly_cents
        allocation.note = note
        allocation.modifiedBy = actor_id
    # Audit trail: every change recorded with who/when/what. Same transaction
    # as the allocation write — an allocation change without its history row
    # is a bug, not a best-effort side effect.
    db.add(AiCreditAllocationHistory(
        organization_id=organization_id,
        user_id=user_id,
        monthly_cents=monthly_cents,
        previous_cents=previous,
        changed_by=actor_id,
        note=note,
    ))
    db.commit()
    return allocation


def allocation_history(db: Session, *, organization_id: uuid.UUID, user_id: uuid.UUID,
                       limit: int = 100) -> list[dict]:
    """The audit trail for one member's allocation changes, newest first.

    The actor is outer-joined: a deleted admin's changes stay visible
    (displayed as 'deleted admin') — the trail is append-only history."""
    actor = aliased(User)
    rows = db.execute(
        select(
            AiCreditAllocationHistory.monthly_cents,
            AiCreditAllocationHistory.previous_cents,
            AiCreditAllocationHistory.note,
            AiCreditAllocationHistory.created_at,
            func.coalesce(actor.name, "deleted admin").label("actor_name"),
        )
        .outerjoin(actor, actor.id == AiCreditAllocationHistory.changed_by)
        .where(AiCreditAllocationHistory.organization_id == organization_id,
               AiCreditAllocationHistory.user_id == user_id)
        .order_by(AiCreditAllocationHistory.created_at.desc())
        .limit(limit)
    ).all()
    return [
        {
            "monthlyCents": int(r.monthly_cents),
            "previousCents": int(r.previous_cents) if r.previous_cents is not None else None,
            "note": r.note,
            "at": (r.created_at or datetime.now(timezone.utc)).isoformat(),
            "changedByName": r.actor_name,
        }
        for r in rows
    ]


INGESTION_TASK = "ingestion"


def category_of(task: str) -> str:
    """Two spend categories everywhere in the product: what ingestion cost
    (embedding documents) and what response generation cost (chat turns)."""
    return "ingestion" if task == INGESTION_TASK else "response"


def usage_history(db: Session, *, organization_id: uuid.UUID, period: str | None = None,
                  limit: int = 500) -> list[dict]:
    """Per-user usage breakdown for the org's billing period (costs in cents,
    split into the two spend categories).

    Aggregates from the LEDGER with outer joins + identity snapshots — a
    hard-deleted member's historical spend stays in the org's totals
    (inner-joining live user rows made it vanish)."""
    period = period or current_period()
    name_expr = func.coalesce(User.name, AiCreditUsage.user_name, "deleted user")
    email_expr = func.coalesce(User.email, AiCreditUsage.user_email, "(deleted)")
    rows = db.execute(
        select(
            AiCreditUsage.user_id,
            name_expr.label("user_name"),
            email_expr.label("user_email"),
            func.sum(AiCreditUsage.prompt_tokens).label("prompt_tokens"),
            func.sum(AiCreditUsage.completion_tokens).label("completion_tokens"),
            func.sum(AiCreditUsage.cost_micros).label("cost_micros"),
            func.sum(case((AiCreditUsage.task == INGESTION_TASK, AiCreditUsage.cost_micros), else_=0)).label("ingestion_micros"),
            func.count(AiCreditUsage.id).label("calls"),
        )
        .outerjoin(User, User.id == AiCreditUsage.user_id)
        .where(AiCreditUsage.organization_id == organization_id,
               AiCreditUsage.period == period)
        # Group by the underlying columns (not the coalesce): every column the
        # select-list coalesce references is grouped, which Postgres accepts
        # regardless of bind-parameter rendering.
        .group_by(AiCreditUsage.user_id, User.name, User.email,
                  AiCreditUsage.user_name, AiCreditUsage.user_email)
        .order_by(func.sum(AiCreditUsage.cost_micros).desc())
        .limit(limit)
    ).all()
    return [
        {
            "userId": str(r.user_id),
            "userName": r.user_name,
            "userEmail": r.user_email,
            "promptTokens": int(r.prompt_tokens or 0),
            "completionTokens": int(r.completion_tokens or 0),
            "totalTokens": int((r.prompt_tokens or 0) + (r.completion_tokens or 0)),
            "costMicros": int(r.cost_micros or 0),
            "ingestionMicros": int(r.ingestion_micros or 0),
            "responseMicros": int(r.cost_micros or 0) - int(r.ingestion_micros or 0),
            "calls": int(r.calls or 0),
        }
        for r in rows
    ]


def list_allocations(db: Session, *, organization_id: uuid.UUID) -> list[dict]:
    """Every member's current monthly budget (cents) for the org — the source
    of truth the admin UI renders from (not session-local state)."""
    rows = db.execute(
        select(AiCreditAllocation)
        .where(AiCreditAllocation.organization_id == organization_id)
    ).scalars().all()
    return [
        {"userId": str(a.user_id), "monthlyCents": a.monthly_credits}
        for a in rows
    ]


def monthly_org_summary(db: Session, *, organization_id: uuid.UUID,
                        period: str | None = None) -> dict:
    """The charging basis: per-user usage for the period + seat count + total
    spend (cents)."""
    usage = usage_history(db, organization_id=organization_id, period=period)
    seats = db.execute(
        select(func.count(User.id)).where(User.organizationId == organization_id)
    ).scalar() or 0
    return {
        "period": period or current_period(),
        "activeUsers": len(usage),
        "seats": int(seats),
        "totalCostMicros": sum(u["costMicros"] for u in usage),
        "ingestionCostMicros": sum(u["ingestionMicros"] for u in usage),
        "responseCostMicros": sum(u["responseMicros"] for u in usage),
        "allocations": list_allocations(db, organization_id=organization_id),
        "usage": usage,
    }


def monthly_spend_timeseries(db: Session, *, organization_id: uuid.UUID,
                             months: int = 6) -> list[dict]:
    """Org-level monthly spend over the last N months, with a per-user breakdown
    per month — the data behind the org spend chart (stacked by member) and the
    per-user trend lines."""
    cutoff = _period_months_ago(months)
    name_expr = func.coalesce(User.name, AiCreditUsage.user_name, "deleted user")
    rows = db.execute(
        select(
            AiCreditUsage.period,
            AiCreditUsage.user_id,
            name_expr.label("user_name"),
            func.sum(AiCreditUsage.cost_micros).label("cost_micros"),
            func.sum(case((AiCreditUsage.task == INGESTION_TASK, AiCreditUsage.cost_micros), else_=0)).label("ingestion_micros"),
        )
        .outerjoin(User, User.id == AiCreditUsage.user_id)
        .where(AiCreditUsage.organization_id == organization_id,
               AiCreditUsage.period >= cutoff)
        .group_by(AiCreditUsage.period, AiCreditUsage.user_id,
                  User.name, AiCreditUsage.user_name)
        .order_by(AiCreditUsage.period.asc())
    ).all()
    by_period: dict[str, dict] = {}
    for r in rows:
        bucket = by_period.setdefault(r.period, {"period": r.period, "totalMicros": 0,
                                                 "ingestionMicros": 0, "users": []})
        micros = int(r.cost_micros or 0)
        ing = int(r.ingestion_micros or 0)
        bucket["totalMicros"] += micros
        bucket["ingestionMicros"] += ing
        bucket["users"].append({"userId": str(r.user_id), "userName": r.user_name,
                                "costMicros": micros})
    # zero-fill missing months so charts don't gap
    periods = [_shift_period(cutoff, i) for i in range(months)]
    return [
        {**by_period.get(p, {"period": p, "totalMicros": 0, "ingestionMicros": 0, "users": []}),
         "responseMicros": by_period[p]["totalMicros"] - by_period[p]["ingestionMicros"] if p in by_period else 0}
        for p in periods
    ]


def user_spend_timeseries(db: Session, *, user_id: uuid.UUID,
                          months: int = 6) -> list[dict]:
    """One member's monthly spend over the last N months (cents per period)."""
    cutoff = _period_months_ago(months)
    rows = db.execute(
        select(AiCreditUsage.period,
               func.sum(AiCreditUsage.cost_micros).label("cost_micros"),
               func.sum(case((AiCreditUsage.task == INGESTION_TASK, AiCreditUsage.cost_micros), else_=0)).label("ingestion_micros"),
               func.count(AiCreditUsage.id).label("calls"))
        .where(AiCreditUsage.user_id == user_id, AiCreditUsage.period >= cutoff)
        .group_by(AiCreditUsage.period)
        .order_by(AiCreditUsage.period.asc())
    ).all()
    by_period = {r.period: (int(r.cost_micros or 0), int(r.ingestion_micros or 0), int(r.calls or 0))
                 for r in rows}
    points = []
    for i in range(months):
        period = _shift_period(cutoff, i)
        total, ing, calls = by_period.get(period, (0, 0, 0))
        points.append({"period": period, "costMicros": total,
                       "ingestionMicros": ing, "responseMicros": total - ing,
                       "calls": calls})
    return points


def _period_months_ago(count: int) -> str:
    now = datetime.now(timezone.utc)
    month_index = now.year * 12 + (now.month - 1) - max(0, int(count) - 1)
    return f"{month_index // 12:04d}-{month_index % 12 + 1:02d}"


def _shift_period(start_period: str, offset: int) -> str:
    year, month = int(start_period[:4]), int(start_period[5:7])
    month_index = year * 12 + (month - 1) + offset
    return f"{month_index // 12:04d}-{month_index % 12 + 1:02d}"


def detailed_history(db: Session, *, user_id: uuid.UUID, period: str | None = None,
                     limit: int = 200) -> list[dict]:
    """Per-call history for one user (their own usage timeline, costs in cents)."""
    period = period or current_period()
    rows = db.execute(
        select(AiCreditUsage)
        .where(AiCreditUsage.user_id == user_id, AiCreditUsage.period == period)
        .order_by(AiCreditUsage.createdAt.desc())
        .limit(limit)
    ).scalars().all()
    return [
        {
            "task": r.task,
            "provider": r.provider,
            "model": r.model,
            "promptTokens": r.prompt_tokens,
            "completionTokens": r.completion_tokens,
            "costMicros": int(r.cost_micros or 0),
            "failed": bool(r.failed),
            "at": (r.createdAt or datetime.now(timezone.utc)).isoformat(),
        }
        for r in rows
    ]
