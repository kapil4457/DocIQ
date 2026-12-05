"""One-shot patch: rename cent-grained credits to micro-dollar units."""
import re

# --- service.py ---
p = "services/ai/credits/service.py"
s = open(p, encoding="utf-8").read()
s = s.replace("from services.ai.credits import pricing",
              "from services.ai.credits.pricing import cost_micros, estimate_cost_micros, micros_to_dollars, MICROS_PER_DOLLAR")
s = s.replace('''def used_cents(db: Session, *, organization_id: uuid.UUID, user_id: uuid.UUID,
               period: str | None = None) -> int:
    """Sum of cost_cents this user consumed in the period (default: current
    month). Legacy rows (pre cost_cents) fall back to token-based pricing."""''',
'''def used_micros(db: Session, *, organization_id: uuid.UUID, user_id: uuid.UUID,
                period: str | None = None) -> int:
    """Sum of cost_micros this user consumed in the period (default: current
    month). Legacy rows (pre cost_micros) fall back to token-based pricing."""''')
s = s.replace('''            AiCreditUsage.cost_cents,
            AiCreditUsage.prompt_tokens,
            AiCreditUsage.completion_tokens,
            AiCreditUsage.model,
            AiCreditUsage.provider,''',
'''            AiCreditUsage.cost_micros,
            AiCreditUsage.prompt_tokens,
            AiCreditUsage.completion_tokens,
            AiCreditUsage.model,
            AiCreditUsage.provider,''')
s = s.replace('''        total += int(r[0] or 0) or pricing.cost_cents(
            r[4], r[3], int(r[1] or 0), int(r[2] or 0))''',
'''        total += int(r[0] or 0) or cost_micros(
            r[4], r[3], int(r[1] or 0), int(r[2] or 0))''')
s = s.replace('''def remaining_cents(db: Session, *, organization_id: uuid.UUID,
                    user_id: uuid.UUID) -> int | None:
    """Credits left this month in cents; None = unlimited (no allocation).
    Can be NEGATIVE: the admin lowered the budget below already-spent usage —
    enforcement clamps to 0 but the overage stays visible for billing."""
    allocation = get_allocation(db, organization_id=organization_id, user_id=user_id)
    if allocation is None:
        return None
    return allocation.monthly_credits - used_cents(
        db, organization_id=organization_id, user_id=user_id)''',
'''# Budgets are stored in cents; spend is micro-dollars — compare in micros.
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
    return allocation.monthly_credits * CENTS_TO_MICROS - used_micros(
        db, organization_id=organization_id, user_id=user_id)''')
s = s.replace('''def assert_can_consume(db: Session, *, organization_id: uuid.UUID,
                       user_id: uuid.UUID) -> None:
    """Pre-call enforcement: raise AiCreditsExhaustedError when the user has
    an allocation and no remaining budget (over-budget = blocked)."""
    remaining = remaining_cents(db, organization_id=organization_id, user_id=user_id)
    if remaining is not None and remaining <= 0:
        raise AiCreditsExhaustedError()


def assert_can_afford(db: Session, *, organization_id: uuid.UUID, user_id: uuid.UUID,
                      estimated_cents: int) -> None:
    """Estimate-based enforcement (bounds overshoot to one call's estimate):
    the estimated cost of THIS call must fit what remains. Unlimited users
    pass; exhausted users refuse with the same error as assert_can_consume."""
    remaining = remaining_cents(db, organization_id=organization_id, user_id=user_id)
    if remaining is None:
        return
    if remaining <= 0 or estimated_cents > remaining:
        raise AiCreditsExhaustedError(
            f"Monthly AI budget remaining: ${remaining / 100:.2f}. This request "
            f"needs about ${estimated_cents / 100:.2f}. Ask your admin for more.")''',
'''def assert_can_consume(db: Session, *, organization_id: uuid.UUID,
                       user_id: uuid.UUID) -> None:
    """Pre-call enforcement: raise AiCreditsExhaustedError when the user has
    an allocation and no remaining budget (over-budget = blocked)."""
    remaining = remaining_micros(db, organization_id=organization_id, user_id=user_id)
    if remaining is not None and remaining <= 0:
        raise AiCreditsExhaustedError()


def assert_can_afford(db: Session, *, organization_id: uuid.UUID, user_id: uuid.UUID,
                      estimated_micros: int) -> None:
    """Estimate-based enforcement (bounds overshoot to one call's estimate):
    the estimated cost of THIS call must fit what remains. Unlimited users
    pass; exhausted users refuse with the same error as assert_can_consume."""
    remaining = remaining_micros(db, organization_id=organization_id, user_id=user_id)
    if remaining is None:
        return
    if remaining <= 0 or estimated_micros > remaining:
        raise AiCreditsExhaustedError(
            f"Monthly AI budget remaining: ${remaining / MICROS_PER_DOLLAR:.2f}. This request "
            f"needs about ${estimated_micros / MICROS_PER_DOLLAR:.2f}. Ask your admin for more.")''')
s = s.replace('''            cost_cents=pricing.cost_cents(provider, model, int(prompt_tokens or 0),
                                          int(completion_tokens or 0)),''',
'''            cost_micros=cost_micros(provider, model, int(prompt_tokens or 0),
                                    int(completion_tokens or 0)),''')
# usage_history / summary / timeseries: cents → micros
s = s.replace('''            func.sum(AiCreditUsage.cost_cents).label("cost_cents"),
            func.sum(case((AiCreditUsage.task == INGESTION_TASK, AiCreditUsage.cost_cents), else_=0)).label("ingestion_cents"),
            func.count(AiCreditUsage.id).label("calls"),''',
'''            func.sum(AiCreditUsage.cost_micros).label("cost_micros"),
            func.sum(case((AiCreditUsage.task == INGESTION_TASK, AiCreditUsage.cost_micros), else_=0)).label("ingestion_micros"),
            func.count(AiCreditUsage.id).label("calls"),''')
s = s.replace('''            "costCents": int(r.cost_cents or 0),
            "ingestionCents": int(r.ingestion_cents or 0),
            "responseCents": int(r.cost_cents or 0) - int(r.ingestion_cents or 0),''',
'''            "costMicros": int(r.cost_micros or 0),
            "ingestionMicros": int(r.ingestion_micros or 0),
            "responseMicros": int(r.cost_micros or 0) - int(r.ingestion_micros or 0),''')
s = s.replace('''        "totalCostCents": sum(u["costCents"] for u in usage),
        "ingestionCostCents": sum(u["ingestionCents"] for u in usage),
        "responseCostCents": sum(u["responseCents"] for u in usage),''',
'''        "totalCostMicros": sum(u["costMicros"] for u in usage),
        "ingestionCostMicros": sum(u["ingestionMicros"] for u in usage),
        "responseCostMicros": sum(u["responseMicros"] for u in usage),''')
s = s.replace('''            func.sum(AiCreditUsage.cost_cents).label("cost_cents"),
            func.sum(case((AiCreditUsage.task == INGESTION_TASK, AiCreditUsage.cost_cents), else_=0)).label("ingestion_cents"),
        )
        .join(User, User.id == AiCreditUsage.user_id)
        .where(AiCreditUsage.organization_id == organization_id,
               AiCreditUsage.period >= cutoff)''',
'''            func.sum(AiCreditUsage.cost_micros).label("cost_micros"),
            func.sum(case((AiCreditUsage.task == INGESTION_TASK, AiCreditUsage.cost_micros), else_=0)).label("ingestion_micros"),
        )
        .join(User, User.id == AiCreditUsage.user_id)
        .where(AiCreditUsage.organization_id == organization_id,
               AiCreditUsage.period >= cutoff)''')
s = s.replace('''        bucket = by_period.setdefault(r.period, {"period": r.period, "totalCents": 0,
                                                 "ingestionCents": 0, "users": []})
        cents = int(r.cost_cents or 0)
        ing = int(r.ingestion_cents or 0)
        bucket["totalCents"] += cents
        bucket["ingestionCents"] += ing
        bucket["users"].append({"userId": str(r.user_id), "userName": r.user_name,
                                "costCents": cents})''',
'''        bucket = by_period.setdefault(r.period, {"period": r.period, "totalMicros": 0,
                                                 "ingestionMicros": 0, "users": []})
        micros = int(r.cost_micros or 0)
        ing = int(r.ingestion_micros or 0)
        bucket["totalMicros"] += micros
        bucket["ingestionMicros"] += ing
        bucket["users"].append({"userId": str(r.user_id), "userName": r.user_name,
                                "costMicros": micros})''')
s = s.replace('''    return [
        {**by_period.get(p, {"period": p, "totalCents": 0, "ingestionCents": 0, "users": []}),
         "responseCents": by_period[p]["totalCents"] - by_period[p]["ingestionCents"] if p in by_period else 0}
        for p in periods
    ]''',
'''    return [
        {**by_period.get(p, {"period": p, "totalMicros": 0, "ingestionMicros": 0, "users": []}),
         "responseMicros": by_period[p]["totalMicros"] - by_period[p]["ingestionMicros"] if p in by_period else 0}
        for p in periods
    ]''')
s = s.replace('''        select(AiCreditUsage.period,
               func.sum(AiCreditUsage.cost_cents).label("cost_cents"),
               func.sum(case((AiCreditUsage.task == INGESTION_TASK, AiCreditUsage.cost_cents), else_=0)).label("ingestion_cents"),
               func.count(AiCreditUsage.id).label("calls"))''',
'''        select(AiCreditUsage.period,
               func.sum(AiCreditUsage.cost_micros).label("cost_micros"),
               func.sum(case((AiCreditUsage.task == INGESTION_TASK, AiCreditUsage.cost_micros), else_=0)).label("ingestion_micros"),
               func.count(AiCreditUsage.id).label("calls"))''')
s = s.replace('''    by_period = {r.period: (int(r.cost_cents or 0), int(r.ingestion_cents or 0), int(r.calls or 0))
                 for r in rows}
    points = []
    for i in range(months):
        period = _shift_period(cutoff, i)
        total, ing, calls = by_period.get(period, (0, 0, 0))
        points.append({"period": period, "costCents": total,
                       "ingestionCents": ing, "responseCents": total - ing,
                       "calls": calls})
    return points''',
'''    by_period = {r.period: (int(r.cost_micros or 0), int(r.ingestion_micros or 0), int(r.calls or 0))
                 for r in rows}
    points = []
    for i in range(months):
        period = _shift_period(cutoff, i)
        total, ing, calls = by_period.get(period, (0, 0, 0))
        points.append({"period": period, "costMicros": total,
                       "ingestionMicros": ing, "responseMicros": total - ing,
                       "calls": calls})
    return points''')
s = s.replace('''def used_cents_by_category(db: Session, *, user_id: uuid.UUID,
                           period: str | None = None) -> dict[str, int]:
    """{ingestion: cents, response: cents} for one member's period."""
    period = period or current_period()
    rows = db.execute(
        select(AiCreditUsage.task,
               func.sum(AiCreditUsage.cost_cents).label("cost_cents"))
        .where(AiCreditUsage.user_id == user_id, AiCreditUsage.period == period)
        .group_by(AiCreditUsage.task)
    ).all()
    by_task = {r[0]: int(r[1] or 0) for r in rows}
    ingestion = sum(v for t, v in by_task.items() if t == INGESTION_TASK)
    return {"ingestion": ingestion, "response": sum(by_task.values()) - ingestion}''',
'''def used_micros_by_category(db: Session, *, user_id: uuid.UUID,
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
    return {"ingestion": ingestion, "response": sum(by_task.values()) - ingestion}''')
s = s.replace('''            "costCents": int(r.cost_cents or 0),
            "failed": bool(r.failed),''',
'''            "costMicros": int(r.cost_micros or 0),
            "failed": bool(r.failed),''')
open(p, "w", encoding="utf-8").write(s)

# --- policy.py ---
p = "services/ai/gateway/policy.py"
s = open(p, encoding="utf-8").read()
s = s.replace("estimated = pricing.estimate_cost_cents(",
              "estimated = pricing.estimate_cost_micros(")
s = s.replace('''                estimated_micros=estimated)''', '''                estimated_micros=estimated)''')
s = s.replace('''            credits.assert_can_afford(
                db, organization_id=ctx.organization_id, user_id=ctx.user_id,
                estimated_cents=estimated)''',
'''            credits.assert_can_afford(
                db, organization_id=ctx.organization_id, user_id=ctx.user_id,
                estimated_micros=estimated)''')
open(p, "w", encoding="utf-8").write(s)

# --- worker credits.py ---
p = "../../document_service/credits.py"
s = open(p, encoding="utf-8").read()
s = s.replace('''def cost_cents(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> int:
    """Same integer math as the backend's pricing module (kept in sync)."""
    table = {**_DEFAULT_PRICES, **_prices()}
    entry = table.get(f"{provider}:{model}") or table.get(model) or {}
    in_per_tok = float(entry.get("input", _FALLBACK_INPUT_PER_M)) / 1_000_000
    out_per_tok = float(entry.get("output", _FALLBACK_OUTPUT_PER_M)) / 1_000_000
    micro_usd = prompt_tokens * in_per_tok * 1_000_000 + completion_tokens * out_per_tok * 1_000_000
    return int(micro_usd // 10_000) + (1 if micro_usd % 10_000 else 0)''',
'''def cost_micros(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> int:
    """Same exact integer math as the backend's pricing module (kept in sync):
    cost in micro-dollars = price_per_1M × tokens directly, no rounding."""
    table = {**_DEFAULT_PRICES, **_prices()}
    entry = table.get(f"{provider}:{model}") or table.get(model) or {}
    return int(round(float(entry.get("input", _FALLBACK_INPUT_PER_M)) * (prompt_tokens or 0)
                     + float(entry.get("output", _FALLBACK_OUTPUT_PER_M)) * (completion_tokens or 0)))''')
s = s.replace(":cost_cents, FALSE,", ":cost_micros, FALSE,")
s = s.replace('"cost_cents": cost_cents(provider, model, int(prompt_tokens), 0),',
              '"cost_micros": cost_micros(provider, model, int(prompt_tokens), 0),')
s = s.replace('''                 prompt_tokens, completion_tokens, cost_cents, failed,''',
'''                 prompt_tokens, completion_tokens, cost_micros, failed,''')
open(p, "w", encoding="utf-8").write(s)

# --- controller + DTOs ---
p = "api/ai_credits_controller.py"
s = open(p, encoding="utf-8").read()
s = s.replace("from services.ai.credits.pricing import cents_to_dollars",
              "from services.ai.credits.pricing import micros_to_dollars")
s = s.replace("cents_to_dollars(", "micros_to_dollars(")
s = s.replace("used_cents(", "used_micros(")
s = s.replace("used_cents_by_category(", "used_micros_by_category(")
# budget allocations stay in cents: allocation.monthly_credits
s = s.replace('''    allocation = credits_service.set_allocation(
        db, organization_id=organization_id, user_id=user_id,
        monthly_cents=int(round(request.monthlyDollars * 100)), actor_id=admin.id,
        note=request.note,
    )''', '''    allocation = credits_service.set_allocation(
        db, organization_id=organization_id, user_id=user_id,
        monthly_cents=int(round(request.monthlyDollars * 100)), actor_id=admin.id,
        note=request.note,
    )''')
s = s.replace('micros_to_dollars(summary["ingestionCostCents"])', 'micros_to_dollars(summary["ingestionCostMicros"])')
s = s.replace('micros_to_dollars(summary["responseCostCents"])', 'micros_to_dollars(summary["responseCostMicros"])')
s = s.replace('totalCostCents=summary["totalCostCents"],', 'totalCostMicros=summary["totalCostMicros"],')
s = s.replace('micros_to_dollars(summary["totalCostCents"])', 'micros_to_dollars(summary["totalCostMicros"])')
s = s.replace('"ingestionUsd": micros_to_dollars(u["ingestionCents"]),', '"ingestionUsd": micros_to_dollars(u["ingestionMicros"]),')
s = s.replace('"responseUsd": micros_to_dollars(u["responseCents"]),', '"responseUsd": micros_to_dollars(u["responseMicros"]),')
s = s.replace('ingestionCents=p.get("ingestionCents", 0),', 'ingestionMicros=p.get("ingestionMicros", 0),')
s = s.replace('ingestionUsd=micros_to_dollars(p.get("ingestionCents", 0)),', 'ingestionUsd=micros_to_dollars(p.get("ingestionMicros", 0)),')
s = s.replace('responseCents=p.get("responseCents", 0),', 'responseMicros=p.get("responseMicros", 0),')
s = s.replace('responseUsd=micros_to_dollars(p.get("responseCents", 0)),', 'responseUsd=micros_to_dollars(p.get("responseMicros", 0)),')
s = s.replace('totalCostCents=p["totalCents"],', 'totalCostMicros=p["totalMicros"],')
s = s.replace('totalCostUsd=micros_to_dollars(p["totalCents"]),', 'totalCostUsd=micros_to_dollars(p["totalMicros"]),')
s = s.replace('"costUsd": micros_to_dollars(h["costCents"]),', '"costUsd": micros_to_dollars(h["costMicros"]),')
open(p, "w", encoding="utf-8").write(s)

p = "dto/response/ai_credits.py"
s = open(p, encoding="utf-8").read()
s = s.replace("costCents: int = 0", "costMicros: int = 0")
s = s.replace("ingestionCents: int = 0", "ingestionMicros: int = 0")
s = s.replace("responseCents: int = 0", "responseMicros: int = 0")
s = s.replace("totalCostCents: int = 0", "totalCostMicros: int = 0")
s = s.replace("ingestionCostCents: int = 0", "ingestionCostMicros: int = 0")
s = s.replace("responseCostCents: int = 0", "responseCostMicros: int = 0")
open(p, "w", encoding="utf-8").write(s)

print("patched")
