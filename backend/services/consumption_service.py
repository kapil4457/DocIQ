"""AI consumption statistics.

Aggregates ChatMessage rows (joined to ChatConversation for tenancy/ownership)
over a time window for two audiences:

- a single user ("what did I consume") — /consumption/me
- an organization super admin ("what did the org consume, per user /
  workspace") — /consumption/organization/{id}

Counts live on category rows: QUERY = requests, ANSWER = generations
(tokens and latency are only recorded on answers), TOOL_CALL = agentic
tool invocations, RETRIEVAL = search executions. Deleted conversations
are included: their tokens were consumed regardless of later deletion.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from database.models.chat import ChatConversation, ChatMessage, MessageCategory
from database.models.user import User, UserRole
from database.models.workspace import Workspace
from dto.response.consumption import (
    ConsumptionResponse,
    ConsumptionTotals,
    DailyUsage,
    IntentUsage,
    ModelUsage,
    OrgConsumptionResponse,
    UserUsage,
    WorkspaceUsage,
)
from utils.exception_handler import BadRequestError

logger = logging.getLogger("app.services.consumption")

_MAX_WINDOW_DAYS = 366


def resolve_window(from_dt: datetime | None, to_dt: datetime | None) -> tuple[datetime, datetime]:
    """Default window: current calendar month (UTC). Validates bounds."""
    now = datetime.now(timezone.utc)
    if to_dt is None:
        end = now
    else:
        end = to_dt if to_dt.tzinfo else to_dt.replace(tzinfo=timezone.utc)
    if from_dt is None:
        start = end.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    else:
        start = from_dt if from_dt.tzinfo else from_dt.replace(tzinfo=timezone.utc)
    if start >= end:
        raise BadRequestError("'from' must be earlier than 'to'")
    if end - start > timedelta(days=_MAX_WINDOW_DAYS):
        raise BadRequestError(f"Range cannot exceed {_MAX_WINDOW_DAYS} days")
    return start, end


def _base_filters(start: datetime, end: datetime):
    return [
        ChatMessage.createdAt >= start,
        ChatMessage.createdAt < end,
        ChatMessage.category.in_([
            MessageCategory.QUERY,
            MessageCategory.ANSWER,
            MessageCategory.TOOL_CALL,
            MessageCategory.RETRIEVAL,
        ]),
    ]


_ANS = ChatMessage.category == MessageCategory.ANSWER


def _aggregate(
    db: Session,
    scope_filters: list,
    start: datetime,
    end: datetime,
) -> dict:
    """One shared aggregation pass for the shared (totals/models/intents/per_day)
    section of both endpoints. `scope_filters` constrain the conversation join."""
    joined = select(ChatMessage).select_from(ChatMessage).join(
        ChatConversation, ChatMessage.conversation_id == ChatConversation.id
    )

    # Totals — single-row aggregation with FILTER clauses (one round-trip).
    totals_row = db.execute(
        select(
            func.count(ChatMessage.id).filter(ChatMessage.category == MessageCategory.QUERY).label("queries"),
            func.count(ChatMessage.id).filter(_ANS).label("answers"),
            func.coalesce(func.sum(ChatMessage.prompt_tokens).filter(_ANS), 0).label("prompt_tokens"),
            func.coalesce(func.sum(ChatMessage.completion_tokens).filter(_ANS), 0).label("completion_tokens"),
            func.avg(ChatMessage.latency_ms).filter(_ANS, ChatMessage.latency_ms.is_not(None)).label("avg_latency"),
            func.count(ChatMessage.id).filter(ChatMessage.category == MessageCategory.TOOL_CALL).label("tool_calls"),
            func.count(ChatMessage.id).filter(ChatMessage.category == MessageCategory.RETRIEVAL).label("retrievals"),
            func.count(ChatMessage.id).filter(_ANS, ChatMessage.status == "failed").label("failed"),
            func.count(ChatMessage.id).filter(_ANS, ChatMessage.status == "degraded").label("degraded"),
            func.count(func.distinct(ChatMessage.conversation_id)).label("conversations"),
        ).select_from(ChatMessage).join(
            ChatConversation, ChatMessage.conversation_id == ChatConversation.id
        ).where(
            *_base_filters(start, end),
            *scope_filters,
        )
    ).one()

    prompt_tokens = int(totals_row.prompt_tokens or 0)
    completion_tokens = int(totals_row.completion_tokens or 0)

    # Model breakdown (answers only — embeddings are logged without model info).
    model_rows = db.execute(
        select(
            ChatMessage.model,
            ChatMessage.provider,
            func.count(ChatMessage.id).label("answers"),
            func.coalesce(func.sum(ChatMessage.prompt_tokens), 0).label("prompt_tokens"),
            func.coalesce(func.sum(ChatMessage.completion_tokens), 0).label("completion_tokens"),
        ).select_from(ChatMessage).join(
            ChatConversation, ChatMessage.conversation_id == ChatConversation.id
        ).where(
            ChatMessage.createdAt >= start,
            ChatMessage.createdAt < end,
            _ANS,
            ChatMessage.model.is_not(None),
            *scope_filters,
        ).group_by(ChatMessage.model, ChatMessage.provider)
        .order_by(func.sum(func.coalesce(ChatMessage.prompt_tokens, 0) + func.coalesce(ChatMessage.completion_tokens, 0)).desc())
    ).all()

    # Intent mix over answers.
    intent_rows = db.execute(
        select(
            ChatMessage.intent,
            func.count(ChatMessage.id).label("answers"),
        ).select_from(ChatMessage).join(
            ChatConversation, ChatMessage.conversation_id == ChatConversation.id
        ).where(
            ChatMessage.createdAt >= start,
            ChatMessage.createdAt < end,
            _ANS,
            *scope_filters,
        ).group_by(ChatMessage.intent)
    ).all()

    # Daily series (UTC days) — queries, answers, tokens.
    day_expr = func.to_char(func.date_trunc("day", ChatMessage.createdAt), "YYYY-MM-DD")
    day_rows = db.execute(
        select(
            day_expr.label("day"),
            func.count(ChatMessage.id).filter(ChatMessage.category == MessageCategory.QUERY).label("queries"),
            func.count(ChatMessage.id).filter(_ANS).label("answers"),
            func.coalesce(func.sum(func.coalesce(ChatMessage.prompt_tokens, 0) + func.coalesce(ChatMessage.completion_tokens, 0)), 0).label("total_tokens"),
        ).select_from(ChatMessage).join(
            ChatConversation, ChatMessage.conversation_id == ChatConversation.id
        ).where(
            *_base_filters(start, end),
            *scope_filters,
        ).group_by(day_expr).order_by(day_expr)
    ).all()

    return {
        "totals": ConsumptionTotals(
            conversations=int(totals_row.conversations or 0),
            queries=int(totals_row.queries or 0),
            answers=int(totals_row.answers or 0),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            avg_latency_ms=(float(totals_row.avg_latency) if totals_row.avg_latency is not None else None),
            failed=int(totals_row.failed or 0),
            degraded=int(totals_row.degraded or 0),
            tool_calls=int(totals_row.tool_calls or 0),
        ),
        "models": [
            ModelUsage(
                model=row.model,
                provider=row.provider,
                answers=int(row.answers),
                prompt_tokens=int(row.prompt_tokens),
                completion_tokens=int(row.completion_tokens),
            )
            for row in model_rows
        ],
        "intents": [
            IntentUsage(intent=row.intent or "unknown", answers=int(row.answers))
            for row in intent_rows
        ],
        "per_day": [
            DailyUsage(day=row.day, queries=int(row.queries), answers=int(row.answers), total_tokens=int(row.total_tokens))
            for row in day_rows
        ],
    }


def get_my_consumption_handler(
    db: Session, user: User, from_dt: datetime | None, to_dt: datetime | None
) -> ConsumptionResponse:
    """One user's own consumption — every conversation they own, org-wide."""
    start, end = resolve_window(from_dt, to_dt)
    data = _aggregate(db, [ChatConversation.user_id == user.id], start, end)
    return ConsumptionResponse(**data, **{"from": start, "to": end})


def get_org_consumption_handler(
    db: Session,
    organization_id: uuid.UUID,
    from_dt: datetime | None,
    to_dt: datetime | None,
    detail_user_id: uuid.UUID | None = None,
):
    """Organization-wide consumption. When `detail_user_id` is set, returns
    that single member's detailed view (models/intents/per_day) — used by the
    expandable rows on the manage-organization page."""
    start, end = resolve_window(from_dt, to_dt)

    if detail_user_id is not None:
        member = db.get(User, detail_user_id)
        if member is None or member.organizationId != organization_id:
            raise BadRequestError("User not found in this organization")
        data = _aggregate(db, [ChatConversation.user_id == detail_user_id], start, end)
        return ConsumptionResponse(**data, **{"from": start, "to": end})

    org_filter = [ChatConversation.organization_id == organization_id]
    data = _aggregate(db, org_filter, start, end)

    # Per-workspace split (workspace_id NULL = org-global scope).
    ws_name = Workspace.name
    ws_rows = db.execute(
        select(
            ChatConversation.workspace_id,
            ws_name,
            func.count(ChatMessage.id).filter(ChatMessage.category == MessageCategory.QUERY).label("queries"),
            func.count(ChatMessage.id).filter(_ANS).label("answers"),
            func.coalesce(func.sum(func.coalesce(ChatMessage.prompt_tokens, 0) + func.coalesce(ChatMessage.completion_tokens, 0)), 0).label("total_tokens"),
        ).select_from(ChatMessage).join(
            ChatConversation, ChatMessage.conversation_id == ChatConversation.id
        ).outerjoin(
            Workspace, ChatConversation.workspace_id == Workspace.id
        ).where(
            *_base_filters(start, end),
            *org_filter,
        ).group_by(ChatConversation.workspace_id, ws_name)
        .order_by(func.sum(func.coalesce(ChatMessage.prompt_tokens, 0) + func.coalesce(ChatMessage.completion_tokens, 0)).desc())
    ).all()

    # Per-user split: every org member, zero-filled when inactive in range.
    conv_aggregates = (
        select(
            ChatConversation.user_id.label("user_id"),
            func.count(ChatMessage.id).filter(ChatMessage.category == MessageCategory.QUERY).label("queries"),
            func.count(ChatMessage.id).filter(_ANS).label("answers"),
            func.coalesce(func.sum(ChatMessage.prompt_tokens).filter(_ANS), 0).label("prompt_tokens"),
            func.coalesce(func.sum(ChatMessage.completion_tokens).filter(_ANS), 0).label("completion_tokens"),
            func.avg(ChatMessage.latency_ms).filter(_ANS, ChatMessage.latency_ms.is_not(None)).label("avg_latency"),
            func.count(func.distinct(ChatMessage.conversation_id)).label("conversations"),
        ).select_from(ChatMessage).join(
            ChatConversation, ChatMessage.conversation_id == ChatConversation.id
        ).where(
            *_base_filters(start, end),
            *org_filter,
        ).group_by(ChatConversation.user_id)
    ).subquery()

    user_rows = db.execute(
        select(
            User.id,
            User.name,
            User.email,
            User.role,
            func.coalesce(conv_aggregates.c.queries, 0).label("queries"),
            func.coalesce(conv_aggregates.c.answers, 0).label("answers"),
            func.coalesce(conv_aggregates.c.prompt_tokens, 0).label("prompt_tokens"),
            func.coalesce(conv_aggregates.c.completion_tokens, 0).label("completion_tokens"),
            conv_aggregates.c.avg_latency.label("avg_latency"),
            func.coalesce(conv_aggregates.c.conversations, 0).label("conversations"),
        ).outerjoin(conv_aggregates, User.id == conv_aggregates.c.user_id)
        .where(User.organizationId == organization_id)
        .order_by(
            (func.coalesce(conv_aggregates.c.prompt_tokens, 0) + func.coalesce(conv_aggregates.c.completion_tokens, 0)).desc()
        )
    ).all()

    data["per_workspace"] = [
        WorkspaceUsage(
            workspace_id=str(row.workspace_id) if row.workspace_id else None,
            workspace_name=row.name or None,
            queries=int(row.queries),
            answers=int(row.answers),
            total_tokens=int(row.total_tokens),
        )
        for row in ws_rows
    ]
    data["users"] = [
        UserUsage(
            user_id=str(row.id),
            name=row.name,
            email=row.email,
            role=row.role.value,
            queries=int(row.queries),
            answers=int(row.answers),
            prompt_tokens=int(row.prompt_tokens),
            completion_tokens=int(row.completion_tokens),
            total_tokens=int(row.prompt_tokens) + int(row.completion_tokens),
            conversations=int(row.conversations),
            avg_latency_ms=(float(row.avg_latency) if row.avg_latency is not None else None),
        )
        for row in user_rows
    ]
    return OrgConsumptionResponse(**data, **{"from": start, "to": end})
