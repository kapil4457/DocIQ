"""Per-request AI context: who is making the model call.

The policy gateway is a process-singleton; tenant attribution (org + user
for credit enforcement/ledger) arrives via a contextvar set by the
orchestrator at turn start. Calls outside a user context (cron, worker,
evaluation probes) skip credit enforcement — by design.
"""

from __future__ import annotations

import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Event

from services.ai.gateways.base import GatewayCancelled


@dataclass(frozen=True)
class AiRequestContext:
    organization_id: uuid.UUID
    user_id: uuid.UUID
    conversation_id: uuid.UUID | None = None
    cancel_event: Event | None = None
    # Absolute time.monotonic() deadline of the WHOLE turn. When set, the
    # policy gateway caps every completion/embedding attempt chain to it —
    # one budget shared by all calls of the turn instead of a fresh one per
    # logical call.
    deadline: float | None = None
    # Identity of the executing turn (chat_messages.turn_id) for ledger
    # correlation and log attribution.
    turn_id: uuid.UUID | None = None


_ctx: ContextVar[AiRequestContext | None] = ContextVar("ai_request_context", default=None)


def set_ai_request_context(ctx: AiRequestContext | None) -> None:
    _ctx.set(ctx)


def get_ai_request_context() -> AiRequestContext | None:
    return _ctx.get()


def clear_ai_request_context() -> None:
    _ctx.set(None)


def raise_if_cancelled() -> None:
    ctx = _ctx.get()
    if ctx is not None and ctx.cancel_event is not None and ctx.cancel_event.is_set():
        raise GatewayCancelled("Generation cancelled by the caller")
