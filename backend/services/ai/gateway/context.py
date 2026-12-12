"""Per-request AI context: who is making the model call.

The policy gateway is a process-singleton; tenant attribution (org + user
for credit enforcement/ledger) arrives via a contextvar set by the
orchestrator at turn start. Calls outside a user context (cron, worker,
evaluation probes) skip credit enforcement — by design.

The context also carries the turn's cumulative provider-attempt accounting.
Every attempt (successful or failed, completion or embedding) records its
usage here, so turn metrics and billing views can reconcile the FULL cost of
a turn — not just the tokens of the final response. The object is mutable by
design (the dataclass is frozen so the tenant identity cannot be swapped
mid-turn).
"""

from __future__ import annotations

import threading
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Event

from services.ai.gateways.base import GatewayCancelled


class AttemptUsage:
    """Thread-safe accumulator for one turn's provider attempts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.attempts = 0
        self.failed_attempts = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.estimated_micros = 0
        self.by_task: dict[str, int] = {}

    def claim_attempt(self) -> int:
        """Reserve the next attempt slot; returns the 1-based attempt index."""
        with self._lock:
            self.attempts += 1
            return self.attempts

    def record(
        self,
        *,
        task: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        failed: bool,
        estimated_micros: int = 0,
    ) -> None:
        with self._lock:
            self.prompt_tokens += int(prompt_tokens or 0)
            self.completion_tokens += int(completion_tokens or 0)
            self.estimated_micros += int(estimated_micros or 0)
            if failed:
                self.failed_attempts += 1
            self.by_task[task] = self.by_task.get(task, 0) + 1

    def record_estimate(self, micros: int) -> None:
        with self._lock:
            self.estimated_micros += max(0, int(micros or 0))

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "attempts": self.attempts,
                "failed_attempts": self.failed_attempts,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
                "estimated_micros": self.estimated_micros,
                "by_task": dict(self.by_task),
            }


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
    # Cumulative attempt accounting for this turn (mutable by design).
    usage: AttemptUsage = field(default_factory=AttemptUsage, compare=False)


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
