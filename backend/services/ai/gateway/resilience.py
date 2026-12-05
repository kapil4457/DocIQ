"""Gateway resilience: retries with exponential backoff + fallback chains.

Policy (industry standard for LLM gateways):
- A transient failure (provider 429/timeout/5xx) is retried on the SAME
  candidate with exponential backoff — bounded by RAG_GATEWAY_MAX_RETRIES.
- A candidate that keeps failing is abandoned; the chain advances to the
  next model/provider from the database-configured chain.
- All candidates exhausted → GatewayError with every attempt's reason.
  The orchestrator's existing degradation paths (fail-open routing, agent
  cap fallback) continue to work unchanged on top of this.

Env: RAG_GATEWAY_MAX_RETRIES (default 2 — per candidate), RAG_GATEWAY_RETRY_BASE_S
(default 0.5 — exponential base), RAG_GATEWAY_TOTAL_TIMEOUT (default 120s —
one deadline shared by attempts and fallback candidates).
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Sequence
from typing import Any, Callable

from services.ai.gateways.base import GatewayError
from services.ai.gateway.selection import ModelChoice

logger = logging.getLogger("app.ai.gateway.resilience")


def max_retries() -> int:
    try:
        return max(0, int(os.getenv("RAG_GATEWAY_MAX_RETRIES", "2")))
    except ValueError:
        return 2


def retry_base_seconds() -> float:
    try:
        return max(0.0, float(os.getenv("RAG_GATEWAY_RETRY_BASE_S", "0.5")))
    except ValueError:
        return 0.5


def complete_with_resilience(
    *,
    task: str,
    build_gateway: Callable[[object], object],   # candidate (dict|ModelChoice|provider) -> BaseGateway
    complete_call: Callable[[object, str], object],  # (candidate, model) -> GenerationResult
    on_fallback: Callable[[str, str], None] | None = None,  # (from, to) for audit
    on_attempt_failure: Callable[[object, str, GatewayError], None] | None = None,
    chain: Sequence[ModelChoice | dict[str, Any]] | None = None,
    retries_override: int | None = None,      # per-task retry budget (e.g. light: 0)
    deadline: float | None = None,            # absolute time.monotonic() deadline
) -> object:
    """Run one model call across the task's candidate chain with retries.

    `complete_call` receives (gateway, model) and must raise GatewayError on
    failure. Retries happen within a candidate; failures advance the chain.
    """
    attempts: list[str] = []
    chain = chain or ()
    if not chain:
        raise GatewayError(f"No database-configured model candidates for task {task!r}")
    retries = retries_override if retries_override is not None else max_retries()
    base = retry_base_seconds()

    def _model_of(choice) -> str:
        return choice["model"] if isinstance(choice, dict) else choice.model

    def _label_of(choice) -> str:
        if isinstance(choice, dict):
            source = choice.get("gateway") or choice.get("provider") or "primary"
            return f"{source}/{choice['model']}"
        return f"{choice.provider or 'primary'}/{choice.model}"

    for index, choice in enumerate(chain):
        if deadline is not None and time.monotonic() >= deadline:
            attempts.append("total gateway deadline exceeded")
            break
        try:
            gateway = build_gateway(choice)
        except Exception as exc:  # noqa: BLE001 — gateway unavailable → next candidate
            attempts.append(f"{_label_of(choice)}: gateway unavailable ({exc})")
            continue
        model = _model_of(choice)
        for attempt in range(retries + 1):
            if deadline is not None and time.monotonic() >= deadline:
                attempts.append(f"{_label_of(choice)}: total gateway deadline exceeded")
                break
            try:
                return complete_call(choice, model)
            except GatewayError as exc:
                if on_attempt_failure is not None:
                    on_attempt_failure(choice, model, exc)
                attempts.append(f"{_label_of(choice)}: {exc}")
                if attempt < retries:
                    delay = base * (2 ** attempt)
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            attempts.append("total gateway deadline exceeded")
                            break
                        delay = min(delay, remaining)
                    time.sleep(delay)
                elif on_fallback is not None:
                    nxt = _label_of(chain[index + 1]) if index + 1 < len(chain) else "<exhausted>"
                    on_fallback(_label_of(choice), nxt)

    raise GatewayError(
        f"All model candidates failed for task {task!r}: " + " | ".join(attempts)
    )
