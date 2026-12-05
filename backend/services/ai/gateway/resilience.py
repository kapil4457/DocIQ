"""Gateway resilience: retries with exponential backoff + fallback chains.

Policy (industry standard for LLM gateways):
- A transient failure (provider 429/timeout/5xx) is retried on the SAME
  candidate with exponential backoff — bounded by RAG_GATEWAY_MAX_RETRIES.
- A candidate that keeps failing is abandoned; the chain advances to the
  next model/provider from selection.resolve_chain().
- All candidates exhausted → GatewayError with every attempt's reason.
  The orchestrator's existing degradation paths (fail-open routing, agent
  cap fallback) continue to work unchanged on top of this.

Env: RAG_GATEWAY_MAX_RETRIES (default 2 — per candidate), RAG_GATEWAY_RETRY_BASE_S
(default 0.5 — exponential base).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Callable

from services.ai.gateways.base import GatewayError
from services.ai.gateway.selection import ModelChoice, resolve_chain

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
    build_gateway: Callable[[str], object],   # provider name -> BaseGateway
    complete_call: Callable[[object, str], object],  # (gateway, model) -> GenerationResult
    on_fallback: Callable[[str, str], None] | None = None,  # (from, to) for audit
    chain: list[ModelChoice] | None = None,   # explicit chain (else resolve_chain(task))
    retries_override: int | None = None,      # per-task retry budget (e.g. light: 0)
) -> object:
    """Run one model call across the task's candidate chain with retries.

    `complete_call` receives (gateway, model) and must raise GatewayError on
    failure. Retries happen within a candidate; failures advance the chain.
    """
    attempts: list[str] = []
    chain = chain if chain is not None else resolve_chain(task)
    retries = retries_override if retries_override is not None else max_retries()
    base = retry_base_seconds()

    for index, choice in enumerate(chain):
        try:
            gateway = build_gateway(choice.provider)
        except Exception as exc:  # noqa: BLE001 — provider unavailable → next candidate
            attempts.append(f"{choice.provider or 'primary'}/{choice.model}: provider unavailable ({exc})")
            continue
        for attempt in range(retries + 1):
            try:
                return complete_call(gateway, choice.model)
            except GatewayError as exc:
                attempts.append(f"{choice.provider or 'primary'}/{choice.model}: {exc}")
                if attempt < retries:
                    time.sleep(base * (2 ** attempt))
                elif on_fallback is not None:
                    on_fallback(
                        f"{choice.provider or 'primary'}/{choice.model}",
                        (chain[index + 1].model if index + 1 < len(chain) else "<exhausted>"),
                    )

    raise GatewayError(
        f"All model candidates failed for task {task!r}: " + " | ".join(attempts)
    )
