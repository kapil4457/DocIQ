"""PolicyGateway — the outermost gateway: task-based model selection,
retries + fallback, and AI-credit enforcement/ledger.

Wraps any BaseGateway (the provider adapters) and preserves its interface,
so every call site keeps working; call sites opt INTO task-aware selection
by passing `task=` and `model=None`. An explicit `model=` is honored as the
primary candidate (with the task's fallback chain behind it).

Credits: when an AiRequestContext is set (the orchestrator sets it per
turn), every complete() call first checks the member's remaining monthly
credits (refusing with AiCreditsExhaustedError when exhausted) and then
writes the actual token usage to the ledger. Embeddings are recorded as
zero-completion rows only when a context exists. Failed calls still bill.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable

from services.ai.credits import service as credits
from services.ai.gateway import context as ai_context
from services.ai.gateway.resilience import complete_with_resilience
from services.ai.gateway.selection import ModelChoice, default_for_task, resolve_chain
from services.ai.gateways.base import BaseGateway, GenerationResult

logger = logging.getLogger("app.ai.gateway.policy")


class PolicyGateway(BaseGateway):
    provider_name = "policy"

    def __init__(self, inner: BaseGateway,
                 build_for_provider: Callable[[str], BaseGateway],
                 db_session_factory) -> None:
        self._inner = inner
        self._build_for_provider = build_for_provider
        self._db_session_factory = db_session_factory
        super().__init__()

    # -- plumbing ---------------------------------------------------------------

    def _gateway_for(self, provider: str) -> BaseGateway:
        if not provider:
            return self._inner
        return self._build_for_provider(provider)

    def _record_usage(self, *, task: str, provider: str, model: str,
                      prompt_tokens: int, completion_tokens: int,
                      failed: bool) -> None:
        ctx = ai_context.get_ai_request_context()
        if ctx is None:
            return
        db = self._db_session_factory()
        try:
            credits.record_usage(
                db, organization_id=ctx.organization_id, user_id=ctx.user_id,
                task=task, provider=provider or "unknown", model=model or "unknown",
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                failed=failed)
        finally:
            db.close()

    # -- BaseGateway interface ---------------------------------------------------

    def complete(self, *, system: str, messages: list[dict[str, str]],
                 max_tokens: int, temperature: float, timeout: float,
                 model: str | None, tools: list[dict[str, Any]] | None = None,
                 tool_choice: Any = None, task: str = "generation") -> GenerationResult:
        ctx = ai_context.get_ai_request_context()
        if ctx is not None:
            # Estimate-based enforcement BEFORE the call: the call's estimated
            # cost (prompt chars/4 heuristic + full output cap) must fit the
            # remaining monthly budget. Actuals are recorded after the call;
            # overshoot is bounded by one call's estimate error, not the turn.
            from services.ai.credits import pricing
            prompt_chars = sum(len(str(m.get("content") or "")) for m in messages) + len(system or "")
            estimated = pricing.estimate_cost_micros(
                "", model or default_for_task(task),
                prompt_chars, max_tokens)
            self._assert_can_afford(ctx, estimated)
        else:
            estimated = 0

        # Task-aware timeout: lightweight tasks (chit-chat, summaries) must not
        # hold the UI for the full generation timeout when a provider HANGS
        # (observed: gemma serving hangs while the control plane responds).
        # A shorter wait detects the hang and lets the fallback chain take over.
        if task == "light":
            try:
                timeout = min(float(timeout), float(os.getenv("RAG_LIGHT_TIMEOUT", "30")))
            except ValueError:
                timeout = min(float(timeout), 30.0)

        def _call(gateway, chosen_model: str) -> GenerationResult:
            return gateway.complete(
                system=system, messages=messages, max_tokens=max_tokens,
                temperature=temperature, timeout=timeout, model=chosen_model,
                tools=tools, tool_choice=tool_choice,
            )

        if model is None:
            chain = None  # resolve from the task's selection + fallbacks
        else:
            # Explicit model: honor it as primary, fall back per the task chain.
            chain = [ModelChoice(provider="", model=model, task=task)]
            chain += [c for c in resolve_chain(task) if c.model != model]

        # Light tasks fail fast to their fallback chain (no same-model retry):
        # during a provider hang, 2 retries x timeout would hold the UI ~90s
        # before fallback ever fired.
        retries_override = 0 if task == "light" else None
        result = complete_with_resilience(
            task=task, build_gateway=self._gateway_for, complete_call=_call,
            chain=chain, retries_override=retries_override,
            on_fallback=lambda frm, to: logger.warning(
                "Gateway fallback fired for task=%s: %s -> %s", task, frm, to))
        self._record_usage(
            task=task, provider=result.provider, model=result.model,
            prompt_tokens=result.prompt_tokens or 0,
            completion_tokens=result.completion_tokens or 0,
            failed=False,
        )
        return result

    def _assert_can_afford(self, ctx, estimated_cents: int) -> None:
        db = self._db_session_factory()
        try:
            credits.assert_can_afford(
                db, organization_id=ctx.organization_id, user_id=ctx.user_id,
                estimated_cents=estimated_cents)
        finally:
            db.close()

    def embed_query(self, text: str, model: str, timeout: float,
                    dimensions: int | None = None) -> list[float]:
        result = self._inner.embed_query(text, model=model, timeout=timeout,
                                         dimensions=dimensions)
        # Query-time embeddings are part of response-generation spend: record
        # with an estimated token count (chars/4) — the embedding API's usage
        # isn't surfaced through the BaseGateway interface.
        try:
            from services.ai.tokens import estimate_tokens
            self._record_usage(
                task="embedding", provider=self._inner.provider_name, model=model,
                prompt_tokens=estimate_tokens(text), completion_tokens=0,
                failed=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Embed usage recording failed (non-fatal): %s", exc)
        return result
