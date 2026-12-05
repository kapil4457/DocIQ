"""PolicyGateway — the outermost gateway: task-based model selection,
retries + fallback, and AI-credit enforcement/ledger.

Wraps any BaseGateway (the provider adapters) and preserves its interface.
Task-aware calls resolve organization-configured chains; an explicit
`model=` remains supported for callers that intentionally pin a model.

Credits: when an AiRequestContext is set (the orchestrator sets it per
turn), complete() and embedding calls atomically reserve estimated spend
before contacting a provider, then replace the reservation with actual
usage in the ledger. Calls without a context are not tenant-attributed.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable

from services.ai.credits import service as credits
from services.ai.gateway import context as ai_context
from services.ai.gateway.resilience import complete_with_resilience
from services.ai.gateway.selection import ModelChoice, resolve_chain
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

    def _gateway_for(self, candidate) -> BaseGateway:
        """Adapter for one chain candidate. Candidates are dicts
        {gateway, provider, model} (DB chain) or ModelChoice (global chain):
        - dict with gateway → generic OpenAI-compatible adapter built from the
          gateway registry row (base_url + decrypted key, cached per gateway)
        - dict/ModelChoice with only provider → built provider adapter
        - empty provider → the boot (inner) adapter
        """
        if isinstance(candidate, dict):
            gateway_name = candidate.get("gateway")
            provider = candidate.get("provider") or ""
            if gateway_name:
                if gateway_name == self._inner.provider_name:
                    return self._inner
                return _db_gateway_cached(gateway_name)
            if not provider:
                return self._inner
            return self._build_for_provider(provider)
        provider = getattr(candidate, "provider", "") or ""
        if not provider:
            return self._inner
        return self._build_for_provider(provider)

    def _record_usage(self, *, task: str, provider: str, model: str,
                      prompt_tokens: int, completion_tokens: int,
                      failed: bool,
                      reservation_id=None) -> bool:
        ctx = ai_context.get_ai_request_context()
        if ctx is None:
            return False
        db = None
        try:
            db = self._db_session_factory()
            return credits.record_usage(
                db, organization_id=ctx.organization_id, user_id=ctx.user_id,
                task=task, provider=provider or "unknown", model=model or "unknown",
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                failed=failed, reservation_id=reservation_id)
        except Exception as exc:  # noqa: BLE001 — usage accounting is best-effort
            logger.error("AI credit ledger write FAILED (usage not recorded!): %s", exc)
            return False
        finally:
            if db is not None:
                db.close()

    def _reserve_budget(self, ctx, estimated_micros: int):
        db = self._db_session_factory()
        try:
            return credits.reserve_budget(
                db, organization_id=ctx.organization_id, user_id=ctx.user_id,
                estimated_micros=estimated_micros)
        finally:
            db.close()

    def _release_budget(self, reservation_id) -> None:
        db = self._db_session_factory()
        try:
            credits.release_reservation(db, reservation_id)
        finally:
            db.close()

    # -- BaseGateway interface ---------------------------------------------------

    def complete(self, *, system: str, messages: list[dict[str, str]],
                 max_tokens: int, temperature: float, timeout: float,
                 model: str | None, tools: list[dict[str, Any]] | None = None,
                 tool_choice: Any = None, task: str = "generation") -> GenerationResult:
        ctx = ai_context.get_ai_request_context()

        if model is None:
            from services.ai.gateway import model_config
            org_id = ctx.organization_id if ctx is not None else None
            chain = model_config.resolve_for_org(org_id, task)
        else:
            chain = [ModelChoice(provider="", model=model, task=task)]
            chain += [c for c in resolve_chain(task) if c.model != model]
        if not chain:
            chain = resolve_chain(task)

        # Task-aware timeout: lightweight tasks (chit-chat, summaries) and
        # generation must not hold the UI for the full generation timeout when
        # a provider HANGS or is slow. A shorter wait detects the issue and
        # lets the fallback chain take over — 177s turns are unacceptable UX.
        task_timeout_env = {
            "light": "RAG_LIGHT_TIMEOUT",
            "generation": "RAG_GENERATION_TIMEOUT_TASK",
            "routing": "RAG_LIGHT_TIMEOUT",
        }
        env_key = task_timeout_env.get(task)
        if env_key:
            try:
                timeout = min(float(timeout), float(os.getenv(env_key, "30" if task == "light" else "45")))
            except ValueError:
                timeout = min(float(timeout), 30.0 if task == "light" else 45.0)

        try:
            total_timeout = max(0.1, float(os.getenv("RAG_GATEWAY_TOTAL_TIMEOUT", "120")))
        except ValueError:
            total_timeout = 120.0
        deadline = time.monotonic() + total_timeout

        def _call(candidate, chosen_model: str) -> GenerationResult:
            gateway = self._gateway_for(candidate)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GatewayError("Total gateway deadline exceeded")
            return gateway.complete(
                system=system, messages=messages, max_tokens=max_tokens,
                temperature=temperature, timeout=min(timeout, remaining), model=chosen_model,
                tools=tools, tool_choice=tool_choice,
            )

        reservation_id = None
        if ctx is not None:
            from services.ai.credits import pricing

            prompt_chars = sum(len(str(m.get("content") or "")) for m in messages) + len(system or "")
            estimates = []
            for candidate in chain:
                if isinstance(candidate, dict):
                    provider = candidate.get("gateway") or candidate.get("provider") or self._inner.provider_name
                    candidate_model = candidate["model"]
                else:
                    provider = candidate.provider or self._inner.provider_name
                    candidate_model = candidate.model
                estimates.append(pricing.estimate_cost_micros(
                    provider, candidate_model, prompt_chars, max_tokens))
            reservation_id = self._reserve_budget(ctx, max(estimates, default=0))

        # Light tasks fail fast to their fallback chain (no same-model retry):
        # during a provider hang, 2 retries x timeout would hold the UI ~90s
        # before fallback ever fired.
        retries_override = 0 if task == "light" else None
        call_succeeded = False
        try:
            result = complete_with_resilience(
                task=task, build_gateway=self._gateway_for, complete_call=_call,
                chain=chain, retries_override=retries_override, deadline=deadline,
                on_fallback=lambda frm, to: logger.warning(
                    "Gateway fallback fired for task=%s: %s -> %s", task, frm, to))
            call_succeeded = True
            self._record_usage(
                task=task, provider=result.provider, model=result.model,
                prompt_tokens=result.prompt_tokens or 0,
                completion_tokens=result.completion_tokens or 0,
                failed=False, reservation_id=reservation_id,
            )
            return result
        finally:
            if reservation_id is not None and not call_succeeded:
                self._release_budget(reservation_id)

    def embed_query(self, text: str, model: str, timeout: float,
                    dimensions: int | None = None) -> list[float]:
        ctx = ai_context.get_ai_request_context()
        reservation_id = None
        if ctx is not None:
            from services.ai.credits import pricing
            reservation_id = self._reserve_budget(
                ctx, pricing.estimate_cost_micros(
                    self._inner.provider_name, model, len(text), 0))
        call_succeeded = False
        try:
            result = self._inner.embed_query(text, model=model, timeout=timeout,
                                             dimensions=dimensions)
            call_succeeded = True
            if ctx is not None:
                from services.ai.tokens import estimate_tokens
                self._record_usage(
                    task="embedding", provider=self._inner.provider_name, model=model,
                    prompt_tokens=estimate_tokens(text), completion_tokens=0,
                    failed=False, reservation_id=reservation_id)
            return result
        finally:
            if reservation_id is not None and not call_succeeded:
                self._release_budget(reservation_id)


# --- DB-configured gateway adapters (cached per gateway name) -------------------

from services.ai.gateways.base import GatewayError  # noqa: E402
_db_gateway_cache: dict[str, BaseGateway] = {}


def _db_gateway_cached(gateway_name: str) -> BaseGateway:
    gw = _db_gateway_cache.get(gateway_name)
    if gw is not None:
        return gw
    from database.db_engine import SessionLocal
    from database.models.ai_model_config import AiGatewayRegistry
    db = SessionLocal()
    try:
        row = db.execute(
            __import__("sqlalchemy", fromlist=["select"]).select(AiGatewayRegistry)
            .where(AiGatewayRegistry.name == gateway_name)
        ).scalar_one_or_none()
    finally:
        db.close()
    if row is None:
        raise GatewayError(f"Gateway {gateway_name!r} is not configured")
    if not row.base_url or not row.api_key_encrypted:
        raise GatewayError(f"Gateway {gateway_name!r} has no base_url or api_key stored")
    from services.ai.gateways.openai_compat import OpenAICompatGateway
    from services.mcp_service import _decrypt_header_value
    gw = OpenAICompatGateway(provider_name=row.name, base_url=row.base_url,
                             api_key=_decrypt_header_value(row.api_key_encrypted))
    _db_gateway_cache[gateway_name] = gw
    return gw
