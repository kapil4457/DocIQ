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
import uuid
from typing import Any, Callable

from services.ai.credits import service as credits
from services.ai.gateway import context as ai_context
from services.ai.gateway.resilience import (
    complete_with_resilience,
    max_retries,
    retry_base_seconds,
)
from services.ai.gateway.selection import ModelChoice
from services.ai.gateways.base import (
    BaseGateway,
    GatewayCancelled,
    GatewayError,
    GenerationResult,
)

logger = logging.getLogger("app.ai.gateway.policy")


class AiUsageAccountingError(RuntimeError):
    """Raised rather than returning an answer whose usage could not be saved."""


class PolicyGateway(BaseGateway):
    @property
    def provider_name(self) -> str:
        return self._inner.provider_name

    def __init__(self, inner: BaseGateway,
                 build_for_provider: Callable[[str], BaseGateway],
                 db_session_factory) -> None:
        self._inner = inner
        self._build_for_provider = build_for_provider
        self._db_session_factory = db_session_factory
        super().__init__()

    # -- plumbing ---------------------------------------------------------------

    def _gateway_for(self, candidate, cache: dict | None = None) -> BaseGateway:
        """Adapter for one chain candidate. Candidates are dicts
        {gateway, provider, model} (DB chain) or ModelChoice (global chain):
        - dict with gateway → generic OpenAI-compatible adapter built from the
          gateway registry row (base_url + decrypted key, cached per gateway)
        - dict/ModelChoice with only provider → built provider adapter
        - empty provider → the boot (inner) adapter

        `cache` is a per-logical-call resolution map: resilience resolves the
        adapter before an attempt and the attempt body needs it again — one
        lookup per candidate per call, not two.
        """
        if isinstance(candidate, dict):
            gateway_name = candidate.get("gateway")
            provider = candidate.get("provider") or ""
        else:
            gateway_name = None
            provider = getattr(candidate, "provider", "") or ""
        cache_key = (
            f"gateway:{gateway_name}" if gateway_name
            else f"provider:{provider}" if provider
            else "inner"
        )
        if cache is not None and cache_key in cache:
            return cache[cache_key]
        if isinstance(candidate, dict) and candidate.get("gateway"):
            if _ensure_gateway_active(gateway_name):
                gateway = self._inner
            else:
                gateway = _db_gateway_cached(gateway_name)
        elif provider:
            gateway = self._build_for_provider(provider)
        else:
            gateway = self._inner
        if cache is not None:
            cache[cache_key] = gateway
        return gateway

    def _record_usage(self, *, task: str, provider: str, model: str,
                      prompt_tokens: int, completion_tokens: int,
                      failed: bool,
                      reservation_id=None, usage_id: uuid.UUID | None = None,
                      metadata_json: dict | None = None) -> bool:
        ctx = ai_context.get_ai_request_context()
        if ctx is None:
            return False
        # Reconciliation: every attempt's usage lands on the turn's cumulative
        # metrics exactly once, independently of ledger write retries.
        ctx.usage.record(
            task=task,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            failed=failed,
        )
        usage_id = usage_id or uuid.uuid4()
        for attempt in range(3):
            db = None
            try:
                db = self._db_session_factory()
                if credits.record_usage(
                    db, organization_id=ctx.organization_id, user_id=ctx.user_id,
                    task=task, provider=provider or "unknown", model=model or "unknown",
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    failed=failed, reservation_id=reservation_id, usage_id=usage_id,
                    metadata_json=metadata_json,
                ):
                    return True
            except Exception as exc:  # noqa: BLE001 — retry transient ledger failures
                logger.error("AI credit ledger write attempt %d failed: %s", attempt + 1, exc)
            finally:
                if db is not None:
                    db.close()
            if attempt < 2:
                time.sleep(0.05 * (attempt + 1))
        return False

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
                 tool_choice: Any = None, task: str = "generation",
                 on_delta: Callable[[dict[str, Any]], None] | None = None,
                 cancel_event=None,
                 response_schema: dict[str, Any] | None = None,
                 schema_name: str | None = None,
                 schema_strict: bool = False) -> GenerationResult:
        ctx = ai_context.get_ai_request_context()
        if cancel_event is None and ctx is not None:
            cancel_event = ctx.cancel_event
        if cancel_event is not None and cancel_event.is_set():
            raise GatewayCancelled("Generation cancelled by the caller")
        from services.ai.config import get_ai_config
        is_mock = get_ai_config().gateway_mode == "mock"

        if is_mock:
            # Evaluation mock mode must work without a seeded model catalog
            # and must never fall through to a live provider.
            chain = [ModelChoice(provider="mock", model="mock_scripted", task=task)]
        elif model is None:
            from services.ai.gateway import model_config
            org_id = ctx.organization_id if ctx is not None else None
            chain = model_config.resolve_for_org(org_id, task)
        else:
            from services.ai.gateway import model_config
            org_id = ctx.organization_id if ctx is not None else None
            chain = [ModelChoice(provider="", model=model, task=task)]
            chain += [
                candidate for candidate in model_config.resolve_for_org(org_id, task)
                if candidate.get("model") != model
            ]
        if not chain:
            raise GatewayError(f"No active {task} models are configured in the database")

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
        # Turn-level budget: when the caller carries an absolute turn
        # deadline, the whole attempt chain (retries + fallbacks included)
        # ends at the EARLIER of the per-call budget and the turn budget.
        if ctx is not None and ctx.deadline is not None:
            deadline = min(deadline, ctx.deadline)

        prompt_chars = sum(len(str(m.get("content") or "")) for m in messages) + len(system or "")
        track_usage = ctx is not None and not is_mock
        # One adapter resolution per candidate for this whole logical call:
        # resilience resolves before an attempt and the attempt body reuses it.
        resolution_cache: dict = {}

        def _claim_turn_attempt() -> None:
            if ctx is None:
                return
            limit = _turn_attempt_budget()
            if ctx.usage.claim_attempt() > limit:
                raise GatewayError(
                    "Turn provider-attempt budget exhausted",
                    retryable=False,
                )

        def _call(candidate, chosen_model: str) -> GenerationResult:
            _claim_turn_attempt()
            gateway = self._gateway_for(candidate, resolution_cache)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GatewayError("Total gateway deadline exceeded")
            provider = gateway.provider_name
            reservation_id = None
            accounting_failed = False
            if track_usage:
                from services.ai.credits import pricing
                estimate = pricing.estimate_cost_micros(
                    provider, chosen_model, prompt_chars, max_tokens)
                ctx.usage.record_estimate(estimate)
                reservation_id = self._reserve_budget(ctx, estimate)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if reservation_id is not None:
                    self._release_budget(reservation_id)
                    reservation_id = None
                raise GatewayError("Total gateway deadline exceeded before provider attempt")
            try:
                call_kwargs = {
                    "system": system,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "timeout": min(timeout, remaining),
                    "model": chosen_model,
                    "tools": tools,
                    "tool_choice": tool_choice,
                }
                if on_delta is not None:
                    call_kwargs["on_delta"] = on_delta
                if cancel_event is not None:
                    call_kwargs["cancel_event"] = cancel_event
                if response_schema is not None:
                    call_kwargs["response_schema"] = response_schema
                    call_kwargs["schema_name"] = schema_name
                    call_kwargs["schema_strict"] = schema_strict
                result = gateway.complete(**call_kwargs)
            except GatewayError as exc:
                if on_delta is not None:
                    on_delta({"type": "reset"})
                if track_usage:
                    if not self._record_usage(
                        task=task, provider=provider, model=chosen_model,
                        prompt_tokens=exc.prompt_tokens or 0,
                        completion_tokens=exc.completion_tokens or 0,
                        failed=True, reservation_id=reservation_id,
                        metadata_json={
                            "usage_available": exc.usage_available,
                            "error_type": type(exc).__name__,
                            "cancelled": isinstance(exc, GatewayCancelled),
                        },
                    ):
                        accounting_failed = True
                        if on_delta is not None:
                            on_delta({"type": "reset"})
                        raise AiUsageAccountingError(
                            "Failed to persist usage for an unsuccessful provider attempt"
                        ) from exc
                    reservation_id = None
                raise
            else:
                if track_usage:
                    if not self._record_usage(
                        task=task, provider=result.provider or provider,
                        model=result.model or chosen_model,
                        prompt_tokens=result.prompt_tokens or 0,
                        completion_tokens=result.completion_tokens or 0,
                        failed=False, reservation_id=reservation_id,
                    ):
                        accounting_failed = True
                        if on_delta is not None:
                            on_delta({"type": "reset"})
                        raise AiUsageAccountingError(
                            "Failed to persist usage for a successful provider response"
                        )
                    reservation_id = None
                return result
            finally:
                if reservation_id is not None and not accounting_failed:
                    self._release_budget(reservation_id)

        # Light and routing tasks fail fast to their fallback chain (no
        # same-model retry): during a provider hang, 2 retries x timeout
        # would hold the UI ~90s before fallback ever fired. Routing is
        # fail-open by design, so advancing the chain beats retrying.
        retries_override = 0 if task in ("light", "routing") else None
        return complete_with_resilience(
            task=task,
            build_gateway=lambda candidate: self._gateway_for(candidate, resolution_cache),
            complete_call=_call,
            chain=chain, retries_override=retries_override, deadline=deadline,
            on_fallback=lambda frm, to: logger.warning(
                "Gateway fallback fired for task=%s: %s -> %s", task, frm, to))

    def _embed_with_policy(self, texts: list[str], model: str | None, timeout: float,
                           dimensions: int | None = None, cancel_event=None) -> list[list[float]]:
        """Embedding with the full policy stack (model routing, retry budget,
        credit accounting) — shared by embed_query (single) and embed_batch
        (one provider round-trip for many inputs)."""
        ctx = ai_context.get_ai_request_context()
        if cancel_event is None and ctx is not None:
            cancel_event = ctx.cancel_event
        if cancel_event is not None and cancel_event.is_set():
            raise GatewayCancelled("Embedding cancelled by the caller")
        from services.ai.config import get_ai_config
        config = get_ai_config()
        is_mock = config.gateway_mode == "mock"
        selected_model = model or config.embedding_model
        candidate = ModelChoice(
            provider="mock" if is_mock else "",
            model=selected_model,
            task="embedding",
        )

        gateway = self._gateway_for(candidate)
        provider = candidate.provider or gateway.provider_name
        track_usage = ctx is not None and not is_mock
        try:
            total_timeout = max(0.1, float(os.getenv("RAG_GATEWAY_TOTAL_TIMEOUT", "120")))
        except ValueError:
            total_timeout = 120.0
        deadline = time.monotonic() + total_timeout
        # Same turn-level budget as completions: one embedding chain may
        # retry, but never past the turn's absolute deadline.
        if ctx is not None and ctx.deadline is not None:
            deadline = min(deadline, ctx.deadline)
        retries = max_retries()
        retry_base = retry_base_seconds()
        last_error: GatewayError | None = None

        batch_supported = hasattr(gateway, "embed_batch")
        attempt_budget = _turn_attempt_budget()

        for attempt in range(retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if last_error is not None:
                    raise last_error
                raise GatewayError("Total embedding deadline exceeded")
            if ctx is not None and ctx.usage.claim_attempt() > attempt_budget:
                raise GatewayError(
                    "Turn provider-attempt budget exhausted",
                    retryable=False,
                )

            reservation_id = None
            accounting_failed = False
            if track_usage:
                from services.ai.credits import pricing
                estimate = pricing.estimate_cost_micros(
                    provider, selected_model, sum(len(t) for t in texts), 0)
                ctx.usage.record_estimate(estimate)
                reservation_id = self._reserve_budget(ctx, estimate)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if reservation_id is not None:
                    self._release_budget(reservation_id)
                    reservation_id = None
                raise GatewayError("Total embedding deadline exceeded before provider attempt")
            try:
                if batch_supported:
                    result = gateway.embed_batch(
                        texts, model=selected_model, timeout=min(timeout, remaining),
                        dimensions=dimensions,
                        **({"cancel_event": cancel_event} if cancel_event is not None else {}),
                    )
                else:
                    # Non-batch gateways: sequential single-text calls within
                    # this attempt (correctness preserved; batching sacrificed).
                    result = []
                    for text in texts:
                        result.append(gateway.embed_query(
                            text, model=selected_model, timeout=min(timeout, remaining),
                            dimensions=dimensions,
                            **({"cancel_event": cancel_event} if cancel_event is not None else {}),
                        ))
            except GatewayCancelled as exc:
                if track_usage:
                    if not self._record_usage(
                        task="embedding", provider=provider, model=selected_model,
                        prompt_tokens=exc.prompt_tokens or 0,
                        completion_tokens=exc.completion_tokens or 0,
                        failed=True, reservation_id=reservation_id,
                        metadata_json={
                            "usage_available": exc.usage_available,
                            "error_type": type(exc).__name__,
                            "cancelled": True,
                        },
                    ):
                        accounting_failed = True
                        raise AiUsageAccountingError(
                            "Failed to persist usage for a cancelled embedding attempt"
                        ) from exc
                    reservation_id = None
                raise
            except GatewayError as exc:
                last_error = exc
                if track_usage:
                    if not self._record_usage(
                        task="embedding", provider=provider, model=selected_model,
                        prompt_tokens=exc.prompt_tokens or 0,
                        completion_tokens=exc.completion_tokens or 0,
                        failed=True, reservation_id=reservation_id,
                        metadata_json={
                            "usage_available": exc.usage_available,
                            "error_type": type(exc).__name__,
                            "status_code": exc.status_code,
                            "retryable": exc.retryable,
                        },
                    ):
                        accounting_failed = True
                        raise AiUsageAccountingError(
                            "Failed to persist usage for an unsuccessful embedding attempt"
                        ) from exc
                    reservation_id = None
                # Permanent failures (bad key, invalid schema, caller error)
                # cannot be repaired by retrying the same candidate.
                if not getattr(exc, "retryable", True) or attempt == retries:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                delay = _embed_backoff(attempt, retry_base, exc.retry_after)
                if delay <= 0:
                    continue
                time.sleep(min(delay, remaining))
            else:
                if track_usage:
                    from services.ai.tokens import estimate_tokens
                    if not self._record_usage(
                        task="embedding", provider=provider, model=selected_model,
                        prompt_tokens=sum(estimate_tokens(t) for t in texts),
                        completion_tokens=0,
                        failed=False, reservation_id=reservation_id,
                    ):
                        accounting_failed = True
                        raise AiUsageAccountingError(
                            "Failed to persist usage for a successful embedding response"
                        )
                    reservation_id = None
                return result
            finally:
                if reservation_id is not None and not accounting_failed:
                    self._release_budget(reservation_id)

    def embed_query(self, text: str, model: str | None, timeout: float,
                    dimensions: int | None = None, cancel_event=None) -> list[float]:
        return self._embed_with_policy(
            [text], model=model, timeout=timeout,
            dimensions=dimensions, cancel_event=cancel_event)[0]

    def embed_batch(self, texts: list[str], model: str | None, timeout: float,
                    dimensions: int | None = None, cancel_event=None) -> list[list[float]]:
        """Many inputs, ONE provider round-trip (gateway permitting)."""
        return self._embed_with_policy(
            list(texts), model=model, timeout=timeout,
            dimensions=dimensions, cancel_event=cancel_event)


def _turn_attempt_budget() -> int:
    """Maximum provider attempts (completions + embeddings) one turn may
    spend. A single budget shared by every call keeps a retry storm from
    multiplying across the agent loop's tool steps."""
    try:
        return max(1, int(os.getenv("RAG_GATEWAY_TURN_ATTEMPT_BUDGET", "32")))
    except ValueError:
        return 32


def _embed_backoff(attempt: int, base: float, retry_after: float | None) -> float:
    """Jittered exponential backoff for embedding attempts, honoring a
    provider Retry-After hint."""
    from services.ai.gateway.resilience import _backoff_seconds
    return _backoff_seconds(attempt, base, retry_after)


# --- DB-configured gateway adapters (cached per gateway name) -------------------

from services.ai.gateways.base import GatewayError  # noqa: E402
_db_gateway_cache: dict[str, BaseGateway] = {}
# (loaded_at_monotonic, (active, is_default)) per gateway. Gateway state is
# read on every attempt path; a short TTL collapses the repeated DB lookups
# without delaying admin changes beyond a few seconds.
_gateway_state_cache: dict[str, tuple[float, tuple[bool, bool]]] = {}
_GATEWAY_STATE_TTL = 5.0


def invalidate_gateway_resolution(gateway_name: str | None = None) -> None:
    """Drop cached gateway state (and optionally the adapter). Called by
    model-config writes; TTL expiry covers out-of-process changes."""
    if gateway_name is None:
        _gateway_state_cache.clear()
    else:
        _gateway_state_cache.pop(gateway_name, None)


def _gateway_row_state(gateway_name: str) -> tuple[bool, bool]:
    now = time.monotonic()
    cached = _gateway_state_cache.get(gateway_name)
    if cached is not None and now - cached[0] < _GATEWAY_STATE_TTL:
        return cached[1]
    from database.db_engine import SessionLocal
    from database.models.ai_model_config import AiGatewayRegistry
    from sqlalchemy import select

    db = SessionLocal()
    try:
        row = db.execute(
            select(AiGatewayRegistry.active, AiGatewayRegistry.is_default)
            .where(AiGatewayRegistry.name == gateway_name)
        ).first()
    finally:
        db.close()
    state = (bool(row[0]), bool(row[1])) if row is not None else (False, False)
    _gateway_state_cache[gateway_name] = (now, state)
    return state


def _ensure_gateway_active(gateway_name: str) -> bool:
    active, is_default = _gateway_row_state(gateway_name)
    if not active:
        raise GatewayError(f"Gateway {gateway_name!r} is missing or inactive")
    return is_default


def _db_gateway_cached(gateway_name: str) -> BaseGateway:
    active, _ = _gateway_row_state(gateway_name)
    if not active:
        _db_gateway_cache.pop(gateway_name, None)
        raise GatewayError(f"Gateway {gateway_name!r} is missing or inactive")
    gw = _db_gateway_cache.get(gateway_name)
    if gw is not None:
        return gw
    from database.db_engine import SessionLocal
    from database.models.ai_model_config import AiGatewayRegistry
    from sqlalchemy import select

    db = SessionLocal()
    try:
        row = db.execute(
            select(AiGatewayRegistry)
            .where(AiGatewayRegistry.name == gateway_name)
        ).scalar_one_or_none()
    finally:
        db.close()
    if row is None or not row.active:
        _db_gateway_cache.pop(gateway_name, None)
        invalidate_gateway_resolution(gateway_name)
        raise GatewayError(f"Gateway {gateway_name!r} is missing or inactive")
    if not row.base_url or not row.api_key_encrypted:
        raise GatewayError(f"Gateway {gateway_name!r} has no base_url or api_key stored")
    from services.ai.gateways.openai_compat import OpenAICompatGateway
    from services.mcp_service import _decrypt_header_value
    gw = OpenAICompatGateway(provider_name=row.name, base_url=row.base_url,
                             api_key=_decrypt_header_value(row.api_key_encrypted))
    _db_gateway_cache[gateway_name] = gw
    return gw
