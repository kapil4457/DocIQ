"""Gateway construction — OpenAI-compatible adapters, cached per process."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable

from services.ai.gateways.base import BaseGateway, GatewayError, GenerationResult


def _register_mock_scripted() -> BaseGateway:
    from services.ai.gateways.mock_scripted import MockScriptedGateway
    return MockScriptedGateway()


def _resolve_default_gateway() -> BaseGateway:
    from sqlalchemy import select

    from database.db_engine import SessionLocal
    from database.models.ai_model_config import AiGatewayRegistry
    from services.ai.gateways.base import GatewayError

    db = SessionLocal()
    try:
        name = db.execute(
            select(AiGatewayRegistry.name).where(
                AiGatewayRegistry.is_default.is_(True),
                AiGatewayRegistry.active.is_(True),
            )
        ).scalar_one_or_none()
    finally:
        db.close()
    if not name:
        raise GatewayError("No active default AI gateway is configured in the database")

    from services.ai.gateway.policy import _db_gateway_cached
    return _db_gateway_cached(name)


class DatabaseDefaultGateway(BaseGateway):
    """Resolve the current database default gateway when each call is made."""

    @property
    def provider_name(self) -> str:
        return _resolve_default_gateway().provider_name

    def complete(self, *, system: str, messages: list[dict[str, str]],
                 max_tokens: int, temperature: float, timeout: float,
                 model: str | None, tools: list[dict[str, Any]] | None = None,
                 tool_choice: Any = None,
                 task: str = "generation",
                 on_delta: Callable[[dict[str, Any]], None] | None = None,
                 cancel_event=None,
                 response_schema: dict[str, Any] | None = None,
                 schema_name: str | None = None,
                 schema_strict: bool = False) -> GenerationResult:
        if not model:
            raise GatewayError("A model must be selected before calling the provider")
        call_kwargs = {
            "system": system,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "timeout": timeout,
            "model": model,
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
        return _resolve_default_gateway().complete(**call_kwargs)

    def embed_query(self, text: str, model: str | None, timeout: float,
                    dimensions: int | None = None, cancel_event=None) -> list[float]:
        if not model:
            raise GatewayError("Embedding model must be resolved from the database catalog")
        return _resolve_default_gateway().embed_query(
            text, model, timeout, dimensions=dimensions, cancel_event=cancel_event,
        )


def build_generation_gateway() -> BaseGateway:
    """Build the configured generation gateway (cached per process).

    Returns a PolicyGateway wrapping the provider adapter: task-based model
    selection, retries + provider/model fallbacks, and AI-credit
    enforcement/ledger (via the per-request AI context)."""
    return _build_gateway()


def build_for_provider(provider: str) -> BaseGateway:
    """Resolve a database-configured gateway by its registry name."""
    if provider == "mock":
        return _register_mock_scripted_cached()
    from services.ai.gateway.policy import _db_gateway_cached
    return _db_gateway_cached(provider)


@lru_cache
def _register_mock_scripted_cached() -> BaseGateway:
    return _register_mock_scripted()


@lru_cache
def _build_gateway() -> BaseGateway:
    from services.ai.config import get_ai_config
    inner = (
        _register_mock_scripted_cached()
        if get_ai_config().gateway_mode == "mock"
        else DatabaseDefaultGateway()
    )
    from database.db_engine import SessionLocal
    from services.ai.gateway.policy import PolicyGateway
    return PolicyGateway(inner, build_for_provider, SessionLocal)
