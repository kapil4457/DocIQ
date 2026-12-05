"""Gateway registry — keyed by AI_GATEWAY_PROVIDER, built once per process."""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

from services.ai.config import get_ai_config
from services.ai.gateways.base import BaseGateway, GatewayError

_BUILDERS: dict[str, Callable[[], BaseGateway]] = {}


def _register_nebius() -> BaseGateway:
    from services.ai.gateways.nebius import NebiusGateway

    config = get_ai_config()
    return NebiusGateway(api_key=config.nebius_api_key, base_url=config.nebius_base_url)


_BUILDERS["nebius"] = _register_nebius


def _register_mock_scripted() -> BaseGateway:
    from services.ai.gateways.mock_scripted import MockScriptedGateway
    return MockScriptedGateway()


# Evaluation-only: AI_GATEWAY_PROVIDER=mock activates the scripted gateway
# (evaluation run <suite> --mode mock). Never for production traffic.
_BUILDERS["mock"] = _register_mock_scripted


def build_generation_gateway() -> BaseGateway:
    """Build the configured generation gateway (cached per process).

    Returns a PolicyGateway wrapping the provider adapter: task-based model
    selection, retries + provider/model fallbacks, and AI-credit
    enforcement/ledger (via the per-request AI context)."""
    return _build_gateway()


def build_for_provider(provider: str) -> BaseGateway:
    """Build (and cache) a gateway for a SPECIFIC provider — used by the
    policy gateway to route fallback candidates to other providers."""
    return _build_for_provider_cached(provider)


@lru_cache
def _build_for_provider_cached(provider: str) -> BaseGateway:
    factory = _BUILDERS.get(provider)
    if factory is None:
        raise GatewayError(
            f"Unknown AI provider {provider!r} (available: {', '.join(sorted(_BUILDERS))})"
        )
    return factory()


@lru_cache
def _build_gateway() -> BaseGateway:
    config = get_ai_config()
    factory = _BUILDERS.get(config.gateway_provider)
    if factory is None:
        raise GatewayError(
            f"Unknown AI_GATEWAY_PROVIDER {config.gateway_provider!r} "
            f"(available: {', '.join(sorted(_BUILDERS))})"
        )
    inner = factory()
    from database.db_engine import SessionLocal
    from services.ai.gateway.policy import PolicyGateway
    return PolicyGateway(inner, build_for_provider, SessionLocal)
