"""Base gateway interface for AI generation providers.

Mirrors the provider pattern in document_service: an ABC + a registry keyed
by config, so adding another AI vendor later is one adapter + one registry
entry. The `tools` parameter exists from day one as the MCP seam — when tool
calling lands, gateways that support it pass the tool schemas through and
return tool_call records; storage of those interactions is handled by the
chat message layer (category=tool_call/tool_result), not here.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("app.ai.gateways")


@dataclass(frozen=True)
class GenerationResult:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    provider: str = ""
    # Future MCP: list of tool_call dicts the model requested.
    # None when the model answered directly.
    tool_calls: list[dict[str, Any]] | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class GatewayError(RuntimeError):
    """Raised when a gateway cannot complete a generation request."""


class BaseGateway(ABC):
    """One long-lived gateway instance; thread-safe via a requests.Session."""

    provider_name: str = "base"

    @abstractmethod
    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        timeout: float,
        model: str,
        tools: list[dict[str, Any]] | None = None,
    ) -> GenerationResult:
        """Generate one assistant response.

        `messages` is a list of {"role": "user"|"assistant", "content": str}.
        `tools` is reserved for future MCP tool-calling; providers that don't
        support it should raise GatewayError when tools are passed.
        """
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, text: str, model: str, timeout: float) -> list[float]:
        """Embed one query text; dimension must match the chunk table."""
        raise NotImplementedError
