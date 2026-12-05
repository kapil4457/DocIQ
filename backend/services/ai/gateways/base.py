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
    """Raised when a gateway cannot complete a generation request.

    Providers sometimes return usage alongside an unsuccessful response. Keep
    those counts attached so the policy layer can ledger billable failures.
    """

    def __init__(self, message: str, *, prompt_tokens: int | None = None,
                 completion_tokens: int | None = None) -> None:
        super().__init__(message)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens

    @property
    def usage_available(self) -> bool:
        return self.prompt_tokens is not None or self.completion_tokens is not None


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
        tool_choice: Any = None,
    ) -> GenerationResult:
        """Generate one assistant response.

        `messages` is a list of OpenAI-style messages (user/assistant/tool).
        `tools` are OpenAI-format tool schemas; providers that don't support
        tool calling should raise GatewayError when tools are passed.
        `tool_choice` forces a specific tool ("auto" | "none" | {"type":
        "function", "function": {"name": ...}}) — used by the agentic loop to
        force the final submit_answer call when the iteration cap is reached.
        """
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, text: str, model: str, timeout: float) -> list[float]:
        """Embed one query text; dimension must match the chunk table."""
        raise NotImplementedError
