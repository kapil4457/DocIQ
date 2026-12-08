"""Base gateway interface for AI generation providers.

The `tools` parameter carries OpenAI-format tool schemas through compatible
providers and returns tool-call records; persistence belongs to the chat
message layer, not the gateway.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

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
    # Provider stop reason ("stop", "length", ...). A tool-call response
    # with finish_reason="length" was truncated mid-call and must never be
    # dispatched — the typed tool boundary rejects it.
    finish_reason: str | None = None
    # Parsed payload when the caller requested a JSON-Schema response
    # (`response_schema`). The model's JSON is parsed exactly once and
    # validated by the caller's strict contract model; None for ordinary
    # text completions.
    structured: dict[str, Any] | None = None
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


class GatewayCancelled(GatewayError):
    """Raised when a caller disconnects and an in-flight generation is stopped."""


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
        model: str | None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        task: str = "generation",
        on_delta: Callable[[dict[str, Any]], None] | None = None,
        cancel_event=None,
        response_schema: dict[str, Any] | None = None,
        schema_name: str | None = None,
        schema_strict: bool = False,
    ) -> GenerationResult:
        """Generate one assistant response.

        `messages` is a list of OpenAI-style messages (user/assistant/tool).
        `tools` are OpenAI-format tool schemas; providers that don't support
        tool calling should raise GatewayError when tools are passed.
        `tool_choice` forces a specific tool ("auto" | "none" | {"type":
        "function", "function": {"name": ...}}) — used by the agentic loop to
        force the final submit_answer call when the iteration cap is reached.
        `task` lets policy gateways select the configured model chain.

        `response_schema` requests a native structured output: the provider
        must answer with a JSON object validating against the schema. The
        adapter picks the best channel it supports (native response_format /
        a forced schema-returning function call) and puts the parsed payload
        on `GenerationResult.structured`. There is NO text-repair path: a
        response that is not valid JSON, or was truncated by the output cap
        (finish_reason="length"), is a GatewayError — callers fail open on
        their own terms. `schema_name` labels the wire schema;
        `schema_strict` requests provider-side strict decoding where
        supported (server-side strict validation happens regardless).
        """
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, text: str, model: str | None, timeout: float,
                    dimensions: int | None = None, cancel_event=None) -> list[float]:
        """Embed one query text; dimension must match the chunk table."""
        raise NotImplementedError
