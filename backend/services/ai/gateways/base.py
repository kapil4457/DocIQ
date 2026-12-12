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


# HTTP statuses that describe a caller/programming error: retrying the SAME
# candidate cannot help. A different guardrail/model in the chain still may,
# so resilience advances the chain without burning retries.
PERMANENT_STATUS_CODES = frozenset({400, 401, 403, 404, 405, 406, 410, 413, 414, 415, 422})
# 408/409/425/429 and the 5xx family are transient by definition.
TRANSIENT_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})


class GatewayError(RuntimeError):
    """Raised when a gateway cannot complete a generation request.

    Providers sometimes return usage alongside an unsuccessful response. Keep
    those counts attached so the policy layer can ledger billable failures.

    Typed failure metadata drives resilience: ``status_code`` (HTTP status
    when transport-level), ``retry_after`` (seconds, parsed from the
    provider's Retry-After header), and ``retryable`` (explicit transient /
    permanent classification). Unknown provider errors stay retryable — the
    historical safe default — while 400/401/403/timeout/schema failures are
    classified here once so every caller agrees.
    """

    def __init__(self, message: str, *, prompt_tokens: int | None = None,
                 completion_tokens: int | None = None,
                 status_code: int | None = None,
                 retry_after: float | None = None,
                 retryable: bool | None = None,
                 error_kind: str | None = None) -> None:
        super().__init__(message)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.status_code = status_code
        self.retry_after = retry_after
        if retryable is None:
            retryable = _classify_retryable(message, status_code)
        self.retryable = bool(retryable)
        self.permanent = not self.retryable
        self.error_kind = error_kind or ("transient" if self.retryable else "permanent")

    @property
    def usage_available(self) -> bool:
        return self.prompt_tokens is not None or self.completion_tokens is not None


def _classify_retryable(message: str, status_code: int | None) -> bool:
    """Conservative transient/permanent classification for one failure."""
    if status_code is not None:
        if status_code in PERMANENT_STATUS_CODES:
            return False
        if status_code in TRANSIENT_STATUS_CODES or status_code >= 500:
            return True
        if 400 <= status_code < 500:
            # 4xx outside the explicit lists (e.g. provider-specific 4xx)
            # is a caller problem unless it is a throttling/timeout code.
            return False
    lowered = (message or "").lower()
    if any(marker in lowered for marker in (
        "cancelled", "canceled", "deadline exceeded", "timed out", "timeout",
        "temporarily", "rate limit", "too many requests", "overloaded",
        "connection reset", "connection aborted", "request failed",
    )):
        return True
    if any(marker in lowered for marker in (
        "http 400", "http 401", "http 403", "http 404", "http 422",
        "api key", "unauthorized", "forbidden", "invalid schema",
        "schema rejected", "draft rejected", "structured", "no structured-output",
        "unsupported parameter", "unknown field", "not supported",
        "schema validation", "invalid request", "validation error",
        # Deterministic at a fixed cap: the same model at the same cap
        # will truncate again; advance the chain instead of retrying.
        "output cap",
    )):
        return False
    # Unknown provider failures: retry (historical behavior, safest for
    # transient transport hiccups that surface without a status).
    return True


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
