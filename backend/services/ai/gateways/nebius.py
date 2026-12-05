"""Nebius Token Factory gateway (OpenAI-compatible chat + embeddings)."""

from __future__ import annotations

import logging
import time
from typing import Any

import requests

from services.ai.gateways.base import BaseGateway, GatewayError, GenerationResult

logger = logging.getLogger("app.ai.gateways.nebius")

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 2.0


class NebiusGateway(BaseGateway):
    provider_name = "nebius"

    def __init__(self, api_key: str, base_url: str) -> None:
        base_url = (base_url or "").rstrip("/")
        if not api_key:
            raise GatewayError("NEBIUS_API_KEY is required for the Nebius gateway")
        self.base_url = base_url
        self._session = requests.Session()
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    # -- generation ---------------------------------------------------------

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
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "system", "content": system}, *messages],
        }
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        started = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self._session.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=self._headers,
                    timeout=timeout,
                )
                if response.status_code == 200:
                    try:
                        body = response.json()
                    except ValueError as exc:
                        # A 200 with an unparseable body (proxy truncation,
                        # malformed SSE-ish payload) is retryable, not fatal —
                        # raising here would leak a non-GatewayError as a 500.
                        last_error = GatewayError(f"Malformed 200 body: {exc}")
                    else:
                        return self._parse(body, elapsed_ms=int((time.perf_counter() - started) * 1000))
                if response.status_code in RETRYABLE_STATUS:
                    last_error = _response_error(response)
                else:
                    raise _response_error(response)
            except requests.RequestException as exc:
                last_error = exc

            if attempt < MAX_ATTEMPTS:
                delay = RETRY_BACKOFF_SECONDS * attempt
                logger.warning(
                    "Nebius generation attempt %d/%d failed (%s); retrying in %.1fs",
                    attempt, MAX_ATTEMPTS, last_error, delay,
                )
                time.sleep(delay)

        raise GatewayError(
            f"Generation failed after {MAX_ATTEMPTS} attempts: {last_error}"
        ) from last_error

    # -- embeddings ----------------------------------------------------------

    def embed_query(self, text: str, model: str, timeout: float, dimensions: int | None = None) -> list[float]:
        """Embed one query text. Dimension must match the document_chunks column."""
        payload: dict[str, Any] = {"model": model, "input": [text]}
        if dimensions:
            payload["dimensions"] = dimensions
        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self._session.post(
                    f"{self.base_url}/embeddings",
                    json=payload,
                    headers=self._headers,
                    timeout=timeout,
                )
                if response.status_code == 200:
                    data = response.json().get("data") or []
                    vector = data[0]["embedding"] if data else None
                    if not vector:
                        raise GatewayError("Embedding API returned no vector")
                    if dimensions and len(vector) != dimensions:
                        raise GatewayError(
                            f"Embedding dimension mismatch: API returned {len(vector)}, "
                            f"expected {dimensions}"
                        )
                    return [float(v) for v in vector]
                if response.status_code in RETRYABLE_STATUS:
                    last_error = GatewayError(f"HTTP {response.status_code}: {response.text[:300]}")
                else:
                    raise GatewayError(f"HTTP {response.status_code}: {response.text[:300]}")
            except requests.RequestException as exc:
                last_error = exc

            if attempt < MAX_ATTEMPTS:
                delay = RETRY_BACKOFF_SECONDS * attempt
                logger.warning(
                    "Nebius embedding attempt %d/%d failed (%s); retrying in %.1fs",
                    attempt, MAX_ATTEMPTS, last_error, delay,
                )
                time.sleep(delay)

        raise GatewayError(f"Embedding failed after {MAX_ATTEMPTS} attempts: {last_error}") from last_error

    # -- helpers ---------------------------------------------------------------

    def _parse(self, body: dict[str, Any], elapsed_ms: int) -> GenerationResult:
        try:
            choice = body["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise GatewayError(f"Unexpected generation response shape: {str(body)[:300]}") from exc

        usage = body.get("usage") or {}
        tool_calls = message.get("tool_calls")

        text = (message.get("content") or "").strip()
        if not text and choice.get("finish_reason") == "length" and not tool_calls:
            # Reasoning models spend the completion budget on thinking before
            # emitting content — make that diagnosable instead of a silent
            # empty answer.
            reasoning_tokens = (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens"
            )
            if reasoning_tokens:
                raise GatewayError(
                    f"Model {self.provider_name}/{self.model if hasattr(self, 'model') else ''} "
                    f"spent {reasoning_tokens} tokens on reasoning and hit the "
                    f"output cap before answering — raise RAG_MAX_OUTPUT_TOKENS "
                    f"or switch RAG_RESPONSE_MODEL to a non-reasoning model.",
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                )
            # Empty content + cap reached with NO tool calls: nothing usable.
            raise GatewayError(
                "Generation hit the output cap before producing content — "
                "raise RAG_MAX_OUTPUT_TOKENS.",
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
            )
        # NOTE: when tool_calls ARE present but content is empty with
        # finish_reason=length, the tool call (and its arguments) were
        # truncated mid-JSON — the agent loop handles that as a malformed
        # tool call and recovers; raising here would kill the whole turn.

        return GenerationResult(
            text=text,
            model=body.get("model", ""),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            provider=self.provider_name,
            tool_calls=tool_calls,
            raw={"finish_reason": choice.get("finish_reason"), "latency_ms": elapsed_ms},
        )


def _response_error(response: requests.Response) -> GatewayError:
    try:
        body = response.json()
    except ValueError:
        body = {}
    usage = body.get("usage") or {}
    return GatewayError(
        f"HTTP {response.status_code}: {response.text[:300]}",
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
    )
