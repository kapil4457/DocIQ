"""Generic adapter for gateways exposing the OpenAI chat/embedding API."""

from __future__ import annotations

import logging
import time
from typing import Any

import requests

from services.ai.gateways.base import BaseGateway, GatewayError, GenerationResult
from services.ai.gateway.resilience import max_retries, retry_base_seconds

logger = logging.getLogger("app.ai.gateways.openai_compat")
_RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


class OpenAICompatGateway(BaseGateway):
    def __init__(self, *, provider_name: str, base_url: str, api_key: str) -> None:
        if not base_url:
            raise GatewayError(f"Gateway {provider_name!r} has no base_url configured")
        if not api_key:
            raise GatewayError(f"Gateway {provider_name!r} has no api_key configured")
        self.provider_name = provider_name
        self.base_url = base_url.rstrip("/")
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        })

    def complete(self, *, system: str, messages: list[dict[str, str]], max_tokens: int,
                 temperature: float, timeout: float, model: str,
                 tools: list[dict[str, Any]] | None = None,
                 tool_choice: Any = None) -> GenerationResult:
        body: dict[str, Any] = {
            "model": model,
            "messages": ([{"role": "system", "content": system}] if system else []) + messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        started = time.perf_counter()
        try:
            res = self._session.post(f"{self.base_url}/chat/completions", json=body,
                                     timeout=timeout)
        except requests.RequestException as exc:
            raise GatewayError(f"{self.provider_name} request failed: {exc}") from exc
        elapsed = int((time.perf_counter() - started) * 1000)
        if res.status_code != 200:
            raise _response_error(res, self.provider_name)
        try:
            response_body = res.json()
        except ValueError as exc:
            raise GatewayError(f"{self.provider_name} returned invalid JSON") from exc
        return _parse(
            response_body, elapsed_ms=elapsed, provider=self.provider_name,
            requested_model=model,
        )

    def embed_query(self, text: str, model: str | None, timeout: float,
                    dimensions: int | None = None) -> list[float]:
        if not model:
            raise GatewayError("Embedding model must be selected from the database catalog")
        payload: dict[str, Any] = {"model": model, "input": [text]}
        if dimensions:
            payload["dimensions"] = dimensions
        retries = max_retries()
        last_error: GatewayError | None = None
        for attempt in range(retries + 1):
            try:
                res = self._session.post(
                    f"{self.base_url}/embeddings", json=payload, timeout=timeout)
            except requests.RequestException as exc:
                last_error = GatewayError(f"{self.provider_name} embedding failed: {exc}")
            else:
                if res.status_code == 200:
                    try:
                        body = res.json()
                    except ValueError as exc:
                        raise GatewayError(
                            f"{self.provider_name} returned invalid embedding JSON"
                        ) from exc
                    data = body.get("data") if isinstance(body, dict) else None
                    vector = (
                        data[0].get("embedding")
                        if isinstance(data, list) and data and isinstance(data[0], dict)
                        else None
                    )
                    if not isinstance(vector, list) or not vector:
                        raise GatewayError(f"{self.provider_name} embedding returned no vector")
                    if dimensions and len(vector) != dimensions:
                        raise GatewayError(
                            f"{self.provider_name} embedding dimension mismatch: "
                            f"got {len(vector)}, expected {dimensions}"
                        )
                    try:
                        return [float(value) for value in vector]
                    except (TypeError, ValueError) as exc:
                        raise GatewayError(
                            f"{self.provider_name} embedding returned non-numeric values"
                        ) from exc

                last_error = _response_error(res, self.provider_name)
                if res.status_code not in _RETRYABLE_STATUS:
                    raise last_error

            if attempt < retries:
                delay = retry_base_seconds() * (2 ** attempt)
                logger.warning(
                    "%s embedding attempt %d/%d failed (%s); retrying in %.1fs",
                    self.provider_name, attempt + 1, retries + 1, last_error, delay,
                )
                time.sleep(delay)

        raise GatewayError(
            f"{self.provider_name} embedding failed after {retries + 1} attempts: {last_error}"
        ) from last_error


def _response_error(response: requests.Response, provider: str) -> GatewayError:
    try:
        body = response.json()
    except ValueError:
        body = {}
    usage = body.get("usage") if isinstance(body, dict) else {}
    usage = usage if isinstance(usage, dict) else {}
    return GatewayError(
        f"{provider} HTTP {response.status_code}: {response.text[:300]}",
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
    )


def _parse(body: Any, *, elapsed_ms: int, provider: str,
           requested_model: str) -> GenerationResult:
    if not isinstance(body, dict):
        raise GatewayError(f"{provider}: unexpected response body")
    choices = body.get("choices")
    usage = body.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    if not choices:
        raise GatewayError(
            f"{provider}: empty response",
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
    choice = choices[0]
    if not isinstance(choice, dict):
        raise GatewayError(f"{provider}: unexpected response choice")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise GatewayError(f"{provider}: response choice has no message")
    tool_calls = None
    raw_tool_calls = message.get("tool_calls")
    if raw_tool_calls:
        if not isinstance(raw_tool_calls, list):
            raise GatewayError(f"{provider}: response tool_calls is not a list")
        tool_calls = []
        for i, tool_call in enumerate(raw_tool_calls):
            function = tool_call.get("function") if isinstance(tool_call, dict) else None
            if not isinstance(function, dict):
                raise GatewayError(f"{provider}: response contains an invalid tool call")
            tool_calls.append({
                "id": tool_call.get("id", f"call_{i}"),
                "type": "function",
                "function": {
                    "name": function.get("name", ""),
                    "arguments": function.get("arguments", "{}"),
                },
            })
    text = message.get("content") or ""
    if not isinstance(text, str):
        raise GatewayError(f"{provider}: response message content is not text")
    text = text.strip()
    finish_reason = choice.get("finish_reason")
    if not text and finish_reason == "length" and not tool_calls:
        details = usage.get("completion_tokens_details")
        reasoning_tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
        reason = (
            f"Model {provider}/{requested_model} used {reasoning_tokens} reasoning tokens "
            "and hit the output cap before answering"
            if reasoning_tokens
            else "Generation hit the output cap before producing content"
        )
        raise GatewayError(
            f"{reason} - raise RAG_MAX_OUTPUT_TOKENS or select a model that emits a response.",
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
    return GenerationResult(
        text=text,
        model=body.get("model") or "unknown",
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        total_tokens=usage.get("total_tokens"),
        provider=provider,
        tool_calls=tool_calls,
        raw={"finish_reason": finish_reason, "latency_ms": elapsed_ms},
    )
