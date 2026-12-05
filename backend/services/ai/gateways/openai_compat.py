"""Generic OpenAI-compatible gateway adapter.

Every configured gateway (nebius, openrouter, …) is OpenAI-compatible, so
ONE adapter serves them all: construction takes (base_url, api_key) from the
gateway registry (DB, Fernet-encrypted) — adding a gateway is data, not code.
Same interface as BaseGateway; the calling code never changes.
"""

from __future__ import annotations

import json
import time
from typing import Any

import requests

from services.ai.gateways.base import BaseGateway, GenerationResult


class OpenAICompatGateway(BaseGateway):
    def __init__(self, *, provider_name: str, base_url: str, api_key: str) -> None:
        if not base_url:
            raise ValueError(f"gateway {provider_name!r} has no base_url configured")
        if not api_key:
            raise ValueError(f"gateway {provider_name!r} has no api_key configured")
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
            raise _gateway_error(f"{self.provider_name} request failed: {exc}") from exc
        elapsed = int((time.perf_counter() - started) * 1000)
        if res.status_code != 200:
            try:
                body = res.json()
            except ValueError:
                body = {}
            usage = body.get("usage") or {}
            raise _gateway_error(
                f"{self.provider_name} HTTP {res.status_code}: {res.text[:200]}",
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
            )
        return _parse(res.json(), elapsed_ms=elapsed, provider=self.provider_name)

    def embed_query(self, text: str, model: str, timeout: float,
                    dimensions: int | None = None) -> list[float]:
        payload: dict[str, Any] = {"model": model, "input": [text]}
        if dimensions:
            payload["dimensions"] = dimensions
        try:
            res = self._session.post(f"{self.base_url}/embeddings", json=payload, timeout=timeout)
        except requests.RequestException as exc:
            raise _gateway_error(f"{self.provider_name} embedding failed: {exc}") from exc
        if res.status_code != 200:
            raise _gateway_error(f"{self.provider_name} embedding HTTP {res.status_code}")
        data = res.json().get("data", [])
        if not data:
            raise _gateway_error(f"{self.provider_name} embedding returned no data")
        return data[0]["embedding"]


def _gateway_error(message: str, *, prompt_tokens: int | None = None,
                   completion_tokens: int | None = None):
    from services.ai.gateways.base import GatewayError
    return GatewayError(message, prompt_tokens=prompt_tokens,
                         completion_tokens=completion_tokens)


def _parse(body: dict, *, elapsed_ms: int, provider: str) -> GenerationResult:
    from services.ai.gateways.base import GatewayError
    choices = body.get("choices") or []
    usage = body.get("usage") or {}
    if not choices:
        raise GatewayError(
            f"{provider}: empty response",
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
    message = choices[0].get("message") or {}
    tool_calls = None
    if message.get("tool_calls"):
        tool_calls = [
            {"id": tc.get("id", f"call_{i}"), "type": "function",
             "function": {"name": tc.get("function", {}).get("name", ""),
                          "arguments": tc.get("function", {}).get("arguments", "{}")}}
            for i, tc in enumerate(message["tool_calls"])
        ]
    return GenerationResult(
        text=message.get("content") or "",
        model=body.get("model") or "unknown",
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        total_tokens=usage.get("total_tokens"),
        provider=provider,
        tool_calls=tool_calls,
        raw={"finish_reason": choices[0].get("finish_reason"), "latency_ms": elapsed_ms},
    )
