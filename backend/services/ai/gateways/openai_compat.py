"""Generic adapter for gateways exposing the OpenAI chat/embedding API."""

from __future__ import annotations

import json
import os
import time
import threading
from contextlib import contextmanager
from typing import Any, Callable

import requests

from services.ai.gateways.base import (
    BaseGateway,
    GatewayCancelled,
    GatewayError,
    GenerationResult,
)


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
                 temperature: float, timeout: float, model: str | None,
                 tools: list[dict[str, Any]] | None = None,
                 tool_choice: Any = None,
                 task: str = "generation",
                 on_delta: Callable[[dict[str, Any]], None] | None = None,
                 cancel_event=None) -> GenerationResult:
        _raise_if_cancelled(cancel_event)
        if not model:
            raise GatewayError("A model must be selected before calling the provider")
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
        if on_delta is not None:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        started = time.perf_counter()
        try:
            res = self._session.post(
                f"{self.base_url}/chat/completions", json=body,
                timeout=timeout, stream=on_delta is not None or cancel_event is not None,
            )
        except requests.RequestException as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayCancelled("Generation cancelled by the caller") from exc
            raise GatewayError(f"{self.provider_name} request failed: {exc}") from exc
        if cancel_event is not None and cancel_event.is_set():
            res.close()
            raise GatewayCancelled("Generation cancelled by the caller")
        elapsed = int((time.perf_counter() - started) * 1000)
        if res.status_code != 200:
            raise _response_error(res, self.provider_name)
        if on_delta is not None:
            try:
                with _cancel_response_on_event(res, cancel_event):
                    body = _collect_stream(res, on_delta, cancel_event)
            except GatewayCancelled:
                raise
            except requests.RequestException as exc:
                if cancel_event is not None and cancel_event.is_set():
                    raise GatewayCancelled("Generation cancelled by the caller") from exc
                raise GatewayError(
                    f"{self.provider_name} streaming request failed: {exc}"
                ) from exc
            except (ValueError, KeyError, TypeError) as exc:
                raise GatewayError(
                    f"{self.provider_name} returned an invalid streaming response"
                ) from exc
            elapsed = int((time.perf_counter() - started) * 1000)
            return _parse(
                body, elapsed_ms=elapsed, provider=self.provider_name,
                requested_model=model,
            )
        try:
            with _cancel_response_on_event(res, cancel_event):
                _raise_if_cancelled(cancel_event)
                response_body = res.json()
        except GatewayCancelled:
            raise
        except requests.RequestException as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayCancelled("Generation cancelled by the caller") from exc
            raise GatewayError(f"{self.provider_name} request failed: {exc}") from exc
        except ValueError as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayCancelled("Generation cancelled by the caller") from exc
            raise GatewayError(f"{self.provider_name} returned invalid JSON") from exc
        return _parse(
            response_body, elapsed_ms=elapsed, provider=self.provider_name,
            requested_model=model,
        )

    def embed_query(self, text: str, model: str | None, timeout: float,
                    dimensions: int | None = None, cancel_event=None) -> list[float]:
        vectors = self.embed_batch([text], model=model, timeout=timeout,
                                   dimensions=dimensions, cancel_event=cancel_event)
        return vectors[0]

    def embed_batch(self, texts: list[str], model: str | None, timeout: float,
                    dimensions: int | None = None, cancel_event=None) -> list[list[float]]:
        """Embed multiple inputs in ONE API round-trip. The embeddings
        endpoint accepts an input array — sequential single-text calls cost a
        full provider round-trip each, which dominates cold-start turns when
        the provider is slow."""
        _raise_if_cancelled(cancel_event)
        if not model:
            raise GatewayError("Embedding model must be set in the backend AI configuration")
        if not texts:
            return []
        payload: dict[str, Any] = {"model": model, "input": list(texts)}
        if dimensions:
            payload["dimensions"] = dimensions
        try:
            res = self._session.post(
                f"{self.base_url}/embeddings", json=payload, timeout=timeout,
                stream=cancel_event is not None)
        except requests.RequestException as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayCancelled("Embedding cancelled by the caller") from exc
            raise GatewayError(f"{self.provider_name} embedding failed: {exc}") from exc
        if cancel_event is not None and cancel_event.is_set():
            res.close()
            raise GatewayCancelled("Embedding cancelled by the caller")
        if res.status_code != 200:
            raise _response_error(res, self.provider_name)
        try:
            with _cancel_response_on_event(res, cancel_event):
                _raise_if_cancelled(cancel_event)
                body = res.json()
        except GatewayCancelled:
            raise
        except requests.RequestException as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayCancelled("Embedding cancelled by the caller") from exc
            raise GatewayError(f"{self.provider_name} embedding failed: {exc}") from exc
        except ValueError as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayCancelled("Embedding cancelled by the caller") from exc
            raise GatewayError(
                f"{self.provider_name} returned invalid embedding JSON"
            ) from exc
        data = body.get("data") if isinstance(body, dict) else None
        if not (isinstance(data, list) and data):
            raise GatewayError(f"{self.provider_name} embedding returned no data")
        # OpenAI order is not guaranteed: sort by index.
        ordered = sorted(
            (item for item in data if isinstance(item, dict)),
            key=lambda item: item.get("index", 0),
        )
        vectors: list[list[float]] = []
        for item in ordered:
            vector = item.get("embedding")
            if not isinstance(vector, list) or not vector:
                raise GatewayError(f"{self.provider_name} embedding returned no vector")
            if dimensions and len(vector) != dimensions:
                raise GatewayError(
                    f"{self.provider_name} embedding dimension mismatch: "
                    f"got {len(vector)}, expected {dimensions}"
                )
            try:
                vectors.append([float(value) for value in vector])
            except (TypeError, ValueError) as exc:
                raise GatewayError(
                    f"{self.provider_name} embedding returned non-numeric values"
                ) from exc
        if len(vectors) != len(texts):
            raise GatewayError(
                f"{self.provider_name} batch embedding returned {len(vectors)} "
                f"vectors for {len(texts)} inputs"
            )
        return vectors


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


def _collect_stream(
    response,
    on_delta: Callable[[dict[str, Any]], None],
    cancel_event=None,
    max_stream_bytes: int | None = None,
) -> dict[str, Any]:
    """Collect an OpenAI-compatible SSE completion while forwarding draft deltas.

    `max_stream_bytes` (default: RAG_STREAM_MAX_BYTES, 1 MiB) is a HARD cap on
    the accumulated streamed content — a trickling or runaway provider
    stream cannot buffer unbounded data in memory."""
    if max_stream_bytes is None:
        try:
            max_stream_bytes = max(1024, int(os.getenv("RAG_STREAM_MAX_BYTES", str(1_048_576))))
        except ValueError:
            max_stream_bytes = 1_048_576
    content: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    finish_reason = None
    usage: dict[str, Any] = {}
    bytes_collected = 0

    try:
        for line in response.iter_lines(decode_unicode=True, chunk_size=1):
            _raise_if_cancelled(cancel_event)
            if isinstance(line, bytes):
                line = line.decode("utf-8")
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            bytes_collected += len(payload)
            if bytes_collected > max_stream_bytes:
                raise GatewayError(
                    f"Streaming response exceeded the {max_stream_bytes}-byte cap"
                )
            event = json.loads(payload)
            if not isinstance(event, dict):
                continue
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            choices = event.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                continue
            choice = choices[0]
            finish_reason = choice.get("finish_reason") or finish_reason
            delta = choice.get("delta") or {}
            text = delta.get("content")
            if isinstance(text, str) and text:
                content.append(text)
                on_delta({"type": "text", "content": text})
            for tool_delta in delta.get("tool_calls") or []:
                if not isinstance(tool_delta, dict):
                    continue
                index = int(tool_delta.get("index", 0))
                current = tool_calls.setdefault(index, {
                    "id": "", "type": "function",
                    "function": {"name": "", "arguments": ""},
                })
                if tool_delta.get("id"):
                    current["id"] = tool_delta["id"]
                function = tool_delta.get("function") or {}
                name = function.get("name")
                arguments = function.get("arguments")
                if isinstance(name, str) and name:
                    current["function"]["name"] += name
                if isinstance(arguments, str) and arguments:
                    current["function"]["arguments"] += arguments
                if name or arguments:
                    on_delta({
                        "type": "tool_call",
                        "index": index,
                        "name": current["function"]["name"],
                        "arguments": arguments if isinstance(arguments, str) else "",
                    })
    finally:
        response.close()

    message: dict[str, Any] = {"content": "".join(content)}
    if tool_calls:
        message["tool_calls"] = [tool_calls[index] for index in sorted(tool_calls)]
    return {
        "choices": [{"message": message, "finish_reason": finish_reason}],
        "usage": usage,
    }


def _raise_if_cancelled(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise GatewayCancelled("Generation cancelled by the caller")


@contextmanager
def _cancel_response_on_event(response, cancel_event):
    if cancel_event is None:
        yield
        return

    finished = threading.Event()

    def close_on_cancel() -> None:
        while not finished.wait(0.05):
            if cancel_event.is_set():
                response.close()
                return

    watcher = threading.Thread(target=close_on_cancel, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        finished.set()
        watcher.join(timeout=0.2)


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
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        raw={"finish_reason": finish_reason, "latency_ms": elapsed_ms},
    )
