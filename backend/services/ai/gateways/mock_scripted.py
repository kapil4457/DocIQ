"""Scripted mock gateway for EVALUATION mock mode only.

Activated with AI_GATEWAY_PROVIDER=mock. Pops responses from a JSON script
file (MOCK_GATEWAY_FILE, default backend/.mock_gateway.json) written by the
evaluation runner. Each entry: {text?, tool_calls?: [{name, arguments}]}.

Deterministic and zero-cost: lets the evaluation pipeline exercise the REAL
orchestration code (guardrails, tool dispatch, termination) under known
model responses. Mock scores are never evidence of model quality — the
evaluation plan documents this explicitly."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Callable

import requests

from services.ai.gateways.base import (
    BaseGateway,
    GatewayCancelled,
    GatewayError,
    GenerationResult,
)
from services.ai.tokens import PromptBudget

logger = logging.getLogger("app.ai.gateways.mock_scripted")

_DEFAULT_SCRIPT = Path(__file__).resolve().parents[3] / ".mock_gateway.json"
VECTOR = [0.01] * 4096  # matches RAG_EMBEDDING_DIMENSIONS default


class MockScriptedGateway(BaseGateway):
    provider_name = "mock_scripted"

    def _script(self) -> list[dict]:
        path = os.getenv("MOCK_GATEWAY_FILE") or str(_DEFAULT_SCRIPT)
        p = Path(path)
        if not p.exists():
            raise GatewayError(
                f"Mock gateway script not found at {p} — the evaluation runner writes it "
                "(evaluation run <suite> --mode mock)"
            )
        try:
            return json.loads(p.read_text())
        except Exception as exc:
            raise GatewayError(f"Mock gateway script unreadable: {exc}") from exc

    def _pop(self) -> dict:
        path = os.getenv("MOCK_GATEWAY_FILE") or str(_DEFAULT_SCRIPT)
        p = Path(path)
        script = self._script()
        if not script:
            raise GatewayError(
                "Mock gateway script exhausted — add more scripted responses for this suite"
            )
        entry, rest = script[0], script[1:]
        tc0 = (entry.get("tool_calls") or [{}])[0]
        logger.info(
            "Mock gateway pop (%d left): tool=%s args=%r text=%r",
            len(rest),
            tc0.get("name"),
            str(tc0.get("arguments"))[:120],
            (entry.get("text") or "")[:80],
        )
        p.write_text(json.dumps(rest, indent=2))
        return entry

    def complete(self, *, system, messages, max_tokens, temperature, timeout, model,
                 tools=None, tool_choice=None,
                 task="generation",
                 on_delta: Callable[[dict[str, Any]], None] | None = None,
                 cancel_event=None,
                 response_schema: dict[str, Any] | None = None,
                 schema_name: str | None = None,
                 schema_strict: bool = False):
        if cancel_event is not None and cancel_event.is_set():
            raise GatewayCancelled("Generation cancelled by the caller")
        entry = self._pop()
        tool_calls = [
            {
                "id": f"mock_{i}",
                "type": "function",
                "function": {"name": tc["name"], "arguments": json.dumps(tc.get("arguments", {}))},
            }
            for i, tc in enumerate(entry.get("tool_calls") or [])
        ]
        text = entry.get("text") or ""
        # Structured scripts stay honest to the real adapter contract: the
        # scripted payload is parsed exactly once as JSON and surfaced via
        # GenerationResult.structured — a scripted non-JSON response fails
        # the same way a live one would.
        structured = None
        if response_schema is not None:
            payload = entry.get("structured")
            if payload is None:
                try:
                    payload = json.loads(text)
                except ValueError:
                    raise GatewayError(
                        "mock gateway: scripted structured response is not "
                        "valid JSON — the real adapter would reject it too"
                    ) from None
            if not isinstance(payload, dict):
                raise GatewayError(
                    "mock gateway: scripted structured response is not an object"
                )
            structured = payload
            if not text:
                text = json.dumps(payload)
        if on_delta is not None:
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayCancelled("Generation cancelled by the caller")
            if text:
                on_delta({"type": "text", "content": text})
            for index, tool_call in enumerate(tool_calls):
                if cancel_event is not None and cancel_event.is_set():
                    raise GatewayCancelled("Generation cancelled by the caller")
                function = tool_call["function"]
                on_delta({
                    "type": "tool_call",
                    "index": index,
                    "name": function["name"],
                    "arguments": function["arguments"],
                })
        return GenerationResult(
            text=text,
            model="mock_scripted",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            provider=self.provider_name,
            tool_calls=tool_calls or None,
            structured=structured,
            raw={"finish_reason": "stop", "latency_ms": 0},
        )

    def embed_query(self, text: str, model: str | None, timeout: float,
                    dimensions: int | None = None, cancel_event=None) -> list[float]:
        if cancel_event is not None and cancel_event.is_set():
            raise GatewayCancelled("Embedding cancelled by the caller")
        dim = dimensions or 4096
        return [0.01] * dim
