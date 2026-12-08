"""Turn telemetry harness for RAG characterization baselines.

Instrumentation ONLY — this module never imports production code paths beyond
the gateway seam types, and nothing in production imports it. It exists so
characterization runs can record, per RAG turn:

  - provider attempts (completions AND embeddings) with task/model/provider,
    status (success | error:<Type> | cancelled) and token counts,
  - DB sessions opened,
  - MCP clients opened/closed,
  - wall time per stage.

Design notes:

  * ``TurnTelemetry`` is a thread-safe recorder (the RAG stack runs daemon
    threads per stream), with a ``stage()`` context manager that mirrors the
    audited stage taxonomy (router, agent.iteration.N, embed.cache_probe,
    mcp.discovery, answer.synthesis, ...).
  * ``RecordingGateway`` wraps ANY BaseGateway-compatible object (the real
    PolicyGateway in live mode, a ``ScriptedGateway`` in DB-free baselines)
    without touching production code.
  * ``EmbeddingRecorder`` wraps any embed callable (embed_query /
    embed_batch shapes).
  * ``save_baseline`` / ``load_baseline`` / ``compare_traces`` make the
    baseline corpus reproducible: two runs of the same scenario must produce
    identical traces modulo latency fields.

The baseline corpus reproducibility requirement is verified by
``tests/characterization/test_baseline_scenarios.py``.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable

from services.ai.gateways.base import GatewayCancelled, GenerationResult

TRACE_SCHEMA = "characterization.turntrace/1"
# Fields that differ between two healthy runs of the same scenario.
NON_DETERMINISTIC_FIELDS = frozenset({"latency_ms", "wall_time_ms", "generated_at"})


@dataclass(frozen=True)
class ProviderAttempt:
    """One provider round-trip (completion or embedding), recorded as it
    happens — the unit the audit counts provider-attempt amplification in."""

    stage: str
    kind: str  # "completion" | "embedding"
    task: str | None = None
    model: str | None = None
    provider: str = ""
    status: str = "success"  # "success" | "error:<Type>" | "cancelled"
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    texts: int = 0  # embeddings: how many input texts this call carried
    tools_offered: int = 0
    tool_calls: int = 0
    latency_ms: float = 0.0
    # Bounded, sanitized note (never arguments/credentials/content).
    detail: str = ""


@dataclass(frozen=True)
class StageTrace:
    name: str
    latency_ms: float
    attempts: tuple[ProviderAttempt, ...] = ()
    db_sessions_opened: int = 0
    mcp_clients_opened: int = 0
    mcp_clients_closed: int = 0


@dataclass(frozen=True)
class TurnTrace:
    """Snapshot of one characterized turn."""

    scenario: str
    wall_time_ms: float
    stages: tuple[StageTrace, ...] = ()
    totals: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": TRACE_SCHEMA,
            "scenario": self.scenario,
            "wall_time_ms": self.wall_time_ms,
            "stages": [
                {
                    "name": s.name,
                    "latency_ms": s.latency_ms,
                    "db_sessions_opened": s.db_sessions_opened,
                    "mcp_clients_opened": s.mcp_clients_opened,
                    "mcp_clients_closed": s.mcp_clients_closed,
                    "attempts": [attempt_dict(a) for a in s.attempts],
                }
                for s in self.stages
            ],
            "totals": dict(self.totals),
        }


def attempt_dict(attempt: ProviderAttempt) -> dict[str, Any]:
    return {
        "stage": attempt.stage,
        "kind": attempt.kind,
        "task": attempt.task,
        "model": attempt.model,
        "provider": attempt.provider,
        "status": attempt.status,
        "prompt_tokens": attempt.prompt_tokens,
        "completion_tokens": attempt.completion_tokens,
        "texts": attempt.texts,
        "tools_offered": attempt.tools_offered,
        "tool_calls": attempt.tool_calls,
        "latency_ms": attempt.latency_ms,
        "detail": attempt.detail,
    }


class TurnTelemetry:
    """Thread-safe per-turn recorder.

    Attempts and resource counters recorded while a ``stage()`` context is
    active are attached to that stage; records outside any stage land in an
    implicit ``"(unscoped)"`` stage so nothing is silently lost.
    """

    def __init__(self, scenario: str) -> None:
        self.scenario = scenario
        self._t0 = time.perf_counter()
        self._lock = threading.RLock()
        self._stages: list[dict[str, Any]] = []
        self._stage_stack: list[dict[str, Any]] = []
        self._unscoped: dict[str, Any] | None = None

    # -- stage management ------------------------------------------------------

    @contextmanager
    def stage(self, name: str):
        entry: dict[str, Any] = {
            "name": name,
            "started": time.perf_counter(),
            "attempts": [],
            "db_sessions_opened": 0,
            "mcp_clients_opened": 0,
            "mcp_clients_closed": 0,
        }
        with self._lock:
            self._stage_stack.append(entry)
        try:
            yield entry
        finally:
            with self._lock:
                self._stage_stack.pop()
                entry["ended_ms"] = (time.perf_counter() - entry["started"]) * 1000.0
                self._stages.append(entry)

    @property
    def current_stage(self) -> str:
        with self._lock:
            if self._stage_stack:
                return self._stage_stack[-1]["name"]
        return "(unscoped)"

    def _current_entry(self) -> dict[str, Any] | None:
        with self._lock:
            return self._stage_stack[-1] if self._stage_stack else self._unscoped_or_create()

    def _unscoped_or_create(self) -> dict[str, Any]:
        with self._lock:
            if self._unscoped is None:
                self._unscoped = {
                    "name": "(unscoped)",
                    "started": time.perf_counter(),
                    "attempts": [],
                    "db_sessions_opened": 0,
                    "mcp_clients_opened": 0,
                    "mcp_clients_closed": 0,
                }
                self._stages.append(self._unscoped)
            return self._unscoped

    # -- recording -------------------------------------------------------------

    def record_attempt(self, attempt: ProviderAttempt) -> None:
        with self._lock:
            entry = self._current_entry()
            assert entry is not None
            entry["attempts"].append(attempt)

    def record_db_session_opened(self) -> None:
        with self._lock:
            entry = self._current_entry()
            if entry is not None:
                entry["db_sessions_opened"] += 1

    def record_mcp_client_opened(self) -> None:
        with self._lock:
            entry = self._current_entry()
            if entry is not None:
                entry["mcp_clients_opened"] += 1

    def record_mcp_client_closed(self) -> None:
        with self._lock:
            entry = self._current_entry()
            if entry is not None:
                entry["mcp_clients_closed"] += 1

    # -- snapshot --------------------------------------------------------------

    def snapshot(self) -> TurnTrace:
        with self._lock:
            stages = tuple(
                StageTrace(
                    name=entry["name"],
                    latency_ms=entry.get(
                        "ended_ms",
                        (time.perf_counter() - entry["started"]) * 1000.0,
                    ),
                    attempts=tuple(entry["attempts"]),
                    db_sessions_opened=entry["db_sessions_opened"],
                    mcp_clients_opened=entry["mcp_clients_opened"],
                    mcp_clients_closed=entry["mcp_clients_closed"],
                )
                for entry in self._stages
            )
            attempts = [a for entry in self._stages for a in entry["attempts"]]
            totals = {
                "provider_attempts": len(attempts),
                "completions": sum(
                    1 for a in attempts if a.kind == "completion" and a.status == "success"
                ),
                "embedding_calls": sum(1 for a in attempts if a.kind == "embedding"),
                "embedding_texts": sum(
                    a.texts for a in attempts if a.kind == "embedding"
                ),
                "failed_attempts": sum(1 for a in attempts if a.status.startswith("error:")),
                "cancelled_attempts": sum(1 for a in attempts if a.status == "cancelled"),
                "prompt_tokens": sum(
                    a.prompt_tokens or 0
                    for a in attempts
                    if a.kind == "completion" and a.status == "success"
                ),
                "completion_tokens": sum(
                    a.completion_tokens or 0
                    for a in attempts
                    if a.kind == "completion" and a.status == "success"
                ),
                "tool_calls": sum(a.tool_calls for a in attempts),
                "db_sessions_opened": sum(
                    entry["db_sessions_opened"] for entry in self._stages
                ),
                "mcp_clients_opened": sum(
                    entry["mcp_clients_opened"] for entry in self._stages
                ),
                "mcp_clients_closed": sum(
                    entry["mcp_clients_closed"] for entry in self._stages
                ),
            }
            return TurnTrace(
                scenario=self.scenario,
                wall_time_ms=(time.perf_counter() - self._t0) * 1000.0,
                stages=stages,
                totals=totals,
            )


class RecordingGateway:
    """Wraps any BaseGateway-compatible object and records every
    ``complete()`` call (success, provider error, cancellation) before
    delegating. In live mode the inner object is the real PolicyGateway; in
    scripted mode it is a ``ScriptedGateway``."""

    def __init__(self, inner: Any, telemetry: TurnTelemetry) -> None:
        self._inner = inner
        self._telemetry = telemetry
        self.provider_name = getattr(inner, "provider_name", "recorded")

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
        stage: str | None = None,
        **kwargs: Any,
    ) -> GenerationResult:
        started = time.perf_counter()
        stage_name = stage or self._telemetry.current_stage
        base = dict(
            stage=stage_name,
            kind="completion",
            task=task,
            tools_offered=len(tools or []),
        )
        try:
            result = self._inner.complete(
                system=system,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=timeout,
                model=model,
                tools=tools,
                tool_choice=tool_choice,
                task=task,
                on_delta=on_delta,
                cancel_event=cancel_event,
                **kwargs,
            )
        except GatewayCancelled as exc:
            self._telemetry.record_attempt(
                ProviderAttempt(
                    **base,
                    model=model,
                    provider=self.provider_name,
                    status="cancelled",
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    detail=str(exc)[:120],
                )
            )
            raise
        except BaseException as exc:  # reraised below — never swallowed
            self._telemetry.record_attempt(
                ProviderAttempt(
                    **base,
                    model=model,
                    provider=self.provider_name,
                    status=f"error:{type(exc).__name__}",
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    detail=str(exc)[:120],
                )
            )
            raise
        self._telemetry.record_attempt(
            ProviderAttempt(
                **base,
                model=result.model or model,
                provider=result.provider or self.provider_name,
                status="success",
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                tool_calls=len(result.tool_calls or []),
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
        )
        return result


class EmbeddingRecorder:
    """Wraps an embed callable (``embed_query(text)`` or
    ``embed_batch(texts)``) and records the call shape."""

    def __init__(self, fn: Callable[..., Any], telemetry: TurnTelemetry,
                 stage: str | None = None) -> None:
        self._fn = fn
        self._telemetry = telemetry
        self._stage = stage

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        texts = 0
        if args and isinstance(args[0], (list, tuple)):
            texts = len(args[0])
        elif args and isinstance(args[0], str):
            texts = 1
        stage_name = self._stage or self._telemetry.current_stage
        try:
            result = self._fn(*args, **kwargs)
        except BaseException as exc:  # reraised below — never swallowed
            self._telemetry.record_attempt(
                ProviderAttempt(
                    stage=stage_name,
                    kind="embedding",
                    texts=texts,
                    status=f"error:{type(exc).__name__}",
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    detail=str(exc)[:120],
                )
            )
            raise
        self._telemetry.record_attempt(
            ProviderAttempt(
                stage=stage_name,
                kind="embedding",
                texts=texts,
                status="success",
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
        )
        return result


class ScriptedGateway:
    """Deterministic gateway for DB-free baseline scenarios: pops one
    scripted outcome (a GenerationResult or an Exception instance) per
    complete() call. Raises when the script is exhausted."""

    provider_name = "scripted"

    def __init__(self, outcomes: list[GenerationResult | BaseException]) -> None:
        self._outcomes = list(outcomes)

    def complete(self, **kwargs: Any) -> GenerationResult:
        if not self._outcomes:
            raise RuntimeError("ScriptedGateway script exhausted")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


# --- baseline persistence ------------------------------------------------------


def save_baseline(trace: TurnTrace, path: str) -> None:
    """Write a reproducible JSON baseline for one scenario."""
    payload = trace.to_dict()
    payload["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")


def load_baseline(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _strip_nondeterministic(node: Any, key: str = "") -> Any:
    if isinstance(node, dict):
        return {
            k: _strip_nondeterministic(v, k)
            for k, v in node.items()
            if k not in NON_DETERMINISTIC_FIELDS
        }
    if isinstance(node, list):
        return [_strip_nondeterministic(item, key) for item in node]
    return node


def compare_traces(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Deep comparison ignoring latency/timestamp fields. Returns the list
    of differing paths (empty when the two runs are reproducible)."""
    left = _strip_nondeterministic(a)
    right = _strip_nondeterministic(b)
    diffs: list[str] = []

    def walk(x: Any, y: Any, path: str) -> None:
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(set(x) | set(y)):
                if key not in x or key not in y:
                    diffs.append(f"{path}.{key}: present only in one run")
                else:
                    walk(x[key], y[key], f"{path}.{key}")
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                diffs.append(f"{path}: length {len(x)} != {len(y)}")
            for i, (xi, yi) in enumerate(zip(x, y)):
                walk(xi, yi, f"{path}[{i}]")
        elif x != y:
            diffs.append(f"{path}: {x!r} != {y!r}")

    walk(left, right, "$")
    return diffs
