"""Gateway resilience: typed retries, circuit breakers and bulkheads.

Policy (industry standard for LLM gateways):
- Failures are CLASSIFIED. Transient failures (429/timeout/5xx/transport)
  retry on the SAME candidate with jittered exponential backoff, bounded by
  RAG_GATEWAY_MAX_RETRIES and the turn deadline. Permanent failures
  (400/401/403/schema/configuration) are never retried on that candidate —
  the chain advances immediately so a different model/gateway still gets a
  chance.
- ``Retry-After`` from the provider is honored (capped by the deadline).
- A candidate that keeps failing is abandoned; the chain advances to the
  next model/provider from the database-configured chain.
- Per-provider circuit breakers open after repeated transient failures so a
  dead provider stops receiving traffic for a cooldown; a half-open probe
  tests recovery. Per-provider and process-wide bulkheads cap concurrent
  provider calls.
- All candidates exhausted → GatewayError with every attempt's reason.
  The orchestrator's existing degradation paths continue to work unchanged.

Env: RAG_GATEWAY_MAX_RETRIES (default 2 — per candidate), RAG_GATEWAY_RETRY_BASE_S
(default 0.5 — exponential base), RAG_GATEWAY_TOTAL_TIMEOUT (default 120s — one
deadline shared by attempts and fallback candidates),
RAG_GATEWAY_CIRCUIT_THRESHOLD (default 5 consecutive transient failures),
RAG_GATEWAY_CIRCUIT_COOLDOWN_S (default 30), RAG_GATEWAY_BULKHEAD_PER_PROVIDER
(default 8), RAG_GATEWAY_BULKHEAD_GLOBAL (default 32).
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager
from typing import Any, Callable

from services.ai.gateways.base import GatewayCancelled, GatewayError
from services.ai.gateway.selection import ModelChoice

logger = logging.getLogger("app.ai.gateway.resilience")


def max_retries() -> int:
    try:
        return max(0, int(os.getenv("RAG_GATEWAY_MAX_RETRIES", "2")))
    except ValueError:
        return 2


def retry_base_seconds() -> float:
    try:
        return max(0.0, float(os.getenv("RAG_GATEWAY_RETRY_BASE_S", "0.5")))
    except ValueError:
        return 0.5


def _circuit_threshold() -> int:
    try:
        return max(1, int(os.getenv("RAG_GATEWAY_CIRCUIT_THRESHOLD", "5")))
    except ValueError:
        return 5


def _circuit_cooldown_seconds() -> float:
    try:
        return max(0.0, float(os.getenv("RAG_GATEWAY_CIRCUIT_COOLDOWN_S", "30")))
    except ValueError:
        return 30.0


def _backoff_seconds(attempt: int, base: float, retry_after: float | None) -> float:
    """Exponential backoff with full jitter, honoring provider Retry-After.

    The provider's explicit hint is a floor (never retry sooner than it
    asked); jitter spreads synchronized retries from concurrent turns.
    """
    delay = max(0.0, base * (2 ** attempt))
    if retry_after is not None:
        delay = max(delay, max(0.0, float(retry_after)))
    if delay <= 0:
        return 0.0
    # Full jitter: uniform in [delay/2, delay] keeps the lower bound useful
    # while avoiding a thundering herd.
    return delay / 2 + random.random() * (delay / 2)


def classify_error(exc: BaseException) -> str:
    """'cancelled' | 'transient' | 'permanent' for one provider failure."""
    if isinstance(exc, GatewayCancelled):
        return "cancelled"
    if isinstance(exc, GatewayError):
        return "transient" if getattr(exc, "retryable", True) else "permanent"
    return "transient"


# --- circuit breakers ----------------------------------------------------------

class _Circuit:
    __slots__ = ("failures", "opened_at", "probing")

    def __init__(self) -> None:
        self.failures = 0
        self.opened_at: float | None = None
        self.probing = False


class _CircuitRegistry:
    """Process-wide per-provider breaker state (no cross-process state here —
    distributed limits are a separate infrastructure concern)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._circuits: dict[str, _Circuit] = {}

    def _circuit(self, key: str) -> _Circuit:
        circuit = self._circuits.get(key)
        if circuit is None:
            circuit = _Circuit()
            self._circuits[key] = circuit
        return circuit

    def allow(self, key: str) -> bool:
        """False when the breaker is open; a cooled-down breaker allows ONE
        half-open probe at a time."""
        now = time.monotonic()
        with self._lock:
            circuit = self._circuit(key)
            if circuit.opened_at is None:
                return True
            if now - circuit.opened_at < _circuit_cooldown_seconds():
                return False
            if circuit.probing:
                return False
            circuit.probing = True
            return True

    def record_success(self, key: str) -> None:
        with self._lock:
            circuit = self._circuit(key)
            circuit.failures = 0
            circuit.opened_at = None
            circuit.probing = False

    def record_failure(self, key: str) -> None:
        with self._lock:
            circuit = self._circuit(key)
            circuit.probing = False
            circuit.failures += 1
            if circuit.failures >= _circuit_threshold():
                circuit.opened_at = time.monotonic()
                circuit.failures = 0

    def state(self, key: str) -> str:
        with self._lock:
            circuit = self._circuit(key)
            if circuit.opened_at is None:
                return "closed"
            if time.monotonic() - circuit.opened_at < _circuit_cooldown_seconds():
                return "open"
            return "half_open"

    def reset(self) -> None:
        with self._lock:
            self._circuits.clear()


_CIRCUITS = _CircuitRegistry()


def reset_circuit_breakers() -> None:
    """Test/ops hook: forget every breaker and bulkhead."""
    _CIRCUITS.reset()
    global _bulkheads, _global_bulkhead
    with _BULKHEAD_LOCK:
        _bulkheads = {}
        _global_bulkhead = None


def circuit_state(provider: str) -> str:
    return _CIRCUITS.state(provider)


# --- bulkheads ----------------------------------------------------------------

_BULKHEAD_LOCK = threading.Lock()
_bulkheads: dict[str, threading.BoundedSemaphore] = {}
_global_bulkhead: threading.BoundedSemaphore | None = None


def _bulkhead_limits() -> tuple[int, int]:
    try:
        per_provider = max(1, int(os.getenv("RAG_GATEWAY_BULKHEAD_PER_PROVIDER", "8")))
    except ValueError:
        per_provider = 8
    try:
        global_limit = max(1, int(os.getenv("RAG_GATEWAY_BULKHEAD_GLOBAL", "32")))
    except ValueError:
        global_limit = 32
    return per_provider, global_limit


def _bulkhead_for(provider: str) -> tuple[threading.BoundedSemaphore, threading.BoundedSemaphore]:
    global _global_bulkhead
    per_provider, global_limit = _bulkhead_limits()
    with _BULKHEAD_LOCK:
        if _global_bulkhead is None:
            _global_bulkhead = threading.BoundedSemaphore(global_limit)
        provider_lane = _bulkheads.get(provider)
        if provider_lane is None:
            provider_lane = threading.BoundedSemaphore(per_provider)
            _bulkheads[provider] = provider_lane
        return provider_lane, _global_bulkhead


@contextmanager
def _bulkhead(provider: str, timeout: float):
    """Hold one provider slot + one global slot for a single call."""
    provider_lane, global_lane = _bulkhead_for(provider)
    deadline = time.monotonic() + max(0.0, timeout)
    acquired_provider = provider_lane.acquire(timeout=max(0.0, deadline - time.monotonic()))
    if not acquired_provider:
        raise GatewayError(
            f"Provider bulkhead saturated for {provider!r}",
            retryable=True,
        )
    acquired_global = False
    try:
        acquired_global = global_lane.acquire(
            timeout=max(0.0, deadline - time.monotonic())
        )
        if not acquired_global:
            raise GatewayError(
                "Global provider bulkhead saturated", retryable=True
            )
        yield
    finally:
        if acquired_global:
            global_lane.release()
        provider_lane.release()


def _provider_of(choice) -> str:
    if isinstance(choice, dict):
        return str(choice.get("gateway") or choice.get("provider") or "primary")
    return str(getattr(choice, "provider", "") or "primary")


def _model_of(choice) -> str:
    return choice["model"] if isinstance(choice, dict) else choice.model


def _label_of(choice) -> str:
    return f"{_provider_of(choice)}/{_model_of(choice)}"


def _record_circuit(provider: str) -> None:
    try:
        from utils.telemetry import record_circuit

        record_circuit(provider=provider, state=circuit_state(provider))
    except Exception:  # noqa: BLE001 — telemetry never breaks a model call
        pass


def _record_model_call(task: str, provider: str, model: str, status: str, started: float) -> None:
    try:
        from utils.telemetry import record_model_call

        record_model_call(
            task=task,
            provider=provider,
            model=model,
            status=status,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )
    except Exception:  # noqa: BLE001 — telemetry never breaks a model call
        pass


def complete_with_resilience(
    *,
    task: str,
    build_gateway: Callable[[object], object],   # candidate (dict|ModelChoice|provider) -> BaseGateway
    complete_call: Callable[[object, str], object],  # (candidate, model) -> GenerationResult
    on_fallback: Callable[[str, str], None] | None = None,  # (from, to) for audit
    chain: Sequence[ModelChoice | dict[str, Any]] | None = None,
    retries_override: int | None = None,      # per-task retry budget (e.g. light: 0)
    deadline: float | None = None,            # absolute time.monotonic() deadline
) -> object:
    """Run one model call across the task's candidate chain with retries.

    `complete_call` receives (gateway, model) and must raise GatewayError on
    failure. Retries happen within a candidate; failures advance the chain.
    """
    attempts: list[str] = []
    chain = chain or ()
    if not chain:
        raise GatewayError(f"No database-configured model candidates for task {task!r}")
    retries = retries_override if retries_override is not None else max_retries()
    base = retry_base_seconds()

    for index, choice in enumerate(chain):
        if deadline is not None and time.monotonic() >= deadline:
            attempts.append("total gateway deadline exceeded")
            break
        provider = _provider_of(choice)
        if not _CIRCUITS.allow(provider):
            _record_circuit(provider)
            attempts.append(f"{_label_of(choice)}: circuit open")
            continue
        try:
            build_gateway(choice)
        except GatewayCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 — gateway unavailable → next candidate
            _CIRCUITS.record_failure(provider)
            _record_circuit(provider)
            attempts.append(f"{_label_of(choice)}: gateway unavailable ({exc})")
            continue
        model = _model_of(choice)
        for attempt in range(retries + 1):
            if deadline is not None and time.monotonic() >= deadline:
                attempts.append(f"{_label_of(choice)}: total gateway deadline exceeded")
                break
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            call_started = time.perf_counter()
            try:
                with _bulkhead(provider, remaining if remaining is not None else 5.0):
                    result = complete_call(choice, model)
                _CIRCUITS.record_success(provider)
                _record_circuit(provider)
                _record_model_call(task, provider, model, "success", call_started)
                return result
            except GatewayCancelled:
                # The caller went away — not a provider failure. Never let
                # user cancellation open a provider's circuit.
                _record_model_call(task, provider, model, "cancelled", call_started)
                raise
            except GatewayError as exc:
                kind = classify_error(exc)
                _record_model_call(task, provider, model, kind, call_started)
                attempts.append(f"{_label_of(choice)}: {exc}")
                if kind == "permanent":
                    # The same candidate cannot recover from a caller/schema
                    # error; advance the chain without burning retries.
                    _CIRCUITS.record_success(provider)  # provider is alive
                    _record_circuit(provider)
                    break
                _CIRCUITS.record_failure(provider)
                _record_circuit(provider)
                if attempt < retries:
                    delay = _backoff_seconds(
                        attempt,
                        base,
                        getattr(exc, "retry_after", None),
                    )
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            attempts.append("total gateway deadline exceeded")
                            break
                        delay = min(delay, remaining)
                    if delay > 0:
                        time.sleep(delay)
                elif on_fallback is not None:
                    nxt = _label_of(chain[index + 1]) if index + 1 < len(chain) else "<exhausted>"
                    on_fallback(_label_of(choice), nxt)

    raise GatewayError(
        f"All model candidates failed for task {task!r}: " + " | ".join(attempts),
        # The aggregate error is terminal for this call: callers decide on
        # their own degradation path, they must not retry the whole chain.
        retryable=False,
    )
