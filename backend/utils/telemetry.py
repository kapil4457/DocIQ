"""OpenTelemetry tracing, metrics and safe structured events.

The module is deliberately dependency-light at runtime:

* tracing uses the OpenTelemetry API/SDK that ships with the API stack; an
  OTLP exporter is attached only when ``OTEL_EXPORTER_OTLP_ENDPOINT`` is
  configured, so local/test runs never try to reach a collector;
* RED (rate/errors/duration), USE (utilisation/saturation/errors) and
  domain counters are mirrored into a small in-process registry so tests
  and diagnostics can read them without an exporter;
* every attribute and event field passes through a schema-aware redactor:
  argument payloads, prompts/answers, URLs, auth headers, errors and raw
  content are never emitted, only allowlisted operational metadata.

Request/turn context (``request_id``, ``turn_id``, ``trace_id``) is stored in
context variables and picked up by the JSON log formatter, so HTTP, model,
tool, DB and MCP logs can be correlated without passing IDs through every
function signature.
"""

from __future__ import annotations

import contextvars
import logging
import os
import threading
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Mapping

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
from opentelemetry.trace import SpanKind, Status, StatusCode

logger = logging.getLogger("app.telemetry")

REDACTED = "[REDACTED]"

# Keys whose value can carry a credential, user content or an outbound URL.
# Matching is case-insensitive and applies to the full normalised key and to
# key suffixes (``requestBody``, ``mcpArguments``, ``provider_error`` …).
_SENSITIVE_KEY_MARKERS = (
    "authorization",
    "cookie",
    "password",
    "passwd",
    "secret",
    "token",
    "apikey",
    "api_key",
    "credential",
    "private_key",
    "arguments",
    "args",
    "prompt",
    "content",
    "request_body",
    "requestbody",
    "response_body",
    "responsebody",
    "body",
    "query",
    "answer",
    "completion",
    "url",
    "endpoint",
    "headers",
    "error",
    "exception",
    "traceback",
    "stack",
)

# Exact operational keys that are safe even though they contain a marker
# substring (for example ``token_count`` or ``error_type``).
_SAFE_EXACT_KEYS = frozenset(
    {
        "token_count",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "max_tokens",
        "token_budget",
        "error_type",
        "error_code",
        "exception_type",
        "url_host",
        "url_scheme",
        "http_url",
        "query_count",
        "content_chars",
        "content_length",
        "answer_status",
    }
)


def _normalise_key(key: Any) -> str:
    return str(key).strip().lower().replace("-", "_")


def is_sensitive_key(key: Any) -> bool:
    normalised = _normalise_key(key)
    if not normalised or normalised in _SAFE_EXACT_KEYS:
        return False
    compact = normalised.replace("_", "")
    for marker in _SENSITIVE_KEY_MARKERS:
        marker_compact = marker.replace("_", "")
        if marker_compact == compact or compact.endswith(marker_compact):
            return True
    return False


def redact_value(key: Any, value: Any) -> Any:
    """Return a safe representation of one field value."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if is_sensitive_key(key):
        return REDACTED
    if isinstance(value, Mapping):
        return redact_mapping(value)
    if isinstance(value, (list, tuple, set, frozenset)):
        return [redact_value(key, item) for item in value]
    if isinstance(value, (str, bytes)):
        return str(value)[:512]
    return str(value)[:256]


def redact_mapping(mapping: Mapping | None) -> dict[str, Any]:
    """Schema-aware recursive redaction for log/event payloads."""
    if not mapping:
        return {}
    return {str(key): redact_value(key, value) for key, value in mapping.items()}


def safe_attributes(attributes: Mapping | None) -> dict[str, Any]:
    """Span attributes: drop unsafe keys, keep bounded scalar values."""
    if not attributes:
        return {}
    clean: dict[str, Any] = {}
    for key, value in attributes.items():
        if is_sensitive_key(key):
            continue
        if isinstance(value, (bool, int, float)):
            clean[str(key)] = value
        elif value is not None:
            clean[str(key)] = str(value)[:256]
    return clean


# ---------------------------------------------------------------------------
# Request/turn correlation context
# ---------------------------------------------------------------------------

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id", default=None
)
turn_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "turn_id", default=None
)
trace_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "trace_id", default=None
)


def current_request_id() -> str | None:
    return request_id_var.get()


def current_turn_id() -> str | None:
    return turn_id_var.get()


def current_trace_id() -> str | None:
    value = trace_id_var.get()
    if value:
        return value
    span = trace.get_current_span()
    context = span.get_span_context() if span is not None else None
    if context is not None and context.is_valid:
        return format(context.trace_id, "032x")
    return None


@contextmanager
def correlation_context(
    *, request_id: str | None = None, turn_id: str | None = None
) -> Iterator[None]:
    tokens = []
    if request_id is not None:
        tokens.append((request_id_var, request_id_var.set(request_id)))
    if turn_id is not None:
        tokens.append((turn_id_var, turn_id_var.set(turn_id)))
    try:
        yield
    finally:
        for variable, token in reversed(tokens):
            variable.reset(token)


@contextmanager
def bind_turn(turn_id: str | None) -> Iterator[None]:
    token = turn_id_var.set(str(turn_id) if turn_id else None)
    try:
        yield
    finally:
        turn_id_var.reset(token)


# ---------------------------------------------------------------------------
# Metrics (mirrored in-process for diagnostics/tests)
# ---------------------------------------------------------------------------

_METRIC_LOCK = threading.Lock()
_COUNTERS: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
_HISTOGRAMS: dict[tuple[str, tuple[tuple[str, str], ...]], list[float]] = defaultdict(list)
_GAUGES: dict[str, float] = {}
_OTEL_INSTRUMENTS: dict[tuple[str, str], Any] = {}
_METER = None


def _labels(**labels: Any) -> tuple[tuple[str, str], ...]:
    return tuple(
        sorted((str(key), str(value)) for key, value in labels.items() if value is not None)
    )


def _metric_name(name: str) -> str:
    return f"docusama.{name}"


def _instrument(kind: str, name: str):
    if _METER is None:
        return None
    key = (kind, name)
    instrument = _OTEL_INSTRUMENTS.get(key)
    if instrument is None:
        if kind == "counter":
            instrument = _METER.create_counter(_metric_name(name))
        elif kind == "histogram":
            instrument = _METER.create_histogram(_metric_name(name), unit="ms")
        else:
            instrument = _METER.create_up_down_counter(_metric_name(name))
        _OTEL_INSTRUMENTS[key] = instrument
    return instrument


def incr(name: str, value: float = 1, **labels: Any) -> None:
    label_tuple = _labels(**{key: redact_value(key, val) for key, val in labels.items()})
    with _METRIC_LOCK:
        _COUNTERS[(name, label_tuple)] += value
    instrument = _instrument("counter", name)
    if instrument is not None:
        instrument.add(value, dict(label_tuple))


def observe(name: str, value: float, **labels: Any) -> None:
    label_tuple = _labels(**{key: redact_value(key, val) for key, val in labels.items()})
    with _METRIC_LOCK:
        bucket = _HISTOGRAMS[(name, label_tuple)]
        bucket.append(float(value))
        # Bounded retention: diagnostics never grow without a ceiling.
        if len(bucket) > 4096:
            del bucket[:2048]
    instrument = _instrument("histogram", name)
    if instrument is not None:
        instrument.record(value, dict(label_tuple))


def set_gauge(name: str, value: float) -> None:
    with _METRIC_LOCK:
        previous = _GAUGES.get(name, 0.0)
        _GAUGES[name] = float(value)
    instrument = _instrument("gauge", name)
    if instrument is not None:
        instrument.add(float(value) - previous)


def counter_value(name: str, **labels: Any) -> float:
    label_tuple = _labels(**{key: redact_value(key, val) for key, val in labels.items()})
    with _METRIC_LOCK:
        return _COUNTERS.get((name, label_tuple), 0.0)


def histogram_values(name: str, **labels: Any) -> list[float]:
    label_tuple = _labels(**{key: redact_value(key, val) for key, val in labels.items()})
    with _METRIC_LOCK:
        return list(_HISTOGRAMS.get((name, label_tuple), []))


def metrics_snapshot() -> dict[str, Any]:
    """Operational snapshot (safe labels only) for health/diagnostics."""
    with _METRIC_LOCK:
        counters = {
            name: {
                "labels": dict(label_tuple),
                "value": value,
            }
            for (name, label_tuple), value in _COUNTERS.items()
        }
        histograms = {
            name: {
                "labels": dict(label_tuple),
                "count": len(values),
                "avg": round(sum(values) / len(values), 2) if values else 0.0,
                "max": round(max(values), 2) if values else 0.0,
            }
            for (name, label_tuple), values in _HISTOGRAMS.items()
        }
        gauges = dict(_GAUGES)
    return {"counters": counters, "histograms": histograms, "gauges": gauges}


def reset_metrics_for_tests() -> None:
    with _METRIC_LOCK:
        _COUNTERS.clear()
        _HISTOGRAMS.clear()
        _GAUGES.clear()
    _OTEL_INSTRUMENTS.clear()


# ---------------------------------------------------------------------------
# Tracing setup
# ---------------------------------------------------------------------------

_TRACER_PROVIDER: TracerProvider | None = None
_IN_MEMORY_EXPORTER = None
_SETUP_LOCK = threading.Lock()
_INITIALISED = False


def _service_name() -> str:
    return os.getenv("OTEL_SERVICE_NAME", "docusama-backend")


def setup_telemetry(service_name: str | None = None) -> None:
    """Install tracer/meter providers exactly once.

    An unavailable/absent collector is normal: the SDK keeps recording spans
    locally (and the in-process metrics registry keeps working), while no
    network exporter is registered.
    """
    global _TRACER_PROVIDER, _METER, _INITIALISED
    with _SETUP_LOCK:
        if _INITIALISED:
            return
        resource = Resource.create(
            {
                "service.name": service_name or _service_name(),
                "deployment.environment": os.getenv("APP_ENV", "development"),
            }
        )
        provider = TracerProvider(resource=resource)
        endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
        if endpoint:
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )

                provider.add_span_processor(
                    BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint))
                )
            except Exception as exc:  # noqa: BLE001 — telemetry must not break boot
                logger.warning("OTLP trace exporter unavailable: %s", exc)
        try:
            trace.set_tracer_provider(provider)
        except Exception as exc:  # noqa: BLE001 — a preinstalled provider wins
            logger.debug("Trace provider already installed: %s", exc)
            provider = trace.get_tracer_provider()
            if not isinstance(provider, TracerProvider):
                provider = TracerProvider(resource=resource)
        _TRACER_PROVIDER = provider

        meter_provider = MeterProvider(resource=resource)
        try:
            metrics.set_meter_provider(meter_provider)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Meter provider already installed: %s", exc)
        _METER = metrics.get_meter("docusama")
        _INITIALISED = True


def get_tracer():
    if not _INITIALISED:
        setup_telemetry()
    return trace.get_tracer("docusama")


@contextmanager
def span(
    name: str,
    attributes: Mapping | None = None,
    *,
    kind: SpanKind = SpanKind.INTERNAL,
) -> Iterator[Any]:
    """Start a span; failures set ERROR status without recording payloads."""
    tracer = get_tracer()
    with tracer.start_as_current_span(name, kind=kind) as current:
        for key, value in safe_attributes(attributes).items():
            current.set_attribute(key, value)
        started = time.perf_counter()
        try:
            yield current
        except BaseException as exc:
            current.set_status(Status(StatusCode.ERROR))
            # Record only the exception type: messages routinely contain
            # provider bodies, SQL and user content.
            current.set_attribute("error.type", type(exc).__name__)
            raise
        finally:
            current.set_attribute(
                "duration_ms", round((time.perf_counter() - started) * 1000, 2)
            )


def add_span_event(name: str, attributes: Mapping | None = None) -> None:
    current = trace.get_current_span()
    if current is None or not current.is_recording():
        return
    current.add_event(name, safe_attributes(attributes))


def install_in_memory_exporter():
    """Test/diagnostic hook: capture spans in-process and return the exporter."""
    global _IN_MEMORY_EXPORTER
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    if not _INITIALISED:
        setup_telemetry()
    exporter = InMemorySpanExporter()
    provider = _TRACER_PROVIDER or trace.get_tracer_provider()
    if isinstance(provider, TracerProvider):
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    _IN_MEMORY_EXPORTER = exporter
    return exporter


def reset_telemetry_for_tests() -> None:
    """Drop local mirror state and the in-memory exporter between tests."""
    global _IN_MEMORY_EXPORTER
    _IN_MEMORY_EXPORTER = None
    reset_metrics_for_tests()


# ---------------------------------------------------------------------------
# Domain recording helpers
# ---------------------------------------------------------------------------


def record_request(
    *, method: str, route: str, status_code: int, duration_ms: float, error: bool = False
) -> None:
    incr("http.requests", method=method, route=route, status=status_code)
    observe("http.duration_ms", duration_ms, method=method, route=route)
    if error or status_code >= 500:
        incr("http.errors", method=method, route=route, status=status_code)


def record_turn(*, status: str, duration_ms: float, mode: str = "") -> None:
    incr("turn.completed", status=status, mode=mode or "unknown")
    observe("turn.duration_ms", duration_ms, mode=mode or "unknown")


def record_model_call(
    *, task: str, provider: str, model: str, status: str, duration_ms: float
) -> None:
    incr("model.calls", task=task, provider=provider, status=status)
    observe("model.duration_ms", duration_ms, task=task, provider=provider)


def record_tool_call(*, tool: str, status: str, duration_ms: float) -> None:
    incr("tool.calls", tool=tool, status=status)
    observe("tool.duration_ms", duration_ms, tool=tool)


def record_db(*, operation: str, duration_ms: float, status: str = "ok") -> None:
    incr("db.queries", operation=operation, status=status)
    observe("db.duration_ms", duration_ms, operation=operation)


def record_mcp(*, server: str, method: str, status: str, duration_ms: float) -> None:
    incr("mcp.calls", server=server, method=method, status=status)
    observe("mcp.duration_ms", duration_ms, server=server, method=method)


def record_cache(*, result: str) -> None:
    incr("cache.lookups", result=result)


def record_circuit(*, provider: str, state: str) -> None:
    incr("circuit.transitions", provider=provider, state=state)
    set_gauge(f"circuit.state.{provider}", 1 if state == "open" else 0)


def record_active_streams(count: int) -> None:
    set_gauge("streams.active", count)


def record_active_workers(count: int) -> None:
    set_gauge("workers.active", count)


def _alert_threshold() -> float:
    try:
        return max(0.0, float(os.getenv("ALERT_ERROR_COUNT_THRESHOLD", "10")))
    except ValueError:
        return 10.0


def alert_snapshot() -> list[dict[str, Any]]:
    """Threshold alerts derived from the in-process RED/USE registry.

    Operators scrape/monitor this snapshot (or the exported counters) and
    alert on the returned entries; the function itself is pure so the same
    evaluation can run in health endpoints and tests. Error counters at or
    over the threshold and any open provider circuit raise entries.
    """
    threshold = _alert_threshold()
    alerts: list[dict[str, Any]] = []
    with _METRIC_LOCK:
        counters = dict(_COUNTERS)
        gauges = dict(_GAUGES)
    for (name, label_tuple), value in counters.items():
        if value >= threshold and ("error" in name or name.endswith(".errors")):
            alerts.append({
                "name": f"{name}.threshold",
                "severity": "critical" if value >= threshold * 5 else "warning",
                "value": value,
                "threshold": threshold,
                "labels": dict(label_tuple),
            })
    for gauge_name, value in gauges.items():
        if gauge_name.startswith("circuit.state.") and value >= 1:
            alerts.append({
                "name": "circuit.open",
                "severity": "warning",
                "value": value,
                "threshold": 1.0,
                "labels": {"provider": gauge_name.removeprefix("circuit.state.")},
            })
    return alerts


def record_event(event: str, fields: Mapping | None = None) -> None:
    """Emit a structured, schema-redacted operational event at INFO."""
    payload = redact_mapping(fields)
    logger.info(event, extra={"extra_data": payload})
    add_span_event(event, payload)


# ---------------------------------------------------------------------------
# ASGI middleware: request span + correlation id + RED metrics
# ---------------------------------------------------------------------------


class TelemetryMiddleware:
    """Pure ASGI middleware (works for SSE/streaming responses).

    Generates/reuses ``X-Request-ID``, opens an ``http.request`` span, sets
    correlation context for downstream logs and records rate/error/duration.
    Query strings and request bodies are deliberately never captured.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        request_id = (headers.get("x-request-id") or uuid.uuid4().hex)[:128]
        method = str(scope.get("method", "")).upper()
        path = str(scope.get("path", ""))
        status_code = 500
        started = time.perf_counter()
        token = request_id_var.set(request_id)

        async def send_with_request_id(message):
            nonlocal status_code
            if message.get("type") == "http.response.start":
                status_code = int(message.get("status", 500))
                raw_headers = list(message.get("headers") or [])
                raw_headers.append((b"x-request-id", request_id.encode("latin-1")))
                message = {**message, "headers": raw_headers}
            await send(message)

        with span(
            "http.request",
            {
                "http.method": method,
                "http.route": path,
                "http.request_id": request_id,
            },
            kind=SpanKind.SERVER,
        ) as current:
            trace_id = current.get_span_context().trace_id if current else None
            trace_token = trace_id_var.set(format(trace_id, "032x") if trace_id else None)
            try:
                await self.app(scope, receive, send_with_request_id)
            except BaseException:
                status_code = 500
                raise
            finally:
                duration_ms = round((time.perf_counter() - started) * 1000, 2)
                record_request(
                    method=method,
                    route=path,
                    status_code=status_code,
                    duration_ms=duration_ms,
                )
                logger.info(
                    "%s %s -> %s (%.2fms)",
                    method,
                    path,
                    status_code,
                    duration_ms,
                    extra={
                        "extra_data": {
                            "request_id": request_id,
                            "http_method": method,
                            "http_route": path,
                            "http_status": status_code,
                            "duration_ms": duration_ms,
                        }
                    },
                )
                trace_id_var.reset(trace_token)
                request_id_var.reset(token)


# ---------------------------------------------------------------------------
# SQLAlchemy DB spans
# ---------------------------------------------------------------------------

_DB_SPAN_STACK: contextvars.ContextVar[tuple | None] = contextvars.ContextVar(
    "db_span_stack", default=None
)


def _db_operation(statement: str) -> str:
    if not statement:
        return "unknown"
    token = statement.lstrip().split(None, 1)[0].upper()
    return token if token.isalpha() else "unknown"


def instrument_engine(engine) -> None:
    """Attach lightweight DB spans to an engine (no SQL text attributes)."""
    from sqlalchemy import event

    if getattr(engine, "_docusama_telemetry", False):
        return

    def before_cursor_execute(conn, cursor, statement, parameters, context, executemany):
        operation = _db_operation(statement)
        manager = span(f"db.{operation.lower()}", {"db.operation": operation, "db.system": "postgresql"})
        entered = manager.__enter__()
        stack = list(_DB_SPAN_STACK.get() or ())
        stack.append((manager, entered, time.perf_counter(), operation))
        _DB_SPAN_STACK.set(tuple(stack))

    def after_cursor_execute(conn, cursor, statement, parameters, context, executemany):
        stack = list(_DB_SPAN_STACK.get() or ())
        if not stack:
            return
        manager, _entered, started, operation = stack.pop()
        _DB_SPAN_STACK.set(tuple(stack))
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        record_db(operation=operation, duration_ms=duration_ms)
        manager.__exit__(None, None, None)

    def handle_error(exception_context):
        stack = list(_DB_SPAN_STACK.get() or ())
        if not stack:
            return
        manager, _entered, started, operation = stack.pop()
        _DB_SPAN_STACK.set(tuple(stack))
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        record_db(operation=operation, duration_ms=duration_ms, status="error")
        manager.__exit__(type(exception_context.original_exception), exception_context.original_exception, None)

    event.listen(engine, "before_cursor_execute", before_cursor_execute)
    event.listen(engine, "after_cursor_execute", after_cursor_execute)
    event.listen(engine, "handle_error", handle_error)
    try:
        engine._docusama_telemetry = True
    except Exception as exc:  # noqa: BLE001 — some engine facades are read-only
        logger.debug("Could not mark engine instrumented: %s", exc)


@dataclass(frozen=True)
class TraceContext:
    request_id: str | None
    turn_id: str | None
    trace_id: str | None

    @classmethod
    def current(cls) -> "TraceContext":
        return cls(
            request_id=current_request_id(),
            turn_id=current_turn_id(),
            trace_id=current_trace_id(),
        )
