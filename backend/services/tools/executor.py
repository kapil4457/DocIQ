"""The deterministic execution boundary between the model and tool handlers.

Planning a batch is pure bookkeeping: strict parse, spec resolution,
schema validation, byte caps, quotas, read memoization and side-effect
deduplication all happen BEFORE any handler or network client runs. A call
that fails the boundary is rejected with a sanitized error the model can
act on — it can never execute by accident.

Execution policies:

  * independent ``parallel_safe`` read-only calls may run concurrently,
    but results are ALWAYS consumed in provider order;
  * successful read-only results are memoized per (tool, arguments) so an
    identical repeat replays instead of re-running;
  * side-effecting tools require an idempotency key. The key deduplicates
    retries (a replay returns the recorded outcome and never dispatches
    twice), and a dispatched call that times out is reported as
    non-retryable because its effect is unknown.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from services.tools.contracts import (
    ErrorType,
    ToolContractError,
    ToolError,
    ToolResult,
    ToolSpec,
    arguments_bytes,
    parse_tool_arguments,
)

# Dispositions a planned call can take.
EXECUTE = "execute"
DUPLICATE = "duplicate"
REJECTED = "rejected"
QUOTA_EXCEEDED = "quota_exceeded"

_MAX_CONCURRENT_WORKERS = 4
_MAX_IDEMPOTENCY_KEY_CHARS = 128
_LEDGER_TTL_SECONDS = 900.0
_LEDGER_MAX_ENTRIES = 1024
_LEDGER_RESULT_CHARS = 4000


def _record_tool(tool: str, status: str, started: float) -> None:
    try:
        from utils.telemetry import record_tool_call

        record_tool_call(
            tool=tool,
            status=status,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )
    except Exception:  # noqa: BLE001 — telemetry never breaks tool execution
        pass


class _tool_telemetry_span:
    """Tool span whose attributes are the tool name only (never arguments)."""

    def __init__(self, tool: str) -> None:
        self._tool = tool
        self._manager = None

    def __enter__(self):
        try:
            from utils.telemetry import span

            self._manager = span("tool.call", {"tool.name": self._tool})
            return self._manager.__enter__()
        except Exception:  # noqa: BLE001 — tracing is optional at runtime
            self._manager = None
            return None

    def __exit__(self, exc_type, exc, tb):
        if self._manager is not None:
            return self._manager.__exit__(exc_type, exc, tb)
        return False


class QuotaExceededError(Exception):
    """Raised when a call would exceed a per-response/per-turn/per-server
    execution quota. Nothing has executed for that call."""

    def __init__(self, limit: str, maximum: int) -> None:
        super().__init__(f"{limit} tool-call quota exceeded (max {maximum})")
        self.limit = limit
        self.maximum = maximum


def arguments_fingerprint(name: str, args: dict[str, Any]) -> str:
    """Stable identity of (tool, arguments) for memoization/dedup."""
    return hashlib.sha256(
        json.dumps(args, sort_keys=True, ensure_ascii=False, default=str).encode(
            "utf-8"
        )
    ).hexdigest()


@dataclass
class PlannedCall:
    """One model-issued tool call after boundary planning."""

    index: int
    tool_call_id: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    spec: ToolSpec | None = None
    disposition: str = EXECUTE
    error: ToolError | None = None
    fingerprint: str = ""
    idempotency_key: str | None = None
    replay: dict[str, Any] | None = None

    @property
    def executable(self) -> bool:
        return self.disposition == EXECUTE


class ToolQuota:
    """Per-response, per-turn and per-server execution quotas.

    Counters track DISPATCHES of evidence/side-effecting tools: rejected and
    replayed calls do not consume quota, and control-flow tools (submit /
    ask / reply) are exempt — refusing them would leave the model no way to
    end the turn once the quota is spent. A model that returns a hundred
    evidence calls in one response gets the first few executed and the rest
    bounced with a quota error.
    """

    def __init__(
        self,
        *,
        per_response: int,
        per_turn: int,
        per_server: int,
    ) -> None:
        self.per_response = max(1, int(per_response))
        self.per_turn = max(1, int(per_turn))
        self.per_server = max(1, int(per_server))
        self._response_used = 0
        self._turn_used = 0
        self._server_used: dict[str, int] = {}

    def begin_response(self) -> None:
        """Reset the per-batch counter (one model response = one batch)."""
        self._response_used = 0

    def try_consume(self, spec: ToolSpec) -> None:
        # Control-flow tools (submit/ask/reply) are exempt: they execute
        # no work, and refusing them would leave the model no way to end
        # the turn once the quota is spent.
        if spec.idempotency_policy == "none":
            return
        if self._response_used >= self.per_response:
            raise QuotaExceededError("per-response", self.per_response)
        if self._turn_used >= self.per_turn:
            raise QuotaExceededError("per-turn", self.per_turn)
        server = spec.server
        if server is not None and self._server_used.get(server, 0) >= self.per_server:
            raise QuotaExceededError(f"per-server ({server})", self.per_server)
        self._response_used += 1
        self._turn_used += 1
        if server is not None:
            self._server_used[server] = self._server_used.get(server, 0) + 1


@dataclass
class MemoEntry:
    """A successful read-only execution, replayable verbatim."""

    tool_call_id: str
    result_text: str
    evidence: dict[str, Any]
    status: str


class ExecutionMemo:
    """Per-turn memoization of successful read-only calls (status success
    or empty). Failures are never memoized: an identical retry after a
    failure re-executes."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], MemoEntry] = {}
        self._lock = threading.Lock()

    def find(self, name: str, fingerprint: str) -> MemoEntry | None:
        with self._lock:
            return self._entries.get((name, fingerprint))

    def store(self, name: str, fingerprint: str, entry: MemoEntry) -> None:
        with self._lock:
            self._entries[(name, fingerprint)] = entry


class SideEffectLedger:
    """Records dispatched side-effecting calls by idempotency key so a
    replay cannot execute twice.

    Process-global (bounded, TTL-evicted) so a client retry that lands on
    the same process deduplicates even across turns. `scope_id` partitions
    users/organizations so one tenant's key can never suppress another's.
    """

    _store: dict[tuple[str, str, str], dict[str, Any]] = {}
    _lock = threading.Lock()

    def __init__(self, scope_id: str, *, ttl_seconds: float = _LEDGER_TTL_SECONDS) -> None:
        self.scope_id = str(scope_id)
        self.ttl_seconds = float(ttl_seconds)

    def _key(self, tool: str, idempotency_key: str) -> tuple[str, str, str]:
        return (self.scope_id, tool, idempotency_key)

    def lookup(self, tool: str, idempotency_key: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            self._evict(now)
            entry = self._store.get(self._key(tool, idempotency_key))
            if entry is None:
                return None
            entry["last_seen"] = now
            return dict(entry)

    def reserve(self, tool: str, idempotency_key: str) -> bool:
        """Record dispatch intent. False when the key already exists — the
        caller must replay instead of executing."""
        now = time.monotonic()
        with self._lock:
            self._evict(now)
            key = self._key(tool, idempotency_key)
            if key in self._store:
                self._store[key]["last_seen"] = now
                return False
            self._store[key] = {
                "status": "in_flight",
                "result_text": None,
                "recorded_at": now,
                "last_seen": now,
            }
            return True

    def record(
        self,
        tool: str,
        idempotency_key: str,
        *,
        status: str,
        result_text: str | None,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            self._store[self._key(tool, idempotency_key)] = {
                "status": status,
                "result_text": (result_text or "")[:_LEDGER_RESULT_CHARS],
                "recorded_at": now,
                "last_seen": now,
            }

    def _evict(self, now: float) -> None:
        expired = [
            key
            for key, entry in self._store.items()
            if now - entry["last_seen"] > self.ttl_seconds
        ]
        for key in expired:
            del self._store[key]
        while len(self._store) > _LEDGER_MAX_ENTRIES:
            self._store.pop(next(iter(self._store)))


def _idempotency_key_from(args: dict[str, Any]) -> str | None:
    raw = args.get("idempotency_key")
    if isinstance(raw, str) and raw.strip() and len(raw) <= _MAX_IDEMPOTENCY_KEY_CHARS:
        return raw.strip()
    return None


class ToolExecutor:
    """Plans and runs tool-call batches for one agent turn."""

    def __init__(
        self,
        *,
        registry: dict[str, ToolSpec],
        quota: ToolQuota,
        memo: ExecutionMemo | None = None,
        ledger: SideEffectLedger | None = None,
        remote_spec_resolver: Callable[[str], ToolSpec | None] | None = None,
    ) -> None:
        self.registry = registry
        self.quota = quota
        self.memo = memo or ExecutionMemo()
        self.ledger = ledger
        self.remote_spec_resolver = remote_spec_resolver

    # -- planning ---------------------------------------------------------------

    def resolve_spec(self, name: str) -> ToolSpec | None:
        spec = self.registry.get(name)
        if spec is not None:
            return spec
        if self.remote_spec_resolver is not None:
            return self.remote_spec_resolver(name)
        return None

    def plan(
        self,
        tool_calls: list[dict[str, Any]],
        *,
        truncated_response: bool = False,
        id_salt: int = 0,
    ) -> list[PlannedCall]:
        """Validate an entire model response's tool calls against the typed
        boundary. Pure bookkeeping: no handler, network or DB work runs
        here. Provider order is preserved in the returned list. `id_salt`
        (the loop's iteration number) keeps deterministic fallback ids
        unique across batches when the provider omitted its own ids."""
        self.quota.begin_response()
        planned: list[PlannedCall] = []
        # Identical reads repeated in ONE model response collapse to one
        # dispatch: later copies replay the first call's output and never
        # consume quota. Keyed by (tool, arguments fingerprint).
        batch_reads: dict[tuple[str, str], PlannedCall] = {}
        for index, tc in enumerate(tool_calls if tool_calls else []):
            if not isinstance(tc, dict):
                tc = {}
            fn = ((tc.get("function") or {}).get("name") or "") or ""
            # Deterministic fallback id: two same-tool calls in one batch
            # must never share a tool_call_id (providers reject duplicates
            # on the next round-trip).
            tool_call_id = tc.get("id") or f"tc_{id_salt}_{index}_{fn}"
            call = PlannedCall(index=index, tool_call_id=tool_call_id, name=fn)

            if truncated_response:
                call.disposition = REJECTED
                call.error = ToolError(
                    ErrorType.TRUNCATED_RESPONSE,
                    "the model response hit the output limit before this "
                    "call's arguments were complete, so it was NOT executed. "
                    "Reissue the call with a shorter payload, or call "
                    "submit_answer with your best answer from the evidence "
                    "already gathered.",
                )
                planned.append(call)
                continue

            # 1. Strict parse — malformed/truncated JSON never executes.
            try:
                args = parse_tool_arguments(tc)
            except ToolContractError as exc:
                call.disposition = REJECTED
                call.error = exc.error
                planned.append(call)
                continue
            call.args = args

            # 2. Spec resolution — unknown tools are rejected up front.
            spec = self.resolve_spec(fn)
            if spec is None:
                call.disposition = REJECTED
                call.error = ToolError(ErrorType.UNKNOWN_TOOL, f"unknown tool {fn!r}")
                planned.append(call)
                continue
            call.spec = spec

            # 3. Argument byte cap.
            if arguments_bytes(args) > spec.max_args_bytes:
                call.disposition = REJECTED
                call.error = ToolError(
                    ErrorType.INVALID_ARGUMENTS,
                    f"arguments exceed the {spec.max_args_bytes}-byte cap; "
                    "shorten them and reissue the call.",
                )
                planned.append(call)
                continue

            # 4. Strict schema validation (Pydantic built-ins / bounded
            #    JSON Schema for remote tools).
            try:
                call.args = spec.validate_arguments(args)
            except ToolContractError as exc:
                call.disposition = REJECTED
                call.error = exc.error
                planned.append(call)
                continue

            # 5. Side-effect policy: writes need an idempotency key and are
            #    deduplicated by it; reads are memoized by arguments.
            if spec.idempotency_policy == "requires_key":
                key = _idempotency_key_from(call.args)
                if key is None:
                    call.disposition = REJECTED
                    call.error = ToolError(
                        ErrorType.INVALID_ARGUMENTS,
                        "this tool has side effects: include a unique "
                        "idempotency_key (1-128 characters) in the arguments "
                        "so retries cannot repeat the effect.",
                    )
                    planned.append(call)
                    continue
                call.idempotency_key = key
                if self.ledger is not None:
                    recorded = self.ledger.lookup(fn, key)
                    if recorded is not None:
                        call.disposition = DUPLICATE
                        call.fingerprint = arguments_fingerprint(fn, call.args)
                        call.replay = {
                            "kind": "ledger",
                            "status": recorded["status"],
                            "result_text": recorded["result_text"] or "",
                            "tool_call_id": tool_call_id,
                        }
                        planned.append(call)
                        continue

            call.fingerprint = arguments_fingerprint(fn, call.args)

            # 6. Read memoization: identical repeat reads replay.
            if spec.idempotency_policy == "idempotent":
                memo_entry = self.memo.find(fn, call.fingerprint)
                if memo_entry is not None:
                    call.disposition = DUPLICATE
                    call.replay = {
                        "kind": "memo",
                        "status": memo_entry.status,
                        "result_text": memo_entry.result_text,
                        "evidence": memo_entry.evidence,
                        "tool_call_id": memo_entry.tool_call_id,
                    }
                    planned.append(call)
                    continue

                # Same-batch duplicate: the first identical read runs and the
                # later copies replay its output in provider order (which is
                # why the original is guaranteed to have executed first).
                original = batch_reads.get((fn, call.fingerprint))
                if original is not None:
                    call.disposition = DUPLICATE
                    call.replay = {
                        "kind": "batch",
                        "tool_call_id": original.tool_call_id,
                    }
                    planned.append(call)
                    continue

            # 7. Execution quotas (per-response, per-turn, per-server).
            try:
                self.quota.try_consume(spec)
            except QuotaExceededError as exc:
                call.disposition = QUOTA_EXCEEDED
                call.error = ToolError(
                    ErrorType.QUOTA_EXCEEDED,
                    f"the {exc.limit} limit was reached, so this call was "
                    "not executed. Continue with the results already "
                    "gathered or reissue only the essential call later.",
                    retryable=False,
                )
                planned.append(call)
                continue

            # Only a call that actually passed the quota becomes the batch
            # replay source for later identical reads.
            if spec.idempotency_policy == "idempotent":
                batch_reads[(fn, call.fingerprint)] = call
            planned.append(call)
        return planned

    def reserve_side_effect(self, call: PlannedCall) -> bool:
        """Record dispatch intent for a side-effecting call immediately
        before it runs. False means the key is taken — replay instead."""
        if call.spec is None or call.idempotency_key is None or self.ledger is None:
            return True
        return self.ledger.reserve(call.name, call.idempotency_key)

    def record_side_effect(
        self, call: PlannedCall, *, status: str, result_text: str | None
    ) -> None:
        if call.spec is None or call.idempotency_key is None or self.ledger is None:
            return
        self.ledger.record(call.name, call.idempotency_key, status=status, result_text=result_text)

    def memoize(self, call: PlannedCall, entry: MemoEntry) -> None:
        if call.spec is None or call.spec.idempotency_policy != "idempotent":
            return
        self.memo.store(call.name, call.fingerprint, entry)

    # -- bounded concurrency ------------------------------------------------------

    def run_concurrent(
        self,
        jobs: list[tuple[PlannedCall, Callable[[], ToolResult]]],
    ) -> dict[int, ToolResult]:
        """Run independent read-only handlers concurrently (only when the
        caller has established they are parallel-safe), and return their
        results keyed by call index. Provider order is preserved by the
        caller when consuming the map.

        Handlers must convert expected failures into ToolResult; anything
        that escapes a handler (cancellation, an unexpected bug) is drained
        from all futures and re-raised."""
        if not jobs:
            return {}

        def timed(call: PlannedCall, handler: Callable[[], ToolResult]) -> ToolResult:
            started = time.perf_counter()
            try:
                with _tool_telemetry_span(call.name):
                    result = handler()
            except BaseException:
                _record_tool(call.name, "error", started)
                raise
            status = getattr(result, "status", "success")
            _record_tool(call.name, str(getattr(status, "value", status)), started)
            return result

        if len(jobs) == 1:
            call, handler = jobs[0]
            return {call.index: timed(call, handler)}
        # Rollout kill switch: with the typed-execution capability disabled,
        # batches run sequentially (provider order preserved either way).
        try:
            from services.feature_flags import FLAG_TOOLS, is_enabled

            if not is_enabled(FLAG_TOOLS):
                return {call.index: timed(call, handler) for call, handler in jobs}
        except Exception:  # noqa: BLE001 — flag layer failure keeps concurrency
            pass
        workers = min(_MAX_CONCURRENT_WORKERS, len(jobs))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(timed, call, handler): call for call, handler in jobs
            }
            results: dict[int, ToolResult] = {}
            first_failure: BaseException | None = None
            for future, call in futures.items():
                try:
                    results[call.index] = future.result()
                except BaseException as exc:  # noqa: BLE001 — drained then re-raised below
                    if first_failure is None:
                        first_failure = exc
            if first_failure is not None:
                raise first_failure
            return results
