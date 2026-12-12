"""Typed tool execution contracts.

Every tool call the model issues crosses this boundary BEFORE any handler
or network client runs:

  * arguments are parsed exactly once as standard JSON — malformed or
    truncated payloads are rejected, never repaired into executable calls
  * built-in tools validate through strict Pydantic models
    (``extra="forbid"``, length/item/UUID constraints)
  * remote tools validate through a bounded Draft 2020-12 JSON Schema subset
  * every execution returns a typed ``ToolResult`` — success, emptiness and
    failure are declared by the executor, never inferred from rendered text
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError


# --- statuses and error taxonomy ---------------------------------------------


class ToolStatus(str, Enum):
    """Outcome of one tool execution, declared by the executor."""

    SUCCESS = "success"
    EMPTY = "empty"
    ERROR = "error"


class ErrorType(str, Enum):
    """Sanitized failure classes. `retryable` tells the model whether a
    corrected reissue can succeed (argument/transport problems) or whether
    the call must not be repeated (quota, unknown tool, dispatched writes)."""

    INVALID_JSON = "invalid_json"
    INVALID_ARGUMENTS = "invalid_arguments"
    UNKNOWN_TOOL = "unknown_tool"
    QUOTA_EXCEEDED = "quota_exceeded"
    TRUNCATED_RESPONSE = "truncated_response"
    PROVIDER = "provider"
    EXECUTION = "execution"
    SERVER = "server"
    TIMEOUT = "timeout"


_RETRYABLE: dict[ErrorType, bool] = {
    ErrorType.INVALID_JSON: True,
    ErrorType.INVALID_ARGUMENTS: True,
    ErrorType.UNKNOWN_TOOL: False,
    ErrorType.QUOTA_EXCEEDED: False,
    ErrorType.TRUNCATED_RESPONSE: True,
    ErrorType.PROVIDER: True,
    ErrorType.EXECUTION: True,
    ErrorType.SERVER: True,
    # TIME-OUT retryability depends on the tool: reads may retry, dispatched
    # side effects must not (their effect is unknown). Callers may override.
    ErrorType.TIMEOUT: True,
}


@dataclass(frozen=True)
class ToolError:
    """Sanitized error for one tool call. `detail` is bounded and safe to
    feed back to the model and to persist in audit rows."""

    type: ErrorType
    detail: str
    retryable: bool | None = None

    @property
    def is_retryable(self) -> bool:
        return _RETRYABLE.get(self.type, False) if self.retryable is None else self.retryable

    @property
    def code(self) -> str:
        return self.type.value


@dataclass
class ToolResult:
    """Typed outcome of one tool execution.

    `status` is authoritative: the agent's evidence bookkeeping reads it
    directly and never sniffs rendered text. `data` carries the typed
    payload (rows, chunks, diff, runtime context, remote tool text).
    `contributor` identifies the system that produced the evidence (for
    MCP tools: server and tool name).
    """

    status: ToolStatus
    data: dict[str, Any] = field(default_factory=dict)
    truncated: bool = False
    latency_ms: int = 0
    error: ToolError | None = None
    contributor: dict[str, str] | None = None

    @property
    def ok(self) -> bool:
        return self.status is ToolStatus.SUCCESS

    @property
    def useful(self) -> bool:
        """Evidence value: successful or legitimately-empty results count as
        checked evidence; failures never license an answer."""
        return self.status in (ToolStatus.SUCCESS, ToolStatus.EMPTY)

    @property
    def execution_status(self) -> str:
        return self.status.value

    @classmethod
    def success(cls, data: dict[str, Any] | None = None, **kwargs) -> "ToolResult":
        return cls(status=ToolStatus.SUCCESS, data=data or {}, **kwargs)

    @classmethod
    def empty(cls, data: dict[str, Any] | None = None, **kwargs) -> "ToolResult":
        return cls(status=ToolStatus.EMPTY, data=data or {}, **kwargs)

    @classmethod
    def failure(cls, error: ToolError, data: dict[str, Any] | None = None, **kwargs) -> "ToolResult":
        return cls(status=ToolStatus.ERROR, data=data or {}, error=error, **kwargs)


class ToolContractError(Exception):
    """A tool call violated the typed boundary before any handler ran.

    Raised by argument parsing/validation; `error` is the sanitized,
    model-facing failure. Nothing has executed when this is raised.
    """

    def __init__(self, tool: str, error: ToolError) -> None:
        super().__init__(f"{tool}: {error.detail}")
        self.tool = tool
        self.error = error


# --- strict argument parsing (no repair) ---------------------------------------


def parse_tool_arguments(tool_call: dict) -> dict[str, Any]:
    """Parse one provider tool-call record's arguments EXACTLY ONCE.

    There is deliberately no repair path: a payload that is not a complete
    JSON object (typically truncated by the output cap mid-call) is
    rejected with ``ErrorType.INVALID_JSON`` and must never reach a
    handler. A provider that already parsed the arguments into a dict
    passes through; anything else is rejected.
    """
    tool = ((tool_call.get("function") or {}).get("name") or "") or "tool"
    raw = (tool_call.get("function") or {}).get("arguments")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        raise ToolContractError(
            tool,
            ToolError(
                ErrorType.INVALID_ARGUMENTS,
                "tool call arguments must be a JSON object",
            ),
        )
    try:
        parsed = json.loads(raw)
    except ValueError:
        raise ToolContractError(
            tool,
            ToolError(
                ErrorType.INVALID_JSON,
                "the arguments are not complete, valid JSON (likely "
                "truncated by the output limit). Reissue the call with a "
                "shorter, complete payload.",
            ),
        ) from None
    if not isinstance(parsed, dict):
        raise ToolContractError(
            tool,
            ToolError(
                ErrorType.INVALID_ARGUMENTS,
                "tool call arguments must be a JSON object",
            ),
        )
    return parsed


# --- bounded JSON Schema validation (remote tools) ---------------------------
#
# A self-contained Draft 2020-12 SUBSET: type/enum/const, object keywords
# (properties, required, additionalProperties), array keywords (items,
# prefixItems, minItems, maxItems), string and numeric bounds, and the
# combinators anyOf/oneOf/allOf with local-only ``#/...`` references.
#
# Bounded by construction: validation depth, visited nodes and schema size
# are capped, and unknown keywords (including ``pattern``, which would run
# a remote-supplied regex) are ignored rather than evaluated. A schema that
# exceeds the bounds fails closed with a clear error.

_MAX_SCHEMA_DEPTH = 24
_MAX_SCHEMA_NODES = 4096
_MAX_SCHEMA_KEYS = 64
_MAX_UNIQUE_ITEMS_CHECK = 256


def _type_matches(instance: Any, type_name: str) -> bool:
    if type_name == "object":
        return isinstance(instance, dict)
    if type_name == "array":
        return isinstance(instance, list)
    if type_name == "string":
        return isinstance(instance, str)
    if type_name == "boolean":
        return isinstance(instance, bool)
    if type_name == "null":
        return instance is None
    if type_name == "integer":
        if isinstance(instance, bool):
            return False
        if isinstance(instance, int):
            return True
        return isinstance(instance, float) and instance.is_integer()
    if type_name == "number":
        if isinstance(instance, bool):
            return False
        return isinstance(instance, (int, float)) and math.isfinite(instance)
    return False


def _resolve_local_ref(root: dict, pointer: str) -> Any:
    if not pointer.startswith("#/"):
        return None
    node: Any = root
    for part in pointer[2:].split("/"):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def validate_against_schema(instance: Any, schema: Any) -> list[str]:
    """Validate one instance against a bounded JSON Schema subset.

    Returns a list of human-readable violations (empty when valid). A
    missing, non-dict or over-complex schema yields a single failure —
    remote schemas must be present and bounded to gate execution.
    """
    errors: list[str] = []
    budget = [_MAX_SCHEMA_NODES]
    if not isinstance(schema, dict) or not schema:
        return ["tool input schema is missing or not an object"]
    try:
        _validate_node(
            instance, schema, "$", schema, errors, budget,
            depth=0, seen_refs=frozenset(),
        )
    except _SchemaTooComplex:
        return ["tool input schema is too complex to validate safely"]
    return errors


class _SchemaTooComplex(Exception):
    pass


def _check_budget(budget: list[int]) -> None:
    budget[0] -= 1
    if budget[0] < 0:
        raise _SchemaTooComplex()


def _validate_node(
    instance: Any,
    schema: dict,
    path: str,
    root: dict,
    errors: list[str],
    budget: list[int],
    *,
    depth: int,
    seen_refs: frozenset,
) -> None:
    _check_budget(budget)
    if depth > _MAX_SCHEMA_DEPTH:
        raise _SchemaTooComplex()
    if len(schema) > _MAX_SCHEMA_KEYS:
        raise _SchemaTooComplex()

    if "$ref" in schema:
        ref = schema["$ref"]
        if not isinstance(ref, str) or ref in seen_refs:
            raise _SchemaTooComplex()
        target = _resolve_local_ref(root, ref)
        if not isinstance(target, dict):
            errors.append(f"{path}: unresolvable schema reference")
            return
        _validate_node(
            instance, target, path, root, errors, budget,
            depth=depth + 1, seen_refs=seen_refs | {ref},
        )
        return

    declared = schema.get("type")
    if declared is not None:
        allowed = declared if isinstance(declared, list) else [declared]
        allowed = [t for t in allowed if isinstance(t, str)]
        if allowed and not any(_type_matches(instance, t) for t in allowed):
            errors.append(
                f"{path}: expected {' or '.join(allowed)}, "
                f"got {type(instance).__name__}"
            )
            return

    if "enum" in schema and isinstance(schema["enum"], list):
        if instance not in schema["enum"] and not any(
            isinstance(instance, (int, float))
            and isinstance(candidate, (int, float))
            and instance == candidate
            for candidate in schema["enum"]
        ):
            errors.append(f"{path}: value is not one of the allowed choices")
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: value must be {schema['const']!r}")

    if isinstance(instance, dict):
        properties = schema.get("properties")
        properties = properties if isinstance(properties, dict) else {}
        for key in schema.get("required") or []:
            if key not in instance:
                errors.append(f"{path}: missing required property {key!r}")
        additional = schema.get("additionalProperties", True)
        for key, value in instance.items():
            child_path = f"{path}.{key}"
            if key in properties and isinstance(properties[key], dict):
                _validate_node(
                    value, properties[key], child_path, root, errors, budget,
                    depth=depth + 1, seen_refs=seen_refs,
                )
                continue
            if additional is False:
                errors.append(f"{child_path}: unexpected property")
            elif isinstance(additional, dict) and additional:
                _validate_node(
                    value, additional, child_path, root, errors, budget,
                    depth=depth + 1, seen_refs=seen_refs,
                )

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: needs at least {schema['minItems']} item(s)")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: allows at most {schema['maxItems']} item(s)")
        if schema.get("uniqueItems") is True and len(instance) <= _MAX_UNIQUE_ITEMS_CHECK:
            seen: list[Any] = []
            for item in instance:
                if any(item == other for other in seen):
                    errors.append(f"{path}: items must be unique")
                    break
                seen.append(item)
        prefix_items = schema.get("prefixItems")
        items_schema = schema.get("items")
        for index, item in enumerate(instance):
            child_path = f"{path}[{index}]"
            if isinstance(prefix_items, list) and index < len(prefix_items):
                if isinstance(prefix_items[index], dict) and prefix_items[index]:
                    _validate_node(
                        item, prefix_items[index], child_path, root, errors,
                        budget, depth=depth + 1, seen_refs=seen_refs,
                    )
                continue
            if isinstance(items_schema, dict) and items_schema:
                _validate_node(
                    item, items_schema, child_path, root, errors, budget,
                    depth=depth + 1, seen_refs=seen_refs,
                )
            elif isinstance(items_schema, list) and index < len(items_schema):
                if isinstance(items_schema[index], dict) and items_schema[index]:
                    _validate_node(
                        item, items_schema[index], child_path, root, errors,
                        budget, depth=depth + 1, seen_refs=seen_refs,
                    )

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: must be at least {schema['minLength']} character(s)")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: must be at most {schema['maxLength']} character(s)")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: must be >= {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: must be <= {schema['maximum']}")

    for combinator in ("anyOf", "oneOf", "allOf"):
        options = schema.get(combinator)
        if not isinstance(options, list) or not options:
            continue
        if combinator == "allOf":
            for option in options:
                if isinstance(option, dict) and option:
                    _validate_node(
                        instance, option, path, root, errors, budget,
                        depth=depth + 1, seen_refs=seen_refs,
                    )
            continue
        branch_errors: list[str] = []
        matched = 0
        for option in options:
            branch: list[str] = []
            if isinstance(option, dict) and option:
                _validate_node(
                    instance, option, path, root, branch, budget,
                    depth=depth + 1, seen_refs=seen_refs,
                )
            if not branch:
                matched += 1
            branch_errors.extend(branch)
        if combinator == "anyOf" and matched == 0:
            errors.append(f"{path}: does not match any allowed variant")
        if combinator == "oneOf" and matched != 1:
            errors.append(f"{path}: must match exactly one allowed variant")


# --- strict built-in argument models ------------------------------------------


class _StrictModel(BaseModel):
    """Base for built-in tool arguments: unknown keys are rejected."""

    model_config = ConfigDict(extra="forbid")


class SearchDocumentsArgs(_StrictModel):
    # document_ids must be well-formed UUIDs — an invalid reference is a
    # rejected call, never a silently broadened search scope.
    query: str = Field(min_length=1, max_length=2000)
    document_ids: list[UUID] | None = Field(default=None, max_length=50)
    # Optional metadata restriction (e.g. only PDFs). Unknown values simply
    # match nothing; they can never widen the tenant/workspace scope.
    media_types: list[str] | None = Field(default=None, max_length=5)


class ListDocumentsArgs(_StrictModel):
    offset: int = Field(default=0, ge=0, le=10_000_000)


class QueryDataArgs(_StrictModel):
    sql: str = Field(min_length=1, max_length=4000)


class CompareVersionsArgs(_StrictModel):
    document_ref: str = Field(min_length=1, max_length=300)
    from_version: str | None = Field(default=None, max_length=100)
    to_version: str | None = Field(default=None, max_length=100)
    scope: list[str] | None = Field(default=None, max_length=5)


class AskUserArgs(_StrictModel):
    question: str = Field(min_length=1, max_length=2000)
    reason: Literal["missing_target", "ambiguous_reference", "user_specific_information"]
    partial_answer: str = Field(default="", max_length=8000)


# The final-answer tool shares the single answer contract: an explicit
# status plus evidence-bound blocks. Importing (not redefining) it keeps
# the agent's submit and the pipeline's generation on one schema.
from services.ai.contracts import AnswerDraft as SubmitAnswerArgs  # noqa: E402


class ReplyConversationallyArgs(_StrictModel):
    message: str = Field(min_length=1, max_length=4000)


class GetRuntimeContextArgs(_StrictModel):
    pass


# --- tool specification --------------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    """One callable tool's execution contract.

    `input_schema` is the model-facing JSON Schema (also enforced here
    before dispatch). `args_model` is the strict Pydantic model used by
    built-ins; remote tools validate `input_schema` through the bounded
    validator instead. `read_only` gates memoization and concurrency;
    `parallel_safe` marks calls that may run alongside each other.
    `idempotency_policy` is "idempotent" for replayable reads, "
    requires_key" for side-effecting tools (an idempotency key is
    mandatory and deduplication is key-scoped), and "none" for
    control-flow tools that terminate the turn.
    """

    name: str
    version: str
    input_schema: dict[str, Any]
    read_only: bool
    parallel_safe: bool
    idempotency_policy: str
    required_permission: str
    timeout: float
    max_args_bytes: int
    max_result_bytes: int
    args_model: type[BaseModel] | None = None
    output_schema: dict[str, Any] | None = None
    server: str | None = None
    remote: bool = False

    def validate_arguments(self, args: dict[str, Any]) -> dict[str, Any]:
        """Validate and normalize one parsed argument object.

        Raises ``ToolContractError`` with a bounded, model-facing detail on
        any violation. Never executes anything.
        """
        if self.args_model is not None:
            try:
                model = self.args_model.model_validate(args)
            except ValidationError as exc:
                first = exc.errors()[0]
                location = ".".join(str(part) for part in first.get("loc", ())) or "arguments"
                raise ToolContractError(
                    self.name,
                    ToolError(
                        ErrorType.INVALID_ARGUMENTS,
                        f"{location}: {first.get('msg', 'invalid arguments')}",
                    ),
                ) from None
            return model.model_dump(mode="json")

        violations = validate_against_schema(args, self.input_schema)
        if violations:
            raise ToolContractError(
                self.name,
                ToolError(ErrorType.INVALID_ARGUMENTS, violations[0]),
            )
        return args


def arguments_bytes(args: dict[str, Any]) -> int:
    """Serialized size of one argument object (for the per-tool byte cap)."""
    try:
        return len(json.dumps(args, ensure_ascii=False, default=str))
    except (TypeError, ValueError):
        return len(str(args))
