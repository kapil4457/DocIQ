"""Tool registry: built-in specs plus the remote (MCP) spec adapter.

The registry is the single source of truth for what a tool IS: its strict
argument contract, whether it is a read (memoizable, parallelizable) or a
side effect (idempotency-keyed), and its execution limits. Selection by
the model stays lexical/semantic elsewhere — this module only defines the
boundary each selected call must pass.
"""

from __future__ import annotations

from typing import Any

from services.tools.contracts import (
    AskUserArgs,
    CompareVersionsArgs,
    GetRuntimeContextArgs,
    ListDocumentsArgs,
    QueryDataArgs,
    ReplyConversationallyArgs,
    SearchDocumentsArgs,
    SubmitAnswerArgs,
    ToolSpec,
)

# Built-in names (the model-facing OpenAI tool names).
SEARCH_DOCUMENTS = "search_documents"
LIST_DOCUMENTS = "list_documents"
QUERY_DATA = "query_data"
COMPARE_VERSIONS = "compare_document_versions"
GET_RUNTIME_CONTEXT = "get_runtime_context"
ASK_USER = "ask_user"
SUBMIT_ANSWER = "submit_answer"
REPLY_CONVERSATIONALLY = "reply_conversationally"

# Control-flow tools terminate the turn: never memoized, never parallel.
CONTROL_TOOLS = frozenset({ASK_USER, SUBMIT_ANSWER, REPLY_CONVERSATIONALLY})

# Evidence tools produce replayable read results.
EVIDENCE_TOOLS = frozenset({
    SEARCH_DOCUMENTS, LIST_DOCUMENTS, QUERY_DATA, COMPARE_VERSIONS,
    GET_RUNTIME_CONTEXT,
})

_IDEMPOTENT = "idempotent"
_REQUIRES_KEY = "requires_key"
_NONE = "none"


def build_builtin_registry(config) -> dict[str, ToolSpec]:
    """Specs for the built-in agent tools, parameterized by the runtime
    configuration (timeouts and byte caps are execution limits, not
    model-facing descriptions)."""
    specs: dict[str, ToolSpec] = {
        SEARCH_DOCUMENTS: ToolSpec(
            name=SEARCH_DOCUMENTS,
            version="1",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "document_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            read_only=True,
            parallel_safe=True,
            idempotency_policy=_IDEMPOTENT,
            required_permission="documents:read",
            timeout=float(getattr(config, "embedding_timeout", 60.0)),
            max_args_bytes=8192,
            max_result_bytes=65536,
            args_model=SearchDocumentsArgs,
        ),
        LIST_DOCUMENTS: ToolSpec(
            name=LIST_DOCUMENTS,
            version="1",
            input_schema={
                "type": "object",
                "properties": {"offset": {"type": "integer"}},
                "additionalProperties": False,
            },
            read_only=True,
            parallel_safe=True,
            idempotency_policy=_IDEMPOTENT,
            required_permission="documents:read",
            timeout=15.0,
            max_args_bytes=2048,
            max_result_bytes=32768,
            args_model=ListDocumentsArgs,
        ),
        QUERY_DATA: ToolSpec(
            name=QUERY_DATA,
            version="1",
            input_schema={
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
                "additionalProperties": False,
            },
            read_only=True,
            parallel_safe=True,
            idempotency_policy=_IDEMPOTENT,
            required_permission="records:read",
            timeout=15.0,
            max_args_bytes=8192,
            max_result_bytes=12288,
            args_model=QueryDataArgs,
        ),
        COMPARE_VERSIONS: ToolSpec(
            name=COMPARE_VERSIONS,
            version="1",
            input_schema={
                "type": "object",
                "properties": {
                    "document_ref": {"type": "string"},
                    "from_version": {"type": "string"},
                    "to_version": {"type": "string"},
                    "scope": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["document_ref"],
                "additionalProperties": False,
            },
            read_only=True,
            parallel_safe=True,
            idempotency_policy=_IDEMPOTENT,
            required_permission="documents:read",
            timeout=90.0,
            max_args_bytes=4096,
            max_result_bytes=24576,
            args_model=CompareVersionsArgs,
        ),
        GET_RUNTIME_CONTEXT: ToolSpec(
            name=GET_RUNTIME_CONTEXT,
            version="1",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            read_only=True,
            parallel_safe=True,
            idempotency_policy=_IDEMPOTENT,
            required_permission="runtime:read",
            timeout=5.0,
            max_args_bytes=256,
            max_result_bytes=65536,
            args_model=GetRuntimeContextArgs,
        ),
        ASK_USER: ToolSpec(
            name=ASK_USER,
            version="1",
            input_schema={
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "reason": {
                        "type": "string",
                        "enum": [
                            "missing_target",
                            "ambiguous_reference",
                            "user_specific_information",
                        ],
                    },
                    "partial_answer": {"type": "string"},
                    "source_nos": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["question", "reason"],
                "additionalProperties": False,
            },
            read_only=True,
            parallel_safe=False,
            idempotency_policy=_NONE,
            required_permission="conversation:write",
            timeout=5.0,
            max_args_bytes=16384,
            max_result_bytes=1024,
            args_model=AskUserArgs,
        ),
        SUBMIT_ANSWER: ToolSpec(
            name=SUBMIT_ANSWER,
            version="1",
            input_schema={
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "source_nos": {"type": "array", "items": {"type": "integer"}},
                    "evidence_call_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["answer"],
                "additionalProperties": False,
            },
            read_only=True,
            parallel_safe=False,
            idempotency_policy=_NONE,
            required_permission="conversation:write",
            timeout=5.0,
            max_args_bytes=131072,
            max_result_bytes=1024,
            args_model=SubmitAnswerArgs,
        ),
        REPLY_CONVERSATIONALLY: ToolSpec(
            name=REPLY_CONVERSATIONALLY,
            version="1",
            input_schema={
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
                "additionalProperties": False,
            },
            read_only=True,
            parallel_safe=False,
            idempotency_policy=_NONE,
            required_permission="conversation:write",
            timeout=5.0,
            max_args_bytes=8192,
            max_result_bytes=1024,
            args_model=ReplyConversationallyArgs,
        ),
    }
    return specs


def build_remote_tool_spec(
    *,
    name: str,
    server: str | None,
    tool: str | None,
    input_schema: dict[str, Any] | None,
    policy: str,
    tool_timeout: float,
) -> ToolSpec:
    """Spec for one remote (MCP) tool.

    Under the ``read_only`` policy every exposed tool is a replayable read:
    memoizable and safe to run alongside other reads. Under ``all`` (the
    explicit operator opt-in) tools are side-effecting: dispatch requires
    an idempotency key, retries are key-deduplicated, and a dispatched call
    is never blindly re-executed after a time-out.
    """
    read_only = policy != "all"
    schema = input_schema if isinstance(input_schema, dict) and input_schema else {
        "type": "object",
        "properties": {},
    }
    return ToolSpec(
        name=name,
        version="1",
        input_schema=schema,
        read_only=read_only,
        parallel_safe=read_only,
        idempotency_policy=_IDEMPOTENT if read_only else _REQUIRES_KEY,
        required_permission=(
            f"mcp:{server}:{tool}" if server and tool else "mcp:external"
        ),
        timeout=float(tool_timeout),
        max_args_bytes=16384,
        max_result_bytes=20480,
        server=server,
        remote=True,
    )
