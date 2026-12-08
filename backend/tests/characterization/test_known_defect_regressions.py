"""Known-defect regression tests: intentionally failing today.

Each test below asserts the DESIRED post-fix behavior for a confirmed
defect, verified statically against the current code while writing this
file. When a fix lands, the test turns green and ``strict=True`` XPASS
forces removal of the marker in that same commit — the chat-scope
membership, MCP redirect, per-user cache keying and safe-error fixes have
done exactly that and their markers are gone.

Usage contract:

  * ``xfail(strict=True)`` keeps the suite green while the defect exists
    (a known-defect suite must not break the build) and screams the moment
    a fix lands without this file being updated (XPASS = failure).
  * Each reason cites the defect and where the fix is planned (see
    tests/characterization/README.md for the ownership mapping).
  * Only defects provable DB-free are encoded here. The DB- or
    orchestration-bound defects are enumerated in the README and gated on
    the RUN_DB_TESTS=1 suites of the work that fixes them.

DB-free, provider-free.
"""

from __future__ import annotations

import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.exception_handler import ForbiddenError, global_exception_handler  # noqa: E402
from database.models.chat import ChatMessage  # noqa: E402
from services.chat_service import _validate_scope  # noqa: E402
from services.ai.rag import guards  # noqa: E402
from services.ai.rag import answer as ans  # noqa: E402
from services.ai.rag.agent import _evidence_result_state, _parse_tool_args  # noqa: E402
from services.ai.rag import semantic_cache as sc  # noqa: E402
from services.ai.tokens import estimate_tokens  # noqa: E402
from services.mcp_client import McpError, McpServerClient  # noqa: E402
import services.mcp_gateway as mcp_gateway  # noqa: E402
from starlette.requests import Request  # noqa: E402


# =====================================================================
# Workspace membership never gates conversation scope (CRITICAL)
# services/chat_service.py — FIXED; the DB-backed revocation matrix lives
# in tests/test_workspace_scope_matrix.py.
# =====================================================================


class _StubQuery:
    def __init__(self, row):
        self._row = row

    def filter(self, *a, **k):
        return self

    def first(self):
        return self._row


def _scope_db(workspace, membership):
    """A caller who is an org member of an EXISTING workspace but NOT a
    workspace member (membership row absent)."""

    def query(model, *a, **k):
        name = getattr(model, "__name__", str(model))
        if name == "Workspace":
            return _StubQuery(workspace)
        if name == "WorkspaceMember":
            return _StubQuery(membership)
        return _StubQuery(None)

    return SimpleNamespace(query=query)


def test_conversation_scope_requires_workspace_membership():
    """FIXED: `_validate_scope` reuses
    assert_workspace_access semantics — an org member who is neither the
    workspace creator nor an explicit member is refused."""
    org_id, ws_id = uuid.uuid4(), uuid.uuid4()
    workspace = SimpleNamespace(
        id=ws_id, organizationId=org_id, is_deleted=False,
        userId=uuid.uuid4(),  # someone ELSE created this workspace
    )
    caller = SimpleNamespace(
        id=uuid.uuid4(), organizationId=org_id, role="participant",
    )
    db = _scope_db(workspace, membership=None)  # NOT a member of this workspace
    with pytest.raises(ForbiddenError):
        _validate_scope(db, user=caller, workspace_id=ws_id)


# =====================================================================
# MCP redirects forward credentials and allow downgrades (CRITICAL)
# services/mcp_client.py — FIXED.
# =====================================================================


class _StubResponse:
    def __init__(self, status_code, headers=None, json_body=None):
        self.status_code = status_code
        self.headers = headers or {}
        self._json = json_body or {}
        self.text = ""

    def json(self):
        return self._json

    def close(self):
        pass


class _StubHttp:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def post(self, url, json=None, headers=None, timeout=None, allow_redirects=False):
        self.calls.append({"url": url, "headers": dict(headers or {})})
        return self.responses.pop(0)

    def close(self):
        pass


def _client_with_redirect(location):
    """A configured MCP client whose first POST redirects somewhere."""
    stub = _StubHttp([
        _StubResponse(302, {"Location": location}),
        _StubResponse(200, {"Mcp-Session-Id": "s"}, {"jsonrpc": "2.0", "result": {}}),
    ])
    client = McpServerClient(
        url="https://api.example.com/mcp",
        headers={"Authorization": "Bearer sekret"},
    )
    client._http = stub
    return client, stub


def test_mcp_redirect_downgrade_is_refused():
    """FIXED: an HTTPS MCP endpoint may never
    redirect to plain HTTP."""
    client, _ = _client_with_redirect("http://api.example.com/other")
    with patch("services.mcp_client._assert_public_host", lambda url: None):
        # The SSRF guard is neutralized here on purpose: this test isolates
        # the scheme/credential behavior, which is independent of it.
        with pytest.raises(McpError):
            client._post({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, timeout=5)


def test_mcp_redirect_cross_origin_does_not_forward_credentials():
    """FIXED: credentials are stripped the moment a
    redirect chain leaves the configured origin. The hop itself may
    proceed — it re-validated as a public host — but never with the
    caller's Authorization header."""
    client, stub = _client_with_redirect("https://evil.example.net/mcp")
    with patch("services.mcp_client._assert_public_host", lambda url: None):
        client._post({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, timeout=5)
    second_hop_headers = stub.calls[1]["headers"]
    assert "Authorization" not in second_hop_headers


# =====================================================================
# Cache/turn identity omits user, history and tool context (CRITICAL)
# services/ai/rag/semantic_cache.py — per-user keying FIXED; the full
# cache-key redesign (history/tool fingerprints, sharing classes) is
# future work.
# =====================================================================


class _ExecResult:
    def __init__(self, value):
        self._value = value

    def one(self):
        return self._value

    def scalar_one_or_none(self):
        return self._value

    def first(self):
        return self._value


class _StubCacheDb:
    """Captures every statement semantic_cache.lookup executes and returns
    watermark-row → exact-miss → semantic-miss, exercising all predicates."""

    def __init__(self):
        self.statements: list = []
        self._n = 0

    def execute(self, stmt, *a, **k):
        from sqlalchemy.dialects import postgresql

        self.statements.append(str(stmt.compile(dialect=postgresql.dialect())))
        self._n += 1
        if self._n == 1:
            return _ExecResult((3, datetime(2026, 1, 1, tzinfo=timezone.utc)))
        if self._n == 2:
            return _ExecResult(None)
        return _ExecResult(None)


def test_semantic_cache_lookup_filters_by_user_context():
    """FIXED: lookups filter by the calling user —
    rows replay only to the user whose turn produced them (full sharing
    classes arrive with the cache-key redesign)."""
    db = _StubCacheDb()
    cfg = SimpleNamespace(semantic_cache_enabled=True, semantic_cache_bypass=False,
                          semantic_cache_threshold=0.08,
                          semantic_cache_max_entries=500)
    with patch("services.ai.rag.semantic_cache.get_ai_config", lambda: cfg):
        sc.lookup(db, organization_id=uuid.uuid4(), workspace_id=uuid.uuid4(),
                  user_id=uuid.uuid4(), query="q", query_embedding=[0.1, 0.2])
    # Per statement: only predicates AFTER that statement's WHERE count —
    # the SELECT list legitimately carries audit columns (createdBy), which
    # are not lookup context.
    where_predicates = " ".join(
        re.split(r"\bWHERE\b", sql, flags=re.I)[-1]
        for sql in db.statements
        if "semantic_cache" in sql and re.search(r"\bWHERE\b", sql, flags=re.I)
    )
    assert any(
        needle in where_predicates
        for needle in ("createdBy", "created_by", "user_id", "context_key",
                       "history_fingerprint", "tool_config_fingerprint")
    )


# =====================================================================
# No turn identity; response correlates "latest" rows (HIGH)
# database/models/chat.py:94-131, services/chat_service.py:159-187 —
# fix planned with the turn-lifecycle work.
# =====================================================================


# =====================================================================
# Chat rows carry no turn identity (HIGH) — FIXED: every row of a turn
# (QUERY/RETRIEVAL/TOOL_CALL/TOOL_RESULT/ANSWER) is stamped with the turn's
# id (database/models/chat.py), and the turn lifecycle (idempotent replay,
# one active turn per conversation, direct result references) lives in
# services/turn_context.py + services/chat_service.py.
# =====================================================================


def test_chat_rows_carry_turn_identity():
    assert "turn_id" in ChatMessage.__table__.columns


# =====================================================================
# Truncated/repaired JSON tool arguments can execute (HIGH)
# services/ai/rag/agent.py:201-328,1483-1545 — fix planned with the typed
# tool-execution work.
# =====================================================================


@pytest.mark.xfail(
    strict=True,
    reason="KNOWN DEFECT: JSON repair closes truncated (finish_reason=length) "
           "arguments into executable dicts (agent.py:201-328). Remove this "
           "marker when malformed/truncated calls are rejected before any "
           "handler runs.",
)
def test_truncated_tool_arguments_are_rejected_not_repaired():
    truncated = {"function": {"name": "search_documents",
                              "arguments": '{"query": "notice perio'}}
    args, well_formed = _parse_tool_args(truncated)
    assert well_formed is False, (
        "truncated arguments must never be reported as executable "
        f"(got {args!r})"
    )


@pytest.mark.xfail(
    strict=True,
    reason="KNOWN DEFECT: repair also closes dangling brackets, turning "
           "truncated tool arguments into executable calls (agent.py:201-328). "
           "Remove this marker when JSON repair is removed from the execution "
           "path.",
)
def test_truncated_tool_arguments_with_open_bracket_are_rejected():
    truncated = {"function": {"name": "query_data",
                              "arguments": '{"sql": "SELECT 1", "ids": [1, 2'}}
    args, well_formed = _parse_tool_args(truncated)
    assert well_formed is False


# =====================================================================
# Evidence status sniffing (non-regex brittle logic, agent.py:174-199) —
# fix planned with typed ToolResult.
# =====================================================================


@pytest.mark.xfail(
    strict=True,
    reason="KNOWN DEFECT: tool success is inferred from rendered strings — a "
           "successful query_data result whose JSON merely contains the quoted "
           "token \"error\" is classified as failed (agent.py:174-199). Remove "
           "this marker when evidence status comes from a typed "
           "ToolResult.status instead of string sniffing.",
)
def test_evidence_status_is_not_inferred_from_result_text():
    state, usable = _evidence_result_state(
        "query_data", '{"error": null, "columns": ["region"], "rows": 1}'
    )
    assert state == "success"
    assert usable is True


# =====================================================================
# Short-nonquestion guard diverts valid searches (HIGH)
# services/ai/rag/guards.py:197-211, orchestrator.py:314-340 —
# fix planned with the structured-output (typed planning) migration.
# =====================================================================


@pytest.mark.xfail(
    strict=True,
    reason="KNOWN DEFECT: 'notice period' — a two-token document search — is "
           "routed to chit-chat by the short-nonquestion guard "
           "(guards.py:197-211, orchestrator.py:314-340). Remove this marker "
           "when typed planning replaces the heuristic.",
)
def test_short_noun_searches_are_not_diverted_to_small_talk():
    assert guards.is_short_nonquestion("notice period") is False


@pytest.mark.xfail(
    strict=True,
    reason="KNOWN DEFECT: '401k' is a one-token document search diverted to "
           "chit-chat by the short-nonquestion guard. Remove this marker when "
           "the token-count heuristic is replaced by typed planning.",
)
def test_domain_noun_queries_are_not_diverted_to_small_talk():
    assert guards.is_short_nonquestion("401k") is False


@pytest.mark.xfail(
    strict=True,
    reason="KNOWN DEFECT: answering a pending clarification with 'Q1 2024' is "
           "diverted to chit-chat before pending needs_info state is read "
           "(orchestrator.py:314-340 checks guards before :478-485). Remove "
           "this marker when pending clarification state is resolved before "
           "any social short-circuit.",
)
def test_pending_clarification_answers_are_not_diverted_to_small_talk():
    assert guards.is_short_nonquestion("Q1 2024") is False


# =====================================================================
# All-sources fallback licenses ungrounded text (CRITICAL)
# services/ai/rag/answer.py:328-342 — fix planned with typed answer blocks.
# =====================================================================


@pytest.mark.xfail(
    strict=True,
    reason="KNOWN DEFECT: a pipeline answer with no [n] markers "
           "auto-cites EVERY source (answer.py:328-342), so ungrounded text "
           "carries fabricated citations. Remove this marker when citations "
           "are bound to validated answer blocks.",
)
def test_uncited_answer_never_auto_attributes_all_sources():
    _, cited, _ = ans._extract_citations("an answer with no markers", source_count=4)
    assert cited != set(range(1, 4 + 1))


# =====================================================================
# Global error response echoes raw detail and request body (HIGH)
# core/exception_handler.py — FIXED.
# =====================================================================


async def _handler_response(exc):
    secret_body = b'{"refresh_token": "super-secret-token"}'

    async def receive():
        return {"type": "http.request", "body": secret_body, "more_body": False}

    request = Request({"type": "http", "method": "POST", "headers": [], "path": "/",
                       "query_string": b"", "scheme": "http"}, receive=receive)
    response = await global_exception_handler(request, exc)
    import json as _json

    return response.status_code, _json.loads(response.body.decode())


def test_error_response_never_echoes_request_body_or_provider_detail():
    """FIXED: the global handler returns safe detail + a request id, never
    the request body or raw exception strings."""
    import asyncio

    status, payload = asyncio.run(
        _handler_response(RuntimeError("provider 401: key sk-live-abc123"))
    )
    body_text = str(payload)
    assert "request_body" not in payload
    assert "super-secret-token" not in body_text
    assert "sk-live-abc123" not in body_text
    assert payload.get("request_id"), "correlation id must be present"


# =====================================================================
# Sanitized MCP tool names can collide (MEDIUM)
# services/mcp_gateway.py:547-554 — fix planned with the typed tool work.
# =====================================================================


@pytest.mark.xfail(
    strict=True,
    reason="KNOWN DEFECT: two different (server, tool) pairs sanitize to the same "
           "OpenAI name and _by_name silently keeps the last "
           "(mcp_gateway.py:547-554). Remove this marker when names are made "
           "collision-proof with a raw-identity digest and duplicates fail "
           "closed.",
)
def test_sanitized_tool_names_do_not_collide():
    left = mcp_gateway._openai_tool_name("a", "b_c")
    right = mcp_gateway._openai_tool_name("a_b", "c")
    assert left != right


# =====================================================================
# chars/4 token accounting underestimates non-English text (HIGH)
# services/ai/tokens.py:16-20 — fix planned with the batching/accounting
# optimization work.
# =====================================================================


@pytest.mark.xfail(
    strict=True,
    reason="KNOWN DEFECT: chars/4 token estimation systematically "
           "underestimates CJK content by ~4x, so prompt budgets and credit "
           "estimates are wrong for non-English corpora (tokens.py:16-20). "
           "Remove this marker when model-specific token accounting replaces "
           "the heuristic.",
)
def test_token_estimate_does_not_underestimate_cjk_content():
    # A real tokenizer yields roughly one token per CJK character; require
    # at most a 2x underestimate (chars/4 currently returns 25 for 100 chars).
    assert estimate_tokens("薪" * 100) >= 50
