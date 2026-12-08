"""Restricted text-to-SQL tool for the agentic RAG loop.

The model can gather BASIC information from structured records (document
inventory, versions, workspace/user/organization metadata) by writing SQL —
but only against SECURITY-SCOPED TEMP VIEWS created per execution:

  scoped_users                the CALLING user's row (name/role only)
  scoped_organization         the caller's organization row (name only)
  scoped_workspaces           org workspaces in conversation scope
  scoped_documents            documents in conversation scope
  scoped_document_versions    versions of in-scope documents
  scoped_chat_conversations   the CALLING user's conversations in scope

Defense in depth (each layer independent):
  1. TEMP VIEWS are the boundary: only safe columns are exposed (no emails,
     no storage paths, no tokens) and tenant predicates are baked into the
     view definitions — the model CANNOT reference base tables.
  2. sqlglot validates the statement: a single SELECT/UNION only, table
     references restricted to the scoped views, no DML/DDL/utility.
  3. Execution runs with default_transaction_read_only = ON and a
     statement_timeout — even a bypassed check cannot write or hang.
  4. Row and character caps bound the result size.

View names and columns are part of the tool contract surfaced to the model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

import sqlglot
from sqlglot import exp
from sqlalchemy import text

logger = logging.getLogger("app.ai.rag.sql_tool")

# Tool contract: what the model is allowed to reference. All view columns
# are snake_case — unquoted identifiers work as models write them.
SCOPED_VIEWS: dict[str, list[str]] = {
    "scoped_users": ["id", "name", "role", "created_at"],
    "scoped_organization": ["id", "name", "created_at"],
    "scoped_workspaces": ["id", "name", "organization_id", "user_id", "is_deleted", "created_at"],
    "scoped_documents": ["id", "document_name", "scope", "workspace_id", "organization_id", "created_at"],
    "scoped_document_versions": ["version_id", "document_id", "status", "media_type", "file_size", "created_at"],
    "scoped_chat_conversations": ["id", "title", "workspace_id", "user_id", "is_archived", "created_at"],
}

_BLOCKED_STATEMENT_TYPES = (
    exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter,
    exp.TruncateTable, exp.Copy, exp.Merge, exp.Grant, exp.Command,
)

_MAX_ROWS = 50
_MAX_CELL_CHARS = 200
_MAX_RESULT_CHARS = 12000
_STATEMENT_TIMEOUT_MS = 5000

# Function allowlist: a SELECT can call side-effecting functions
# (dblink, pg_* file/lo access, user-defined handlers) — the validator must
# only permit known-safe scalar/aggregation/set functions. Missing functions
# produce an actionable error naming the safe set.
_SAFE_FUNCTIONS = frozenset({
    # aggregate
    "count", "sum", "avg", "min", "max", "array_agg", "string_agg", "bool_and", "bool_or",
    # conditional / null handling
    "coalesce", "nullif", "greatest", "least", "case",
    # math
    "abs", "ceil", "ceiling", "floor", "round", "sqrt", "power", "mod",
    # string
    "lower", "upper", "length", "char_length", "concat", "substring", "trim",
    "replace", "left", "right", "position", "split_part", "initcap", "btrim",
    # date/time — includes sqlglot's normalized names (date_trunc parses as
    # timestamp_trunc, etc.)
    "now", "current_timestamp", "current_date", "date_trunc", "timestamp_trunc",
    "date_part", "extract", "age", "to_char", "to_date", "to_timestamp", "datediff",
    # type cast / misc
    "cast", "try_cast", "interval",
})


def _check_functions(tree) -> None:
    for node in tree.walk():
        if isinstance(node, exp.Anonymous):
            name = (node.name or "").lower()
            if name and name not in _SAFE_FUNCTIONS:
                raise SqlToolError(
                    f"Function {name!r} is not allowed. Only safe scalar/aggregate "
                    "functions are permitted."
                )
        # Known sqlglot Func subclasses carry their sql_name — check those too
        # so obscure dialect-specific functions are caught by allowlist.
        if isinstance(node, exp.Func) and not isinstance(node, (exp.Cast, exp.Anonymous)):
            name = (node.sql_name() or "").lower()
            if name and name not in _SAFE_FUNCTIONS and name not in _SAFE_FUNCTIONS:
                raise SqlToolError(
                    f"Function {name!r} is not allowed. Only safe scalar/aggregate "
                    "functions are permitted."
                )


class SqlToolError(ValueError):
    """Raised for SQL that violates the tool's safety contract."""


def validate_sql(raw_sql: str) -> str:
    """Validate the model's SQL against the scoped-view contract.

    Returns the wrapped, row-capped SQL ready to execute. Raises
    SqlToolError on any violation."""
    sql = (raw_sql or "").strip().rstrip(";").strip()
    if not sql:
        raise SqlToolError("SQL cannot be empty")

    statements = sqlglot.parse(sql, read="postgres")
    if len(statements) != 1 or statements[0] is None:
        raise SqlToolError("Exactly one SQL statement is allowed")

    tree = statements[0]
    alias_to_view: dict[str, str] = {}
    _check_functions(tree)
    # UUID idiom guard: every id column is a UUID, and MAX/MIN have no UUID
    # overload in PostgreSQL — a common model slip that fails at execution
    # time and costs a retry round-trip. Reject it up front with the exact
    # correct idiom. (Chronological ordering uses created_at: UUIDs are
    # random, so "latest by id" is meaningless.)
    for node in tree.walk():
        if isinstance(node, (exp.Max, exp.Min)):
            arg = node.this
            if isinstance(arg, exp.Column) and (arg.name or "").strip('"').lower() in {
                "id", "user_id", "organization_id", "workspace_id", "document_id",
                "version_id", "conversation_id",
            }:
                raise SqlToolError(
                    "id columns are UUIDs - MAX/MIN do not work on UUID. To "
                    "get the latest row use: ORDER BY created_at DESC LIMIT 1."
                )
    for node in tree.walk():
        if isinstance(node, _BLOCKED_STATEMENT_TYPES):
            raise SqlToolError(
                f"Only SELECT statements are allowed (found {type(node).__name__})"
            )
        if isinstance(node, exp.Select) and node.args.get("into"):
            # SELECT INTO creates a table from the query — sqlglot parses it
            # as a plain Select, so it must be rejected explicitly.
            raise SqlToolError("SELECT INTO is not allowed (read-only queries only)")
        if isinstance(node, exp.Table):
            name = (node.name or "").lower()
            db = (node.db or "").lower()
            if db and db != "public":
                raise SqlToolError(
                    f"Cross-database/table references are not allowed: {node.sql()}"
                )
            if name not in SCOPED_VIEWS:
                raise SqlToolError(
                    f"Table {name!r} is not accessible. Allowed views: "
                    f"{', '.join(sorted(SCOPED_VIEWS))}"
                )
            parent_alias = node.alias or name
            alias_to_view[parent_alias.lower()] = name

    # Column allowlist: every referenced column must exist on its view.
    # Unqualified columns must exist on at least one view — except output
    # aliases (count(*) AS n … ORDER BY n) and star projections.
    defined_aliases = {
        (a.alias or "").lower()
        for a in tree.find_all(exp.Alias)
        if getattr(a, "alias", None)
    }
    for node in tree.walk():
        if not isinstance(node, exp.Column):
            continue
        col = (node.name or "").strip('"').lower()
        if not col or col == "*":
            continue
        qualifier = (node.table or "").strip('"').lower()
        if qualifier and qualifier in alias_to_view:
            view = alias_to_view[qualifier]
            if col not in [c.lower() for c in SCOPED_VIEWS[view]]:
                raise SqlToolError(
                    f"Column {qualifier}.{col} is not accessible "
                    f"(view {view} exposes: {', '.join(SCOPED_VIEWS[view])})"
                )
        elif qualifier:
            raise SqlToolError(f"Unknown table alias {qualifier!r}")
        elif col in defined_aliases:
            continue  # an output alias from this statement (e.g. ORDER BY n)
        elif not any(col in [c.lower() for c in cols] for cols in SCOPED_VIEWS.values()):
            raise SqlToolError(f"Column {col!r} is not accessible in any scoped view")

    # Fetch one row BEYOND the cap: a 51st row proves the result was cut,
    # so truncation is reported truthfully instead of silently dropping
    # rows the model believes it saw completely.
    wrapped = f"SELECT * FROM ({sql}) AS _q LIMIT {_MAX_ROWS + 1}"
    return wrapped


def _uuid_literal(value) -> str:
    """Inline a server-generated UUID into view DDL. The only values that
    ever reach here are org/workspace/user IDs from the conversation row —
    validated to be UUID-shaped before interpolation."""
    import uuid as _uuid

    s = str(value)
    _uuid.UUID(s)  # raises on non-UUID input — never interpolates arbitrary text
    return f"'{s}'::uuid"


def _view_definitions(params: dict) -> list[tuple[str, str]]:
    """Scoped temp-view DDL. Tenant predicates are baked in; the workspace
    filter mirrors retrieval semantics (workspace docs + org-global).

    Each view is DROPped and recreated on this session: pooled connections
    may carry temp views from an earlier request whose scope params differ —
    a stale view would leak the wrong tenant rows. Scope IDs are inlined as
    validated UUID literals (they are server-generated, never user text)."""
    org = _uuid_literal(params["org"])
    ws = _uuid_literal(params["ws"]) if params.get("ws") else None
    user = _uuid_literal(params["user_id"])
    # Workspace predicate mirrors retrieval.py exactly:
    # - workspace conversation → that workspace's documents PLUS org-global
    # - global conversation → org-global documents ONLY ("workspaceId" IS NULL).
    # A bare TRUE would expose every workspace's documents to a global
    # conversation — cross-workspace leakage the retrieval path forbids.
    ws_pred = (
        f'("workspaceId" = {ws} OR "workspaceId" IS NULL)' if ws
        else '"workspaceId" IS NULL'
    )
    doc_ws_pred = (
        ('(d."workspaceId" = ' + ws + ' OR d."workspaceId" IS NULL)') if ws
        else 'd."workspaceId" IS NULL'
    )
    ws_view_filter = f"AND id = {ws}" if ws else f'AND "userId" = {user}'
    return [
        ("scoped_users",
         'SELECT id, name, role::text AS role, "createdAt" AS created_at FROM users '
         f"WHERE id = {user}"),
        ("scoped_organization",
         'SELECT id, name, "createdAt" AS created_at FROM organizations '
         f"WHERE id = {org}"),
        ("scoped_workspaces",
         'SELECT id, name, "organizationId" AS organization_id, "userId" AS user_id, '
         'is_deleted, "createdAt" AS created_at '
         "FROM workspaces "
         'WHERE "organizationId" = ' + org + " AND is_deleted = FALSE "
         + ws_view_filter),
        ("scoped_documents",
         'SELECT id, document_name, scope::text AS scope, "workspaceId" AS workspace_id, '
         '"organizationId" AS organization_id, "createdAt" AS created_at FROM documents '
         'WHERE "organizationId" = ' + org + " AND " + ws_pred),
        ("scoped_document_versions",
         'SELECT v."versionId" AS version_id, v."documentId" AS document_id, '
         'v.status::text AS status, v."mediaType"::text AS media_type, '
         'v."fileSize" AS file_size, v."createdAt" AS created_at '
         "FROM document_versions v "
         "JOIN documents d ON d.id = v.\"documentId\" "
         'WHERE d."organizationId" = ' + org + " AND " + doc_ws_pred),
        ("scoped_chat_conversations",
         'SELECT id, title, workspace_id, user_id, is_archived, "createdAt" AS created_at '
         "FROM chat_conversations "
         f"WHERE organization_id = {org} "
         f"AND user_id = {user} AND is_deleted = FALSE "
         + (f"AND workspace_id = {ws}" if ws else "")),
    ]


@dataclass
class SqlToolResult:
    rows: list[dict] = field(default_factory=list)
    truncated: bool = False
    row_count: int = 0


def run_scoped_query(
    session_factory: Callable,
    raw_sql: str,
    *,
    organization_id,
    workspace_id,
    user_id,
) -> SqlToolResult:
    """Validate + execute the model's SQL against per-request scoped views.

    Views are created as TEMP objects on this one session (they die with the
    connection). The actual query runs in a READ ONLY transaction with a
    statement timeout."""
    wrapped = validate_sql(raw_sql)
    params = {
        "org": str(organization_id),
        "ws": str(workspace_id) if workspace_id else None,
        "user": str(user_id),
        "user_id": str(user_id),
    }

    db = session_factory()
    try:
        # ONE transaction = ONE pooled connection. Temp views live per
        # connection: a commit between view DDL and the SELECT would release
        # the connection back to the pool and the SELECT could land on a
        # different one (relation "scoped_users" does not exist). View DDL
        # runs read-write, then the guards flip the same transaction read-only
        # (SET LOCAL applies to subsequent statements) before the SELECT.
        with db.begin():
            for name, ddl in _view_definitions(params):
                db.execute(text(f"DROP VIEW IF EXISTS {name}"))
                db.execute(text(f"CREATE TEMP VIEW {name} AS {ddl}"))
            db.execute(text(f"SET LOCAL statement_timeout = {_STATEMENT_TIMEOUT_MS}"))
            # transaction_read_only (NOT default_transaction_read_only): the
            # latter only seeds FUTURE transactions — the current one stays
            # read-write (verified empirically: CREATE TABLE succeeds). The
            # transaction-scoped GUC actually flips this transaction's mode,
            # so the model-generated SELECT is database-enforced read-only.
            db.execute(text("SET LOCAL transaction_read_only = on"))
            rows = db.execute(text(wrapped)).mappings().all()
    finally:
        db.close()

    # The 51st row (if present) exists only to prove truncation.
    truncated = len(rows) > _MAX_ROWS
    if truncated:
        rows = rows[:_MAX_ROWS]

    result_rows: list[dict] = []
    total_chars = 0
    for row in rows:
        cleaned = {}
        for key, value in row.items():
            if value is None:
                cleaned[key] = None
                continue
            sval = str(value)
            if len(sval) > _MAX_CELL_CHARS:
                sval = sval[: _MAX_CELL_CHARS - 1] + "…"
            cleaned[key] = sval
        cell_chars = sum(len(str(v)) for v in cleaned.values())
        if total_chars + cell_chars > _MAX_RESULT_CHARS:
            # Character-budget truncation compounds with row-count
            # truncation: either way the model did not see every row.
            truncated = True
            break
        total_chars += cell_chars
        result_rows.append(cleaned)

    return SqlToolResult(rows=result_rows, truncated=truncated, row_count=len(rows))
