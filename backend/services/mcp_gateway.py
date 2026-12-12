"""Bridge between a user's MCP config and the agentic RAG loop.

Tool schemas are cached per user and config for a short TTL. Cache hits do
not connect to MCP servers until the agent selects one of their tools.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from services.mcp_client import McpError, McpServerClient, McpToolError
from services.mcp_service import McpConfig, McpServerSpec

logger = logging.getLogger("app.services.mcp_gateway")

_OPENAI_NAME_RE = re.compile(r"[^A-Za-z0-9_-]")
_MAX_OPENAI_NAME = 64
_TOOL_CATALOG_TTL_SECONDS = 300.0
_TOOL_DISCOVERY_FAILURE_COOLDOWN_SECONDS = 30.0
_TOOL_CATALOG_CACHE_LIMIT = 512
_MAX_RELEVANT_TOOLS = 12
_MCP_DISCOVERY_WORKERS = 4
_TOOL_CATALOG_CACHE: OrderedDict[
    tuple[str, str], tuple[float, list[dict[str, Any]]]
] = OrderedDict()
_TOOL_DISCOVERY_FAILURES: OrderedDict[
    tuple[str, str], tuple[float, str]
] = OrderedDict()
_TOOL_CATALOG_LOCK = threading.RLock()
_QUERY_STOPWORDS = {
    "a", "an", "and", "are", "can", "could", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "me", "of", "on", "or", "please", "show",
    "tell", "that", "the", "this", "to", "was", "what", "when", "where",
    "which", "who", "with", "would",
}
_QUERY_ALIASES = {
    "pr": {"pull", "request"},
    "prs": {"pull", "requests"},
    "ticket": {"issue"},
    "tickets": {"issues"},
    "repo": {"repository"},
    "repos": {"repositories"},
}

# Tokens that carry no tool-selection signal on their own ("can you help me
# with this?" has no specific topic). When every remaining query token is
# generic, the semantic fallback must NOT run — embedding similarity would
# pick an arbitrary server for an arbitrary request.
_GENERIC_REQUEST_TOKENS = frozenset({
    "help", "assist", "support", "anything", "something", "everything",
    "stuff", "things", "work", "works", "using", "use", "you", "your",
    "give", "need", "want", "know", "sure", "okay",
})

def _cosine_distance(a: list[float], b: list[float]) -> float | None:
    if not a or not b or len(a) != len(b):
        return None
    dot = norm_a = norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return None
    return 1.0 - (dot / ((norm_a ** 0.5) * (norm_b ** 0.5)))


def _tokens(text: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-z0-9]+", text.casefold())
        if token not in _QUERY_STOPWORDS
    }


def _query_tokens(query: str) -> set[str]:
    result = _tokens(query)
    for token in tuple(result):
        result.update(_QUERY_ALIASES.get(token, ()))
    return result


def _catalog_key(
    cache_key: str,
    spec: McpServerSpec,
    policy: str,
    max_tools: int,
    read_only_tool_allowlist: frozenset[str],
    read_only_unannotated_tool_allowlist: frozenset[str],
) -> tuple[str, str]:
    headers_hash = hashlib.sha256(
        json.dumps(sorted(spec.headers.items()), separators=(",", ":")).encode()
    ).hexdigest()
    payload = json.dumps(
        {
            "server": spec.name,
            "url": spec.url,
            "transport": spec.transport,
            "headers_hash": headers_hash,
            "policy": policy,
            "max_tools": max_tools,
            "read_only_tool_allowlist": sorted(read_only_tool_allowlist),
            "read_only_unannotated_tool_allowlist": sorted(read_only_unannotated_tool_allowlist),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return cache_key, hashlib.sha256(payload).hexdigest()


def _cached_catalog(key: tuple[str, str]) -> list[dict[str, Any]] | None:
    now = time.monotonic()
    with _TOOL_CATALOG_LOCK:
        for expired_key in [
            cached_key for cached_key, (expiry, _) in _TOOL_CATALOG_CACHE.items()
            if expiry <= now
        ]:
            del _TOOL_CATALOG_CACHE[expired_key]
        cached = _TOOL_CATALOG_CACHE.get(key)
        if cached is None:
            return None
        _TOOL_CATALOG_CACHE.move_to_end(key)
        return deepcopy(cached[1])


def _store_catalog(
    key: tuple[str, str],
    entries: list[dict[str, Any]],
    ttl_seconds: float,
) -> None:
    catalog = [
        {name: deepcopy(value) for name, value in entry.items() if name != "client"}
        for entry in entries
    ]
    with _TOOL_CATALOG_LOCK:
        # No lower clamp: a non-positive TTL means "already expired"
        # (tests / explicit invalidation). Production values come from
        # AIConfig.mcp_catalog_ttl_seconds, which clamps to >= 1 itself.
        _TOOL_CATALOG_CACHE[key] = (
            time.monotonic() + float(ttl_seconds),
            catalog,
        )
        _TOOL_CATALOG_CACHE.move_to_end(key)
        while len(_TOOL_CATALOG_CACHE) > _TOOL_CATALOG_CACHE_LIMIT:
            _TOOL_CATALOG_CACHE.popitem(last=False)


def _cached_discovery_failure(key: tuple[str, str]) -> str | None:
    now = time.monotonic()
    with _TOOL_CATALOG_LOCK:
        for failed_key in [
            failed_key
            for failed_key, (expiry, _) in _TOOL_DISCOVERY_FAILURES.items()
            if expiry <= now
        ]:
            del _TOOL_DISCOVERY_FAILURES[failed_key]
        cached = _TOOL_DISCOVERY_FAILURES.get(key)
        if cached is None:
            return None
        _TOOL_DISCOVERY_FAILURES.move_to_end(key)
        return cached[1]


def _store_discovery_failure(key: tuple[str, str], error: str) -> None:
    with _TOOL_CATALOG_LOCK:
        _TOOL_DISCOVERY_FAILURES[key] = (
            time.monotonic() + _TOOL_DISCOVERY_FAILURE_COOLDOWN_SECONDS,
            error[:160],
        )
        _TOOL_DISCOVERY_FAILURES.move_to_end(key)
        while len(_TOOL_DISCOVERY_FAILURES) > _TOOL_CATALOG_CACHE_LIMIT:
            _TOOL_DISCOVERY_FAILURES.popitem(last=False)


def _clear_tool_catalog_cache() -> None:
    with _TOOL_CATALOG_LOCK:
        _TOOL_CATALOG_CACHE.clear()
        _TOOL_DISCOVERY_FAILURES.clear()


class McpToolBridge:
    """Per-turn MCP tool surface. `healthy` is False when no server could be
    reached — the agent then runs exactly as without MCP. A server whose
    calls fail repeatedly is circuit-broken: its remaining tools stop being
    offered to the model mid-turn (one dead server must not burn the loop's
    iteration budget)."""

    _FAILURE_LIMIT = 3

    def __init__(
        self,
        entries: list[dict[str, Any]],
        clients: list[McpServerClient],
        failures: list[str],
        tool_timeout: float,
        *,
        server_specs: dict[str, McpServerSpec] | None = None,
        connect_timeout: float = 6.0,
        policy: str = "read_only",
        discovered_tools: set[str] | None = None,
        read_only_tool_allowlist: frozenset[str] = frozenset(),
        read_only_unannotated_tool_allowlist: frozenset[str] = frozenset(),
        embed_fn=None,
        embed_batch_fn=None,
        embedding_loader=None,
        seed_query_embedding: list[float] | None = None,
        semantic_distance: float = 0.72,
        deadline: float | None = None,
        cancel_event=None,
    ) -> None:
        # entries: [{"openai_name", "server", "tool", "description", "input_schema"}]
        # Collision fail-closed: two distinct raw identities must never
        # share an OpenAI name (a shared name would silently alias one
        # tool's dispatch to another). Names carry a raw-identity digest so
        # this is defensive — but if a duplicate still appears, the
        # conflicting name is dropped from the surface entirely.
        by_identity: dict[tuple[str, str], dict[str, Any]] = {}
        seen_names: dict[str, tuple[str, str]] = {}
        conflicting: set[str] = set()
        for entry in entries:
            identity = (str(entry.get("server") or ""), str(entry.get("tool") or ""))
            name = entry.get("openai_name")
            if name in seen_names and seen_names[name] != identity:
                conflicting.add(name)
            seen_names[name] = identity
            by_identity.setdefault(identity, entry)
        kept: list[dict[str, Any]] = [
            entry
            for entry in by_identity.values()
            if entry.get("openai_name") not in conflicting
        ]
        if conflicting:
            logger.warning(
                "MCP tool name collision — dropping conflicting entries %s "
                "(names must be unique per raw server/tool identity)",
                sorted(conflicting),
            )
        self.entries = kept
        self.catalog_truncated = False
        self._clients = list(clients)
        self._clients_by_server: dict[str, McpServerClient] = {}
        for entry in kept:
            client = entry.get("client")
            if client is not None:
                self._clients_by_server[entry["server"]] = client
        self.failures = failures  # human-readable per-server connection failures
        self._tool_timeout = tool_timeout
        self._connect_timeout = connect_timeout
        self._policy = policy
        self._server_specs = server_specs or {}
        # Absolute turn budget + cancellation, propagated to every client
        # this bridge opens (discovery and lazy per-server reconnects).
        self._deadline = deadline
        self._cancel_event = cancel_event
        self._by_name = {e["openai_name"]: e for e in kept}
        self._validated_tools = set(discovered_tools or ())
        self._validated_tools.update(
            name for name, entry in self._by_name.items() if entry.get("client") is not None
        )
        self._server_call_failures: dict[str, int] = {}
        self._disabled_tools: set[str] = set()
        self._offered_tools: set[str] | None = None
        self._embed_fn = embed_fn
        self._embed_batch_fn = embed_batch_fn
        # Request-path reader for PERSISTENT tool embeddings (DB) — never a
        # writer. Seed: an already-computed query vector (semantic-cache
        # probe) to avoid one redundant embed per turn.
        self._embedding_loader = embedding_loader
        self._seed_query_embedding = seed_query_embedding
        self._semantic_distance = max(0.0, min(1.0, float(semantic_distance)))
        # Per-request embedding cache for the semantic tool fallback (bridge
        # lifetime = one request/turn).
        self._query_embedding_cache: list[float] | None = None
        self._embed_query_lock = threading.Lock()
        self._read_only_tool_allowlist = read_only_tool_allowlist
        self._read_only_unannotated_tool_allowlist = (
            read_only_unannotated_tool_allowlist
        )

    # -- surface for the agent loop -----------------------------------------

    @property
    def healthy(self) -> bool:
        return bool(self.entries)

    @property
    def server_names(self) -> list[str]:
        """Servers contributing tools to the current exposed MCP surface."""
        return sorted({e["server"] for e in self.entries})

    @property
    def configured_server_names(self) -> list[str]:
        """All servers in the active MCP configuration."""
        return sorted(self._server_specs)

    @property
    def policy(self) -> str:
        """The MCP tool exposure policy currently applied."""
        return self._policy

    def routing_catalog(self) -> list[dict[str, str]]:
        """Return tools currently available on the exposed MCP surface."""
        return [
            {
                "server": entry["server"],
                "name": entry["tool"],
                "description": entry["description"][:160],
            }
            for entry in self.entries
            if (
                self._server_call_failures.get(entry["server"], 0)
                < self._FAILURE_LIMIT
                and entry["openai_name"] not in self._disabled_tools
            )
        ]

    def relevant_catalog(self, query: str | None = None) -> list[dict[str, str]]:
        """routing_catalog filtered by the same strong-match rule that
        openai_tools applies. The router must never route to a tool the
        agent will not be offered — routing to an uncallable tool makes the
        turn degrade to built-ins despite the router's mcp decision."""
        catalog = self.routing_catalog()
        if not (query and query.strip()):
            return catalog
        query_terms = _query_tokens(query)
        if not query_terms:
            return catalog
        ranked: list[tuple[int, str, dict[str, str]]] = []
        for item in catalog:
            name_terms = _tokens(item["name"])
            description_terms = _tokens(item["description"])
            score = (
                4 * len(query_terms & name_terms)
                + 2 * len(query_terms & description_terms)
            )
            if score >= 4:
                ranked.append((score, item["name"], item))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [item for _, _, item in ranked[:_MAX_RELEVANT_TOOLS]]

    def openai_tools(self, query: str | None = None) -> list[dict]:
        entries = [
            entry
            for entry in self.entries
            if (
                self._server_call_failures.get(entry["server"], 0) < self._FAILURE_LIMIT
                and entry["openai_name"] not in self._disabled_tools
            )
        ]

        if query and query.strip():
            query_terms = _query_tokens(query)
            if query_terms:
                ranked: list[tuple[int, str, dict[str, Any]]] = []
                for entry in entries:
                    name_terms = _tokens(entry["tool"])
                    description_terms = _tokens(entry["description"])
                    schema_terms = _tokens(
                        json.dumps(entry.get("input_schema") or {}, sort_keys=True)
                    )
                    score = (
                        4 * len(query_terms & name_terms)
                        + 2 * len(query_terms & description_terms)
                        + len(query_terms & schema_terms)
                    )
                    # Strong matches only: a weak lexical overlap is how
                    # irrelevant tool schemas get offered and the model picks
                    # the wrong tool. A query with no strong match offers no
                    # MCP tools at all (the agent falls back to built-ins).
                    if score >= 4:
                        ranked.append((score, entry["openai_name"], entry))
                ranked.sort(key=lambda item: (-item[0], item[1]))
                strong = [entry for _, _, entry in ranked[:_MAX_RELEVANT_TOOLS]]
                if strong:
                    entries = strong
                else:
                    # Semantic fallback: lexical matching cannot bridge
                    # technical queries ("what is cdn?", "what is azure?")
                    # whose tokens never appear in a tool's name or
                    # description — yet those are exactly the questions a
                    # connected documentation server answers. Rank by
                    # embedding similarity (descriptions embedded once and
                    # memoized; the query embedding is one call, the same
                    # one retrieval pays — or reuses the seeded vector when
                    # one was supplied). No embed_fn AND no seed → no
                    # fallback.
                    entries = self._semantic_tool_fallback(query, entries)
            else:
                entries = entries[:_MAX_RELEVANT_TOOLS]
        else:
            entries = entries[:_MAX_RELEVANT_TOOLS]

        # Union, not overwrite: each loop iteration filters schemas against
        # the current query, but a tool offered earlier in the turn must
        # remain callable when the model re-issues it (otherwise a re-call
        # raises "Unknown or unavailable MCP tool" as a spurious failure).
        offered = {entry["openai_name"] for entry in entries}
        if self._offered_tools is None:
            self._offered_tools = offered
        else:
            self._offered_tools |= offered
        return [
            {
                "type": "function",
                "function": {
                    "name": entry["openai_name"],
                    "description": entry["description"],
                    "parameters": entry["input_schema"],
                },
            }
            for entry in entries
        ]
    def _semantic_tool_fallback(
        self, query: str, entries: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if not entries:
            return []
        # A seeded query vector (already embedded upstream, e.g. by the
        # semantic-cache probe) is honoured even without an embed_fn;
        # without either there is nothing to rank with.
        if self._embed_fn is None and self._seed_query_embedding is None:
            return []
        specific = _query_tokens(query) - _GENERIC_REQUEST_TOKENS
        if not specific:
            # No tool-selection signal in the query — offering tools by
            # embedding similarity would pick an arbitrary server.
            return []
        # One embed per DISTINCT query, memoized per bridge (the bridge is
        # per-request): the same tool_query is re-filtered on every loop
        # iteration. A caller-provided seed (the semantic-cache probe's
        # query vector, when tool_query == query) avoids even that one call.
        with self._embed_query_lock:
            if self._query_embedding_cache is None:
                if self._seed_query_embedding is not None:
                    self._query_embedding_cache = self._seed_query_embedding
                else:
                    try:
                        self._query_embedding_cache = self._embed_fn(query)
                    except Exception:  # noqa: BLE001 — best-effort surface
                        logger.warning("MCP semantic tool fallback embed failed", exc_info=True)
                        self._query_embedding_cache = []
        query_vector = self._query_embedding_cache
        if not query_vector:
            return []
        # PERSISTENT DB READ — never embed at request time (see the
        # McpToolEmbedding model contract): tools without stored embeddings
        # are simply not semantically ranked; they remain reachable through
        # lexical matching and direct model choice. The stored vectors are
        # keyed by (user, model) and cover the user's whole catalogue —
        # description changes are reconciled only by a save/re-toggle.
        if self._embedding_loader is None:
            return []
        stored = self._embedding_loader() or {}
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for entry in entries:
            vector = stored.get(entry["openai_name"])
            distance = (
                _cosine_distance(query_vector, vector) if vector else None
            )
            if distance is not None and distance <= self._semantic_distance:
                scored.append((distance, entry["openai_name"], entry))
        scored.sort(key=lambda item: (item[0], item[1]))
        return [entry for _, _, entry in scored[:_MAX_RELEVANT_TOOLS]]

    def knows(self, openai_name: str) -> bool:
        entry = self._by_name.get(openai_name)
        if (
            entry is None
            or openai_name in self._disabled_tools
            or (self._offered_tools is not None and openai_name not in self._offered_tools)
        ):
            return False
        return self._server_call_failures.get(entry["server"], 0) < self._FAILURE_LIMIT

    def call(self, openai_name: str, arguments: dict) -> str:
        """Execute one MCP tool by its OpenAI-facing name. Raises McpToolError
        when the server reports a failure — the agent loop feeds that back to
        the model as a recoverable error."""
        entry = self._by_name.get(openai_name)
        if (
            entry is None
            or openai_name in self._disabled_tools
            or (self._offered_tools is not None and openai_name not in self._offered_tools)
        ):
            raise McpToolError(f"Unknown or unavailable MCP tool {openai_name!r}")
        try:
            server = entry["server"]
            client = self._clients_by_server.get(server)
            if client is None:
                client = self._connect_server(server)
            if self._policy == "read_only" and openai_name not in self._validated_tools:
                self._refresh_cached_tool(entry, client)
            return client.call_tool(entry["tool"], arguments)
        except McpToolError:
            # Tool-level failure (the server executed the tool and reported
            # isError): pass the tool's REAL error text through to the model
            # — never replace it with a generic wrapper — while still
            # counting the failure against the server circuit breaker.
            self._record_server_failure(entry["server"])
            raise
        except (McpError, OSError) as exc:
            self._record_server_failure(entry["server"])
            raise McpToolError(
                f"MCP server {entry['server']!r} could not execute the selected tool: "
                f"{str(exc)[:200]}"
            ) from exc

    def _record_server_failure(self, server: str) -> None:
        self._server_call_failures[server] = self._server_call_failures.get(server, 0) + 1

    def _connect_server(self, server: str) -> McpServerClient:
        spec = self._server_specs.get(server)
        if spec is None:
            raise McpToolError(f"No active MCP configuration for server {server!r}")
        client = McpServerClient(
            url=spec.url,
            headers=dict(spec.headers),
            transport=spec.transport,
            connect_timeout=self._connect_timeout,
            call_timeout=self._tool_timeout,
            deadline=self._deadline,
            cancel_event=self._cancel_event,
        )
        try:
            client.connect()
        except (McpError, OSError):
            client.close()
            raise
        self._clients.append(client)
        self._clients_by_server[server] = client
        return client

    def _refresh_cached_tool(
        self, entry: dict[str, Any], client: McpServerClient,
    ) -> None:
        tools = client.list_tools()
        current = next((tool for tool in tools if tool.get("name") == entry["tool"]), None)
        annotations = (current or {}).get("annotations") or {}
        spec = self._server_specs.get(entry["server"])

        if (
            current is None
            or spec is None
            or not _is_read_only_tool_allowed(
                spec,
                current,
                self._read_only_tool_allowlist,
                self._read_only_unannotated_tool_allowlist,
            )
        ):
            self._disabled_tools.add(entry["openai_name"])
            raise McpToolError(
                f"MCP tool {entry['tool']!r} is no longer available as read-only"
            )
        description, schema = _tool_definition(current, entry["server"])
        if description != entry["description"] or schema != entry["input_schema"]:
            entry["description"] = description
            entry["input_schema"] = schema
            self._validated_tools.add(entry["openai_name"])
            raise McpToolError(
                f"MCP tool {entry['tool']!r} changed; refreshed its schema, retry the call"
            )
        self._validated_tools.add(entry["openai_name"])

    def describe_call(self, openai_name: str, arguments: dict) -> dict:
        """Audit metadata for a MCP tool call step."""
        entry = self._by_name.get(openai_name)
        return {
            "tool": "mcp",
            "mcp_server": entry["server"] if entry else None,
            "mcp_tool": entry["tool"] if entry else openai_name,
            "arguments": arguments,
        }

    def close(self) -> None:
        for c in {id(client): client for client in self._clients}.values():
            c.close()


def _openai_tool_name(server: str, tool: str) -> str:
    """Sanitized, collision-proof OpenAI function name for an MCP tool.

    OpenAI requires ^[A-Za-z0-9_-]{1,64}$. Sanitization alone is NOT
    uniqueness: ("a", "b_c") and ("a_b", "c") both sanitize to
    "mcp_a_b_c", and a shared name would silently alias two different
    tools. Every name therefore carries a short digest of the RAW
    (server, tool) identity — two different tools can never share an
    OpenAI name. Long names truncate before the digest, staying within
    the 64-character cap."""
    base = _OPENAI_NAME_RE.sub("_", f"mcp_{server}_{tool}").strip("_-")
    digest = hashlib.sha1(f"{server}\x00{tool}".encode("utf-8")).hexdigest()[:8]
    if len(base) <= _MAX_OPENAI_NAME - 9:
        return f"{base}_{digest}"
    return f"{base[: _MAX_OPENAI_NAME - 9]}_{digest}"


def _tool_definition(tool: dict[str, Any], server_name: str) -> tuple[str, dict[str, Any]]:
    description = tool.get("description")
    if not isinstance(description, str) or not description.strip():
        description = f"MCP tool {tool['name']!r}"

    scope = (
        "This tool supports only the operation described by its tool name, "
        "description, and input schema."
    )
    if "deepwiki" in server_name.casefold():
        scope += " DeepWiki tools provide repository documentation and codebase research only."

    schema = tool.get("inputSchema")
    if not isinstance(schema, dict) or schema.get("type") != "object":
        schema = {"type": "object", "properties": {}}
    return f"{description.strip()} {scope}"[:500], deepcopy(schema)


def _read_only_allowlist_id(spec: McpServerSpec, tool_name: str) -> str:
    parsed = urlsplit(spec.url)
    endpoint = urlunsplit((
        parsed.scheme.casefold(),
        parsed.netloc.casefold(),
        parsed.path.rstrip("/") or "/",
        parsed.query,
        "",
    ))
    return f"{endpoint}::{tool_name}"


def _normalize_read_only_allowlist_id(value: str) -> str:
    endpoint, separator, tool_name = value.strip().rpartition("::")
    if not separator or not endpoint or not tool_name:
        return ""
    try:
        parsed = urlsplit(endpoint)
    except ValueError:
        return ""
    normalized_endpoint = urlunsplit((
        parsed.scheme.casefold(),
        parsed.netloc.casefold(),
        parsed.path.rstrip("/") or "/",
        parsed.query,
        "",
    ))
    return f"{normalized_endpoint}::{tool_name}"


def _is_read_only_tool_allowed(
    spec: McpServerSpec,
    tool: dict[str, Any],
    allowlist: frozenset[str],
    unannotated_allowlist: frozenset[str],
) -> bool:
    tool_name = str(tool["name"])
    allowlist_id = _read_only_allowlist_id(spec, tool_name)

    # Every tool must be explicitly approved.
    if allowlist_id not in allowlist:
        return False

    annotations = tool.get("annotations") or {}

    # Never expose destructive tools under read_only.
    if annotations.get("destructiveHint") is True:
        return False

    hint = annotations.get("readOnlyHint")

    # Normal case: server explicitly confirms read-only.
    if hint is True:
        return True

    # Exception: manually reviewed tools with missing annotations.
    return (
        hint is None
        and allowlist_id in unannotated_allowlist
    )

def build_mcp_bridge(
    config: McpConfig | None,
    *,
    connect_timeout: float = 6.0,
    tool_timeout: float = 30.0,
    max_tools: int = 64,
    policy: str = "read_only",
    cache_key: str | None = None,
    read_only_tool_allowlist: frozenset[str] | set[str] = frozenset(),
    read_only_unannotated_tool_allowlist: frozenset[str] = frozenset(),
    catalog_ttl_seconds: float | None = None,
    embed_fn=None,
    embed_batch_fn=None,
    embedding_loader=None,
    seed_query_embedding: list[float] | None = None,
    semantic_distance: float = 0.72,
    deadline: float | None = None,
    cancel_event=None,
) -> McpToolBridge:
    """Load cached per-server tool catalogues and discover uncached servers.

    Under ``read_only``, a tool must be explicitly allowlisted by the
    application using ``<server-url>::<tool-name>`` and marked read-only by
    the server. Server annotations alone never grant permission. ``all`` is
    an explicit operator opt-in that exposes every discovered tool.

    `deadline` (absolute time.monotonic()) and `cancel_event` bound every
    connection this build opens, and are remembered by the bridge for lazy
    per-server reconnects during the turn.
    """
    if policy not in {"read_only", "all"}:
        raise ValueError(f"Unsupported MCP tool policy {policy!r}")
    if not config or not config.servers:
        return McpToolBridge(entries=[], clients=[], failures=[], tool_timeout=tool_timeout, policy=policy)

    normalized_allowlist = frozenset(
        normalized
        for normalized in (
            _normalize_read_only_allowlist_id(value)
            for value in read_only_tool_allowlist
        )
        if normalized
    )
    normalized_unannotated_allowlist = frozenset(
        normalized
        for normalized in (
            _normalize_read_only_allowlist_id(value)
            for value in read_only_unannotated_tool_allowlist
        )
        if normalized
    )
    server_specs = {spec.name: spec for spec in config.servers}

    if policy == "read_only" and not normalized_allowlist:
        logger.info("MCP read_only policy has no application allowlist; exposing no tools")
        return McpToolBridge(
            entries=[],
            clients=[],
            failures=[],
            tool_timeout=tool_timeout,
            server_specs=server_specs,
            policy=policy,
        )

    server_specs = {spec.name: spec for spec in config.servers}
    entries: list[dict[str, Any]] = []
    clients: list[McpServerClient] = []
    failures: list[str] = []
    discovery_targets: list[tuple[McpServerSpec, tuple[str, str] | None]] = []
    ordered_specs = sorted(config.servers, key=lambda item: item.name.casefold())
    # Set when the catalogue stops early (tool cap reached on either the
    # cached or the discovered path) — a partial catalogue must never be
    # treated as a complete basis for pruning stored per-tool embeddings.
    stop_discovery = False

    for spec in ordered_specs:
        key = (
            _catalog_key(
                cache_key,
                spec,
                policy,
                max_tools,
                normalized_allowlist,
                normalized_unannotated_allowlist,
            )
            if cache_key
            else None
        )
        cached = _cached_catalog(key) if key is not None else None
        if cached is not None:
            entries.extend(cached[:max(0, max_tools - len(entries))])
            logger.debug("MCP tool catalogue cache hit for server %r", spec.name)
            if len(entries) >= max_tools:
                # The cached path stopped at the tool cap too: remaining
                # servers' tools were never added — the catalogue is partial.
                stop_discovery = True
                break
            continue
        cached_failure = _cached_discovery_failure(key) if key is not None else None
        if cached_failure is not None:
            failures.append(f"{spec.name}: discovery cooldown ({cached_failure})")
            continue
        discovery_targets.append((spec, key))

    opened_clients: list[McpServerClient] = []
    opened_clients_lock = threading.Lock()

    def discover_server(
        spec: McpServerSpec,
    ) -> tuple[McpServerClient | None, list[dict[str, Any]], Exception | None]:
        if cancel_event is not None and cancel_event.is_set():
            return None, [], McpError("MCP discovery cancelled by the caller")
        if deadline is not None and time.monotonic() >= deadline:
            return None, [], McpError("MCP discovery exceeded the turn deadline")
        client = McpServerClient(
            url=spec.url,
            headers=dict(spec.headers),
            transport=spec.transport,
            connect_timeout=connect_timeout,
            call_timeout=tool_timeout,
            deadline=deadline,
            cancel_event=cancel_event,
        )
        keep_open = False
        try:
            client.connect()
            tools = client.list_tools()
        except (McpError, OSError) as exc:
            return None, [], exc
        else:
            with opened_clients_lock:
                opened_clients.append(client)
            keep_open = True
            return client, tools, None
        finally:
            if not keep_open:
                client.close()

    worker_count = max(1, min(_MCP_DISCOVERY_WORKERS, len(discovery_targets)))
    for offset in range(0, len(discovery_targets), worker_count):
        batch = discovery_targets[offset:offset + worker_count]
        try:
            with ThreadPoolExecutor(max_workers=len(batch)) as executor:
                results = list(executor.map(
                    lambda target: discover_server(target[0]), batch
                ))
        except BaseException:
            for opened_client in opened_clients:
                opened_client.close()
            raise

        for result_index, ((spec, key), (client, tools, error)) in enumerate(
            zip(batch, results)
        ):
            if len(entries) >= max_tools:
                if client is not None:
                    client.close()
                for remaining_client, _, _ in results[result_index + 1:]:
                    if remaining_client is not None:
                        remaining_client.close()
                logger.warning("MCP tool cap %d reached; ignoring remaining tools", max_tools)
                stop_discovery = True
                break
            if error is not None:
                logger.warning("MCP server %r (%s) unavailable: %s", spec.name, spec.url, error)
                failures.append(f"{spec.name}: {str(error)[:160]}")
                if key is not None:
                    _store_discovery_failure(key, str(error))
                continue
            if client is None:
                continue

            server_entries: list[dict[str, Any]] = []
            skipped_tools = 0
            for tool in sorted(tools, key=lambda item: str(item["name"]).casefold()):
                if policy == "read_only":
                    if not _is_read_only_tool_allowed(
                        spec,
                        tool,
                        normalized_allowlist,
                        normalized_unannotated_allowlist,
                    ):
                        skipped_tools += 1
                        continue
                description, schema = _tool_definition(tool, spec.name)
                server_entries.append({
                    "openai_name": _openai_tool_name(spec.name, tool["name"]),
                    "server": spec.name,
                    "tool": tool["name"],
                    "description": description.strip()[:500],
                    "input_schema": schema,
                })
            if skipped_tools:
                logger.info(
                    "MCP tool policy %r: %d tool(s) from %r excluded by the "
                    "application allowlist or read-only metadata",
                    policy, skipped_tools, spec.name,
                )

            if key is not None:
                _store_catalog(
                    key,
                    server_entries[:max_tools],
                    (
                        _TOOL_CATALOG_TTL_SECONDS
                        if catalog_ttl_seconds is None
                        else catalog_ttl_seconds
                    ),
                )
                with _TOOL_CATALOG_LOCK:
                    _TOOL_DISCOVERY_FAILURES.pop(key, None)

            remaining = max(0, max_tools - len(entries))
            selected_entries = server_entries[:remaining]
            if selected_entries:
                clients.append(client)
                for entry in selected_entries:
                    entry["client"] = client
                entries.extend(selected_entries)
            else:
                client.close()

            if len(entries) >= max_tools:
                logger.warning("MCP tool cap %d reached; ignoring remaining tools", max_tools)
                for remaining_client, _, _ in results[result_index + 1:]:
                    if remaining_client is not None:
                        remaining_client.close()
                stop_discovery = True
                break
        if stop_discovery:
            break

    if entries:
        logger.info(
            "MCP surface ready: %d tool(s) from servers %s (failures: %s)",
            len(entries), ", ".join(sorted({e["server"] for e in entries})),
            "; ".join(failures) if failures else "none",
        )

    bridge = McpToolBridge(
    entries=entries,
    clients=clients,
    failures=failures,
    tool_timeout=tool_timeout,
    server_specs=server_specs,
    connect_timeout=connect_timeout,
    policy=policy,
    read_only_tool_allowlist=normalized_allowlist,
    read_only_unannotated_tool_allowlist=normalized_unannotated_allowlist,
    embed_fn=embed_fn,
    embed_batch_fn=embed_batch_fn,
    embedding_loader=embedding_loader,
    seed_query_embedding=seed_query_embedding,
    semantic_distance=semantic_distance,
    deadline=deadline,
    cancel_event=cancel_event,
    )
    # Flag for downstream reconciliation (tool-embedding sync): a catalogue
    # that stopped at the tool cap is PARTIAL — pruning stored rows against
    # it would delete embeddings of tools that were simply never reached.
    bridge.catalog_truncated = stop_discovery
    return bridge


class McpBridgeLease:
    """Single-owner lifecycle wrapper for one MCP bridge.

    Exactly ONE lease owner closes a bridge, exactly once, on EVERY exit
    path — success, cache hit, build failure, cancellation or unexpected
    exception. close() is idempotent and thread-safe, so a lease held by
    the orchestrator composes safely with bridges that closed themselves.
    The underlying close performs protocol session termination where the
    servers support it (see McpServerClient.close)."""

    def __init__(self, bridge) -> None:
        self.bridge = bridge
        self._closed = False
        self._guard = threading.Lock()

    @property
    def healthy(self) -> bool:
        return bool(self.bridge is not None and self.bridge.healthy)

    def close(self) -> None:
        with self._guard:
            if self._closed:
                return
            self._closed = True
        if self.bridge is not None:
            try:
                self.bridge.close()
            except Exception as exc:  # noqa: BLE001 — cleanup must never raise
                logger.warning("MCP bridge close failed: %s", exc)

    def __enter__(self) -> "McpBridgeLease":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
