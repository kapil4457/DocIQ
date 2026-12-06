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

from services.mcp_client import McpError, McpServerClient, McpToolError
from services.mcp_service import McpConfig, McpServerSpec, get_active_mcp_config

logger = logging.getLogger("app.services.mcp_gateway")

_OPENAI_NAME_RE = re.compile(r"[^A-Za-z0-9_-]")
_MAX_OPENAI_NAME = 64
_TOOL_CATALOG_TTL_SECONDS = 300.0
_TOOL_CATALOG_CACHE_LIMIT = 512
_MAX_RELEVANT_TOOLS = 12
_MCP_DISCOVERY_WORKERS = 4
_TOOL_CATALOG_CACHE: OrderedDict[
    tuple[str, str], tuple[float, list[dict[str, Any]]]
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
    cache_key: str, config: McpConfig, policy: str, max_tools: int,
) -> tuple[str, str]:
    servers = []
    for spec in sorted(config.servers, key=lambda item: item.name.casefold()):
        headers = hashlib.sha256(
            json.dumps(sorted(spec.headers.items()), separators=(",", ":")).encode()
        ).hexdigest()
        servers.append({
            "name": spec.name,
            "url": spec.url,
            "transport": spec.transport,
            "headers_hash": headers,
        })
    payload = json.dumps(
        {"servers": servers, "policy": policy, "max_tools": max_tools},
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


def _store_catalog(key: tuple[str, str], entries: list[dict[str, Any]]) -> None:
    catalog = [
        {name: deepcopy(value) for name, value in entry.items() if name != "client"}
        for entry in entries
    ]
    with _TOOL_CATALOG_LOCK:
        _TOOL_CATALOG_CACHE[key] = (
            time.monotonic() + _TOOL_CATALOG_TTL_SECONDS,
            catalog,
        )
        _TOOL_CATALOG_CACHE.move_to_end(key)
        while len(_TOOL_CATALOG_CACHE) > _TOOL_CATALOG_CACHE_LIMIT:
            _TOOL_CATALOG_CACHE.popitem(last=False)


def _clear_tool_catalog_cache() -> None:
    with _TOOL_CATALOG_LOCK:
        _TOOL_CATALOG_CACHE.clear()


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
    ) -> None:
        # entries: [{"openai_name", "server", "tool", "description", "input_schema"}]
        self.entries = entries
        self._clients = list(clients)
        self._clients_by_server: dict[str, McpServerClient] = {}
        for entry in entries:
            client = entry.get("client")
            if client is not None:
                self._clients_by_server[entry["server"]] = client
        self.failures = failures  # human-readable per-server connection failures
        self._tool_timeout = tool_timeout
        self._connect_timeout = connect_timeout
        self._policy = policy
        self._server_specs = server_specs or {}
        self._by_name = {e["openai_name"]: e for e in entries}
        self._validated_tools = set(discovered_tools or ())
        self._validated_tools.update(
            name for name, entry in self._by_name.items() if entry.get("client") is not None
        )
        self._server_call_failures: dict[str, int] = {}
        self._disabled_tools: set[str] = set()
        self._offered_tools: set[str] | None = None

    # -- surface for the agent loop -----------------------------------------

    @property
    def healthy(self) -> bool:
        return bool(self.entries)

    @property
    def server_names(self) -> list[str]:
        return sorted({e["server"] for e in self.entries})

    def openai_tools(self, query: str | None = None) -> list[dict]:
        """OpenAI function-calling schemas for every discovered MCP tool on
        healthy servers. When the catalogue is large, a strong lexical match
        narrows schemas; ambiguous queries retain the full surface."""
        entries = [
            e for e in self.entries
            if (
                self._server_call_failures.get(e["server"], 0) < self._FAILURE_LIMIT
                and e["openai_name"] not in self._disabled_tools
            )
        ]
        if query and len(entries) > _MAX_RELEVANT_TOOLS:
            query_terms = _query_tokens(query)
            ranked: list[tuple[int, str, dict[str, Any]]] = []
            for entry in entries:
                name_terms = _tokens(
                    f"{entry['server']} {entry['tool']} {entry['openai_name']}"
                )
                description_terms = _tokens(entry["description"])
                properties = entry["input_schema"].get("properties") or {}
                schema_terms = _tokens(" ".join(str(key) for key in properties))
                name_hits = query_terms & name_terms
                description_hits = query_terms & description_terms
                score = (
                    4 * len(name_hits)
                    + 2 * len(description_hits)
                    + len(query_terms & schema_terms)
                )
                ranked.append((score, entry["openai_name"], entry))

            ranked.sort(key=lambda item: (-item[0], item[1]))
            strong_matches = [
                entry for score, _, entry in ranked
                if score >= 4
            ]
            if strong_matches and len(strong_matches) <= _MAX_RELEVANT_TOOLS:
                entries = strong_matches
                logger.debug(
                    "Filtered MCP tool schemas from %d to %d for a strong query match",
                    len(ranked), len(entries),
                )

        self._offered_tools = {entry["openai_name"] for entry in entries}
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
        except (McpError, OSError) as exc:
            self._record_server_failure(entry["server"])
            raise McpToolError(
                f"MCP server {entry['server']!r} could not execute the selected tool: "
                f"{str(exc)[:200]}"
            ) from exc
        except McpToolError:
            self._record_server_failure(entry["server"])
            raise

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
        if current is None or not annotations.get("readOnlyHint"):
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
    """Sanitized, collision-safe OpenAI function name for an MCP tool.
    OpenAI requires ^[A-Za-z0-9_-]{1,64}$ — long names get a hash suffix."""
    base = _OPENAI_NAME_RE.sub("_", f"mcp_{server}_{tool}").strip("_-")
    if len(base) <= _MAX_OPENAI_NAME:
        return base
    digest = hashlib.sha1(base.encode()).hexdigest()[:8]
    return f"{base[: _MAX_OPENAI_NAME - 9]}_{digest}"


def _tool_definition(tool: dict[str, Any], server_name: str) -> tuple[str, dict[str, Any]]:
    description = tool.get("description")
    if not isinstance(description, str) or not description.strip():
        description = f"MCP tool {tool['name']!r} from server {server_name!r}"
    schema = tool.get("inputSchema")
    if not isinstance(schema, dict) or schema.get("type") != "object":
        schema = {"type": "object", "properties": {}}
    return description.strip()[:500], deepcopy(schema)


def build_mcp_bridge(
    config: McpConfig | None,
    *,
    connect_timeout: float = 6.0,
    tool_timeout: float = 30.0,
    max_tools: int = 64,
    policy: str = "read_only",
    cache_key: str | None = None,
) -> McpToolBridge:
    """Load a cached per-user tool catalogue or discover it on a cache miss.
    Cached catalogues contain schemas only; MCP clients are connected lazily
    when a cached tool is actually called. Discovery failures are not cached.

    Tool policy: under "read_only", only tools the server annotated with
    annotations.readOnlyHint=true are exposed — the agent cannot trigger
    external writes or deletes. "all" exposes every discovered tool."""
    if not config or not config.servers:
        return McpToolBridge(entries=[], clients=[], failures=[], tool_timeout=tool_timeout)

    server_specs = {spec.name: spec for spec in config.servers}
    key = _catalog_key(cache_key, config, policy, max_tools) if cache_key else None
    if key is not None:
        cached = _cached_catalog(key)
        if cached is not None:
            logger.debug(
                "MCP tool catalogue cache hit for user %s",
                hashlib.sha256(cache_key.encode()).hexdigest()[:10],
            )
            return McpToolBridge(
                entries=cached,
                clients=[],
                failures=[],
                tool_timeout=tool_timeout,
                server_specs=server_specs,
                connect_timeout=connect_timeout,
                policy=policy,
            )

    if key is not None:
        logger.debug(
            "MCP tool catalogue cache miss for user %s",
            hashlib.sha256(cache_key.encode()).hexdigest()[:10],
        )

    entries: list[dict[str, Any]] = []
    clients: list[McpServerClient] = []
    failures: list[str] = []
    write_tools_skipped = 0
    opened_clients: list[McpServerClient] = []
    opened_clients_lock = threading.Lock()

    def discover_server(
        spec: McpServerSpec,
    ) -> tuple[McpServerClient | None, list[dict[str, Any]], Exception | None]:
        client = McpServerClient(
            url=spec.url,
            headers=dict(spec.headers),
            transport=spec.transport,
            connect_timeout=connect_timeout,
            call_timeout=tool_timeout,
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

    ordered_specs = sorted(config.servers, key=lambda item: item.name.casefold())
    worker_count = min(_MCP_DISCOVERY_WORKERS, len(ordered_specs))
    stop_discovery = False
    for offset in range(0, len(ordered_specs), worker_count):
        batch = ordered_specs[offset:offset + worker_count]
        try:
            with ThreadPoolExecutor(max_workers=len(batch)) as executor:
                results = list(executor.map(discover_server, batch))
        except BaseException:
            for opened_client in opened_clients:
                opened_client.close()
            raise

        for result_index, (spec, (client, tools, error)) in enumerate(zip(batch, results)):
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
                continue
            if client is None:
                continue

            clients.append(client)
            for tool in sorted(tools, key=lambda item: str(item["name"]).casefold()):
                if len(entries) >= max_tools:
                    logger.warning("MCP tool cap %d reached; ignoring remaining tools", max_tools)
                    break
                if policy == "read_only":
                    annotations = tool.get("annotations") or {}
                    if not annotations.get("readOnlyHint"):
                        write_tools_skipped += 1
                        continue
                description, schema = _tool_definition(tool, spec.name)
                entries.append({
                    "openai_name": _openai_tool_name(spec.name, tool["name"]),
                    "server": spec.name,
                    "tool": tool["name"],
                    "description": description.strip()[:500],
                    "input_schema": schema,
                    "client": client,
                })
            if len(entries) >= max_tools:
                for remaining_client, _, _ in results[result_index + 1:]:
                    if remaining_client is not None:
                        remaining_client.close()
                stop_discovery = True
                break
        if stop_discovery:
            break

    if write_tools_skipped:
        logger.info(
            "MCP tool policy %r: %d non-read-only tool(s) not exposed",
            policy, write_tools_skipped,
        )
    if entries:
        logger.info(
            "MCP surface ready: %d tool(s) from servers %s (failures: %s)",
            len(entries), ", ".join(sorted({e["server"] for e in entries})),
            "; ".join(failures) if failures else "none",
        )
    if key is not None and not failures:
        _store_catalog(key, entries)

    return McpToolBridge(
        entries=entries,
        clients=clients,
        failures=failures,
        tool_timeout=tool_timeout,
        server_specs=server_specs,
        connect_timeout=connect_timeout,
        policy=policy,
        discovered_tools={entry["openai_name"] for entry in entries},
    )
