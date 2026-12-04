"""Bridge between a user's MCP config and the agentic RAG loop.

build_mcp_bridge(user) connects to every enabled server (fault-isolated: a
dead server is dropped with a warning, never breaks the turn), lists its
tools, and exposes them to the model as OpenAI-format tool schemas named
mcp_<server>_<tool> (sanitized to the provider's naming rules, with a hash
suffix when the composed name would exceed 64 chars). The loop dispatches
those names back through call().
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from services.mcp_client import McpError, McpServerClient, McpToolError
from services.mcp_service import McpConfig, McpServerSpec, get_active_mcp_config

logger = logging.getLogger("app.services.mcp_gateway")

_OPENAI_NAME_RE = re.compile(r"[^A-Za-z0-9_-]")
_MAX_OPENAI_NAME = 64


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
    ) -> None:
        # entries: [{"openai_name", "server", "tool", "description", "input_schema"}]
        self.entries = entries
        self._clients = clients
        self.failures = failures  # human-readable per-server connection failures
        self._tool_timeout = tool_timeout
        self._by_name = {e["openai_name"]: e for e in entries}
        self._server_call_failures: dict[str, int] = {}

    # -- surface for the agent loop -----------------------------------------

    @property
    def healthy(self) -> bool:
        return bool(self.entries)

    @property
    def server_names(self) -> list[str]:
        return sorted({e["server"] for e in self.entries})

    def openai_tools(self) -> list[dict]:
        """OpenAI function-calling schemas for every discovered MCP tool on
        servers that have not been circuit-broken by repeated failures."""
        tools: list[dict] = []
        for e in self.entries:
            if self._server_call_failures.get(e["server"], 0) >= self._FAILURE_LIMIT:
                continue
            tools.append({
                "type": "function",
                "function": {
                    "name": e["openai_name"],
                    "description": e["description"],
                    "parameters": e["input_schema"],
                },
            })
        return tools

    def knows(self, openai_name: str) -> bool:
        entry = self._by_name.get(openai_name)
        if entry is None:
            return False
        return self._server_call_failures.get(entry["server"], 0) < self._FAILURE_LIMIT

    def call(self, openai_name: str, arguments: dict) -> str:
        """Execute one MCP tool by its OpenAI-facing name. Raises McpToolError
        when the server reports a failure — the agent loop feeds that back to
        the model as a recoverable error."""
        entry = self._by_name.get(openai_name)
        if entry is None:
            raise McpToolError(f"Unknown MCP tool {openai_name!r}")
        try:
            return entry["client"].call_tool(entry["tool"], arguments)
        except McpToolError:
            self._server_call_failures[entry["server"]] = (
                self._server_call_failures.get(entry["server"], 0) + 1
            )
            raise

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
        for c in self._clients:
            c.close()


def _openai_tool_name(server: str, tool: str) -> str:
    """Sanitized, collision-safe OpenAI function name for an MCP tool.
    OpenAI requires ^[A-Za-z0-9_-]{1,64}$ — long names get a hash suffix."""
    base = _OPENAI_NAME_RE.sub("_", f"mcp_{server}_{tool}").strip("_-")
    if len(base) <= _MAX_OPENAI_NAME:
        return base
    digest = hashlib.sha1(base.encode()).hexdigest()[:8]
    return f"{base[: _MAX_OPENAI_NAME - 9]}_{digest}"


def build_mcp_bridge(
    config: McpConfig | None,
    *,
    connect_timeout: float = 6.0,
    tool_timeout: float = 30.0,
    max_tools: int = 64,
    policy: str = "read_only",
) -> McpToolBridge:
    """Connect to each configured server and enumerate its tools. A server
    that fails to connect (down, unauthorized, SSRF-guarded) is recorded in
    `failures` and skipped — never fatal to the chat turn.

    Tool policy: under "read_only", only tools the server annotated with
    annotations.readOnlyHint=true are exposed — the agent cannot trigger
    external writes or deletes. "all" exposes every discovered tool."""
    entries: list[dict[str, Any]] = []
    clients: list[McpServerClient] = []
    failures: list[str] = []
    write_tools_skipped = 0

    if not config or not config.servers:
        return McpToolBridge(entries=[], clients=[], failures=[], tool_timeout=tool_timeout)

    for spec in config.servers:
        client = McpServerClient(
            url=spec.url,
            headers=dict(spec.headers),
            transport=spec.transport,
            connect_timeout=connect_timeout,
            call_timeout=tool_timeout,
        )
        try:
            client.connect()
            tools = client.list_tools()
        except (McpError, OSError) as exc:
            logger.warning("MCP server %r (%s) unavailable: %s", spec.name, spec.url, exc)
            failures.append(f"{spec.name}: {str(exc)[:160]}")
            client.close()
            continue

        clients.append(client)
        for tool in tools:
            if len(entries) >= max_tools:
                logger.warning("MCP tool cap %d reached; ignoring remaining tools", max_tools)
                break
            if policy == "read_only":
                annotations = tool.get("annotations") or {}
                if not annotations.get("readOnlyHint"):
                    write_tools_skipped += 1
                    continue
            description = tool.get("description")
            if not isinstance(description, str) or not description.strip():
                description = f"MCP tool {tool['name']!r} from server {spec.name!r}"
            schema = tool.get("inputSchema")
            if not isinstance(schema, dict) or schema.get("type") != "object":
                # Providers require an object schema; a broken schema is
                # still callable with empty arguments.
                schema = {"type": "object", "properties": {}}
            entries.append({
                "openai_name": _openai_tool_name(spec.name, tool["name"]),
                "server": spec.name,
                "tool": tool["name"],
                "description": description.strip()[:500],
                "input_schema": schema,
                "client": client,
            })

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
    return McpToolBridge(entries=entries, clients=clients, failures=failures, tool_timeout=tool_timeout)
