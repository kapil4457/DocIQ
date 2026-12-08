"""Minimal MCP (Model Context Protocol) client for remote HTTP servers.

Implements the streamable-HTTP transport: JSON-RPC 2.0 over POST, with an
SSE event-stream fallback for responses (servers that stream their replies).
Handshake: initialize → notifications/initialized (session header carried
through). Then tools/list and tools/call.

Security: SSRF guard — before the first request the server host is resolved
and rejected if it points at private/loopback/link-local/reserved space. User
configs may only target public HTTPS (or explicitly opted-in HTTP) hosts.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import socket
import time
import uuid
from dataclasses import dataclass
from urllib.parse import urlsplit

import requests

logger = logging.getLogger("app.services.mcp_client")

MCP_PROTOCOL_VERSION = "2025-03-26"

# Redirect policy:
#   * NEVER downgrade protocol — an HTTPS endpoint may not redirect to HTTP
#     (an explicitly opted-in HTTP config may only stay on HTTP or upgrade).
#   * Credentials (configured auth headers + the MCP session id) are NEVER
#     forwarded across an origin change: once any hop leaves the configured
#     endpoint's (scheme, host, port), they are stripped for the REST of the
#     chain — a redirect chain cannot bounce them back either.
#   * Every hop is re-validated by the SSRF guard (public hosts only).
#
# DESIGN (peer-pinned egress — implementation deferred to the transport
# hardening work): `_assert_public_host` resolves the hostname and checks
# the addresses, but the socket layer re-resolves at connect time, so a
# DNS-rebinding attacker can still pass the check and connect elsewhere.
# The fix is to pin the validated addresses for the lifetime of the client
# (resolve once at connect, open sockets to the validated IP with the
# original Host header / TLS SNI) plus per-connection absolute deadlines and
# active-response cancellation on the turn's cancel event. The redirect loop
# below re-validates each hop so the pinned-egress design extends naturally
# per redirect target.


class McpError(Exception):
    """Raised for transport/protocol failures against one MCP server."""


class McpToolError(McpError):
    """The tool executed and the SERVER reported a failure (isError)."""


def _origin_of(url: str) -> tuple[str, str, int]:
    """(scheme, hostname, effective port) of a URL — None elements when
    unparseable. Port defaults per scheme (443/80)."""
    parts = urlsplit(url)
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower().rstrip(".")
    port = parts.port or (443 if scheme == "https" else 80 if scheme == "http" else None)
    return scheme, host, port


def _assert_public_host(url: str) -> None:
    """Reject URLs whose host resolves to private/loopback/reserved space
    (SSRF guard). Applied on the resolved addresses, so hostnames that proxy
    to internal services are caught too.

    EXEMPTION (dev/evaluation only): when MCP_ALLOW_LOOPBACK=true, loopback
    addresses are allowed — the evaluation pipeline's local mock MCP server
    runs on 127.0.0.1. Never enable in production."""
    host = (urlsplit(url).hostname or "").strip().rstrip(".")
    if not host:
        raise McpError(f"URL has no host: {url[:60]!r}")
    allow_loopback = os.getenv("MCP_ALLOW_LOOPBACK", "").strip().lower() in ("1", "true", "yes")
    # Loopback by hostname: literal IPs are normalized through getaddrinfo
    # below, but hostname-based names are exempted here (never in production).
    if host in ("localhost", "::1", "[::1]") or host.endswith(".localhost"):
        if allow_loopback:
            return
        raise McpError(f"Refusing to connect to local address: {host!r}")
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as exc:
        raise McpError(f"Cannot resolve MCP server host {host!r}: {exc}") from exc
    for info in infos:
        ip = info[4][0]
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            continue
        if allow_loopback and addr.is_loopback:
            continue
        if (
            addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_reserved
            or addr.is_multicast
            or addr.is_unspecified
        ):
            raise McpError(
                f"Refusing to connect to MCP server at private/internal address ({ip})"
            )


def _parse_sse_stream(response: requests.Response, want_id: int | str | None) -> dict:
    """Read an SSE event stream and return the JSON-RPC message with the
    requested id (or the first message when want_id is None — notifications
    have no response)."""
    data_lines: list[str] = []
    for raw in response.iter_lines(decode_unicode=True):
        if raw is None:
            continue
        if raw.startswith("data:"):
            data_lines.append(raw[5:].strip())
        elif raw == "" and data_lines:
            payload = "\n".join(data_lines)
            data_lines = []
            try:
                msg = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if want_id is None or msg.get("id") == want_id:
                return msg
    raise McpError("SSE stream ended without the expected JSON-RPC response")


@dataclass
class McpServerClient:
    """One connection to one MCP server. Methods raise McpError; callers
    decide whether a failure kills the turn or just drops the server."""

    url: str
    headers: dict[str, str]
    transport: str = "http"  # "http" (streamable) | "sse"
    connect_timeout: float = 6.0
    call_timeout: float = 30.0

    session_id: str | None = None
    _next_id: int = 0
    _http: requests.Session | None = None

    def _post(self, payload: dict, timeout: float) -> tuple[requests.Response, bool]:
        """POST a JSON-RPC message. Returns (response, is_notification).
        is_notification=True for requests without an id (no response body
        expected beyond an ack).

        Redirects are followed MANUALLY with SSRF re-validation per hop —
        requests' auto-follow would happily redirect a public URL to an
        internal address after the initial check has passed. Redirect
        policy (see module docstring): no protocol downgrades, credentials
        are never forwarded across an origin change, and the origin change is
        sticky (once a chain leaves the configured origin, credentials stay
        stripped even if a later hop returns to it)."""
        base_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        configured_scheme = _origin_of(self.url)[0]

        url = self.url
        credentials_forwarded = True  # still on the configured origin
        for _ in range(4):  # bounded redirect chain
            headers = dict(base_headers)
            if credentials_forwarded:
                # Configured credentials (e.g. Authorization) + the session
                # id travel ONLY while every hop so far stayed on the
                # configured origin.
                headers.update(self.headers)
                if self.session_id:
                    headers["Mcp-Session-Id"] = self.session_id
            try:
                resp = self._http.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=timeout,
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                raise McpError(
                    f"MCP HTTP request failed ({type(exc).__name__})"
                ) from exc
            if resp.status_code in (301, 302, 303, 307, 308):
                location = resp.headers.get("Location")
                resp.close()
                if not location:
                    raise McpError("MCP server redirect without a Location header")
                from urllib.parse import urljoin
                next_url = urljoin(url, location)
                if not next_url.lower().startswith(("http://", "https://")):
                    raise McpError(f"MCP redirect to non-HTTP scheme: {next_url[:60]!r}")
                # No protocol downgrades: HTTPS may never redirect to HTTP.
                # Plain HTTP remains reachable only when the CONFIGURED
                # endpoint was explicitly opted-in HTTP.
                next_scheme = _origin_of(next_url)[0]
                if next_scheme != "https" and configured_scheme != "http":
                    raise McpError(
                        "MCP server redirect refused: refuses to downgrade from HTTPS "
                        f"(target {next_url[:60]!r})"
                    )
                # Re-validate the redirect target — a public host must never
                # bounce the request to an internal address.
                _assert_public_host(next_url)
                if _origin_of(next_url) != _origin_of(self.url):
                    if credentials_forwarded:
                        logger.warning(
                            "MCP redirect to a different origin — credentials stripped "
                            "(configured=%s target=%s)",
                            self.url[:60], next_url[:60],
                        )
                    # Sticky: credentials never come back within this chain.
                    credentials_forwarded = False
                url = next_url
                continue
            if resp.status_code in (200, 202):
                if not self.session_id:
                    sid = resp.headers.get("Mcp-Session-Id")
                    if sid:
                        self.session_id = sid
                return resp, "id" not in payload
            status_code = resp.status_code
            try:
                    body = resp.text[:200]
            finally:
                    resp.close()
            raise McpError(f"HTTP {status_code} from MCP server: {body}")
        raise McpError("MCP server redirect loop (more than 3 hops)")

    def _request(self, method: str, params: dict | None = None, timeout: float | None = None) -> dict:
        """Send a JSON-RPC request and return the `result` object. Raises
        McpError on protocol errors."""
        self._next_id += 1
        rid = self._next_id
        payload: dict = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            payload["params"] = params
        resp, _ = self._post(payload, timeout or self.call_timeout)
        try:
            ctype = resp.headers.get("Content-Type", "")
            if "text/event-stream" in ctype:
                try:
                    msg = _parse_sse_stream(resp, want_id=rid)
                except requests.RequestException as exc:
                    raise McpError(
                        f"MCP response stream failed ({type(exc).__name__})"
                    ) from exc
            else:
                try:
                    msg = resp.json()
                except ValueError as exc:
                    raise McpError(
                        f"MCP server returned a non-JSON body: {str(exc)[:120]}"
                    ) from exc
        finally:
            resp.close()

        if not isinstance(msg, dict):
            raise McpError("MCP server returned an unexpected response shape")
        if "error" in msg:
            err = msg["error"]
            raise McpError(f"MCP server error {err.get('code')}: {str(err.get('message'))[:200]}")
        if "result" not in msg:
            raise McpError("MCP server response missing 'result'")
        return msg["result"]

    def connect(self) -> None:
        """Resolve the host (SSRF guard) and run the initialize handshake."""
        _assert_public_host(self.url)
        self._http = requests.Session()
        self._next_id = 0
        started = time.perf_counter()
        result = self._request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "DocuSama", "version": "1.0"},
            },
            timeout=self.connect_timeout,
        )
        # Server may negotiate a different protocol version — accept it.
        initialized_response, _ = self._post(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            timeout=self.connect_timeout,
        )
        initialized_response.close()
        logger.debug("MCP initialize to %s in %.2fs", self.url, time.perf_counter() - started)
        return result

    def list_tools(self) -> list[dict]:
        """Return the server's tool list: [{name, description?, inputSchema?}]."""
        result = self._request("tools/list", {})
        tools = result.get("tools") if isinstance(result, dict) else None
        if not isinstance(tools, list):
            raise McpError("tools/list returned no tool list")
        cleaned = []
        for t in tools:
            if not isinstance(t, dict) or not isinstance(t.get("name"), str):
                continue
            cleaned.append(t)
        return cleaned

    def call_tool(self, name: str, arguments: dict) -> str:
        """Execute a tool. Returns the text content; raises McpToolError when
        the server marks the result as an error (the agent loop surfaces that
        to the model as a recoverable tool failure)."""
        payload_result = self._request("tools/call", {"name": name, "arguments": arguments})
        content = payload_result.get("content") if isinstance(payload_result, dict) else None
        texts: list[str] = []
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                    texts.append(item["text"])
        if payload_result.get("isError"):
            raise McpToolError("\n".join(texts)[:500] or "MCP tool reported an error")
        return "\n".join(texts) if texts else "(no content returned)"

    def close(self) -> None:
        if self._http is not None:
            try:
                self._http.close()
            finally:
                self._http = None


def new_request_id() -> str:
    return uuid.uuid4().hex
