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
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from urllib.parse import urlsplit

import requests

logger = logging.getLogger("app.services.mcp_client")


def _mcp_bulkhead_limit() -> int:
    try:
        return max(1, int(os.getenv("MCP_GLOBAL_CONCURRENCY", "16")))
    except ValueError:
        return 16


def _mcp_bulkhead_timeout() -> float:
    try:
        return max(0.0, float(os.getenv("MCP_BULKHEAD_TIMEOUT_SECONDS", "2")))
    except ValueError:
        return 2.0


_MCP_BULKHEAD_LOCK = threading.Lock()
_MCP_BULKHEAD: threading.BoundedSemaphore | None = None
_MCP_BULKHEAD_LIMIT_AT_CREATION = 0


def _mcp_bulkhead() -> threading.BoundedSemaphore:
    global _MCP_BULKHEAD, _MCP_BULKHEAD_LIMIT_AT_CREATION
    limit = _mcp_bulkhead_limit()
    with _MCP_BULKHEAD_LOCK:
        if _MCP_BULKHEAD is None or _MCP_BULKHEAD_LIMIT_AT_CREATION != limit:
            _MCP_BULKHEAD = threading.BoundedSemaphore(limit)
            _MCP_BULKHEAD_LIMIT_AT_CREATION = limit
        return _MCP_BULKHEAD


def reset_mcp_bulkhead() -> None:
    """Test/ops hook: rebuild the outbound MCP bulkhead from env."""
    global _MCP_BULKHEAD, _MCP_BULKHEAD_LIMIT_AT_CREATION
    with _MCP_BULKHEAD_LOCK:
        _MCP_BULKHEAD = None
        _MCP_BULKHEAD_LIMIT_AT_CREATION = 0


@contextmanager
def _mcp_slot(server_hint: str = ""):
    """One global outbound-MCP slot. Saturation fails fast (the turn can
    degrade) instead of piling unbounded calls onto a slow server."""
    bulkhead = _mcp_bulkhead()
    if not bulkhead.acquire(timeout=_mcp_bulkhead_timeout()):
        try:
            from utils.telemetry import incr

            incr("mcp.bulkhead_rejections", server=server_hint or "unknown")
        except Exception:  # noqa: BLE001 — metrics never block a call
            pass
        raise McpError("Outbound MCP concurrency limit reached; try again shortly")
    try:
        yield
    finally:
        bulkhead.release()

MCP_PROTOCOL_VERSION = "2025-03-26"
# Protocol revisions this client can speak. A server negotiating anything
# else fails the handshake with a clear error instead of limping on with
# mismatched semantics.
_SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2025-06-18")

# Hard bounds for one SSE response stream. A server that trickles bytes
# forever, never terminates its events, or returns an oversized body cannot
# hold a worker thread past these caps (the deadline watcher also closes
# the underlying response, unblocking a stalled read).
_SSE_MAX_BYTES = 1_000_000
_SSE_MAX_EVENTS = 5_000
_SSE_WATCH_INTERVAL = 0.05
_SESSION_TERMINATE_TIMEOUT = 3.0

# tools/list pagination bounds: a server may page its catalog with
# nextCursor; both the page count and the aggregate item count are capped
# so a hostile cursor loop cannot spin the client.
_TOOLS_LIST_MAX_PAGES = 10
_TOOLS_LIST_MAX_ITEMS = 256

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


def _parse_sse_stream(
    response: requests.Response,
    want_id: int | str | None,
    *,
    deadline: float | None = None,
    cancel_event=None,
    max_bytes: int = _SSE_MAX_BYTES,
    max_events: int = _SSE_MAX_EVENTS,
) -> dict:
    """Read an SSE event stream and return the JSON-RPC message with the
    requested id (or the first message when want_id is None — notifications
    have no response).

    Hard caps: the read terminates at the byte cap, the event cap, the
    absolute deadline or a caller cancellation — never at the server's
    leisure. The caller additionally wraps the response in a watcher that
    force-closes it on deadline/cancel so a stalled (not just slow) read
    unblocks."""
    data_lines: list[str] = []
    bytes_read = 0
    events_seen = 0
    for raw in response.iter_lines(decode_unicode=True):
        if cancel_event is not None and cancel_event.is_set():
            raise McpError("MCP SSE stream cancelled by the caller")
        if deadline is not None and time.monotonic() >= deadline:
            raise McpError("MCP SSE stream exceeded the turn deadline")
        if raw is None:
            continue
        bytes_read += len(raw)
        if bytes_read > max_bytes:
            raise McpError(
                f"MCP SSE stream exceeded the {max_bytes}-byte cap"
            )
        if raw.startswith("data:"):
            data_lines.append(raw[5:].strip())
        elif raw == "" and data_lines:
            events_seen += 1
            if events_seen > max_events:
                raise McpError(
                    f"MCP SSE stream exceeded the {max_events}-event cap"
                )
            payload = "\n".join(data_lines)
            data_lines = []
            try:
                msg = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if want_id is None or msg.get("id") == want_id:
                return msg
    raise McpError("SSE stream ended without the expected JSON-RPC response")


@contextmanager
def _close_response_on_deadline_or_cancel(response, deadline: float | None, cancel_event):
    """Force-close an in-flight response when the turn deadline passes or
    the caller cancels — the only way a blocked read (server that never
    sends another byte) unblocks and terminates at the deadline."""
    if deadline is None and cancel_event is None:
        yield
        return

    finished = threading.Event()

    def watch() -> None:
        while not finished.wait(_SSE_WATCH_INTERVAL):
            cancelled = cancel_event is not None and cancel_event.is_set()
            expired = deadline is not None and time.monotonic() >= deadline
            if cancelled or expired:
                try:
                    response.close()
                except Exception as exc:  # noqa: BLE001 — best-effort unblock
                    logger.debug("MCP response force-close failed: %s", exc)
                return

    watcher = threading.Thread(
        target=watch, name="mcp-response-watch", daemon=True
    )
    watcher.start()
    try:
        yield
    finally:
        finished.set()
        watcher.join(timeout=0.2)


@dataclass
class McpServerClient:
    """One connection to one MCP server. Methods raise McpError; callers
    decide whether a failure kills the turn or just drops the server.

    `deadline` is the ABSOLUTE time.monotonic() budget of the owning turn;
    every request clamps its timeout to the time remaining, so a turn can
    never wait on a slow server past its overall budget. `cancel_event`
    (the turn's cancel event) stops in-flight requests on disconnect."""

    url: str
    headers: dict[str, str]
    transport: str = "http"  # "http" (streamable) | "sse" (rejected at connect)
    connect_timeout: float = 6.0
    call_timeout: float = 30.0
    deadline: float | None = None
    cancel_event: object | None = None

    session_id: str | None = None
    protocol_version: str | None = None
    _next_id: int = 0
    _http: requests.Session | None = None

    def _remaining_seconds(self) -> float | None:
        if self.deadline is None:
            return None
        return self.deadline - time.monotonic()

    def _clamped_timeout(self, timeout: float) -> float:
        """Per-request timeout clamped to the turn deadline; raises once the
        deadline has passed so no new request can start."""
        remaining = self._remaining_seconds()
        if remaining is None:
            return float(timeout)
        if remaining <= 0:
            raise McpError("MCP turn deadline exceeded")
        return min(float(timeout), remaining)

    def _raise_if_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise McpError("MCP call cancelled by the caller")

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
            self._raise_if_cancelled()
            timeout = self._clamped_timeout(timeout)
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
        McpError on protocol errors, including a JSON-RPC version/id
        mismatch: a response that does not answer THIS request (wrong or
        missing id, non-2.0 version) is never interpreted."""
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
                    with _close_response_on_deadline_or_cancel(
                        resp, self.deadline, self.cancel_event
                    ):
                        msg = _parse_sse_stream(
                            resp,
                            want_id=rid,
                            deadline=self.deadline,
                            cancel_event=self.cancel_event,
                        )
                except requests.RequestException as exc:
                    if self.cancel_event is not None and self.cancel_event.is_set():
                        raise McpError("MCP SSE stream cancelled by the caller") from exc
                    if self.deadline is not None and time.monotonic() >= self.deadline:
                        raise McpError("MCP SSE stream exceeded the turn deadline") from exc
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
        if msg.get("jsonrpc") != "2.0":
            raise McpError("MCP server response is not a JSON-RPC 2.0 message")
        if msg.get("id") != rid:
            raise McpError(
                f"MCP server response id mismatch (expected {rid!r}, "
                f"got {msg.get('id')!r})"
            )
        if "error" in msg:
            err = msg["error"]
            raise McpError(f"MCP server error {err.get('code')}: {str(err.get('message'))[:200]}")
        if "result" not in msg:
            raise McpError("MCP server response missing 'result'")
        return msg["result"]

    def connect(self) -> None:
        """Resolve the host (SSRF guard) and run the initialize handshake
        with protocol version negotiation. Unsupported transports fail with
        an explicit error; an unsupported negotiated protocol version fails
        the handshake rather than proceeding with mismatched semantics."""
        self._raise_if_cancelled()
        if self.transport == "sse":
            raise McpError(
                "The SSE transport is not supported by this client; "
                "configure the server with the streamable HTTP transport"
            )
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
        if not isinstance(result, dict):
            raise McpError("MCP initialize response is not an object")
        negotiated = result.get("protocolVersion")
        if not isinstance(negotiated, str) or not negotiated.strip():
            raise McpError("MCP server did not negotiate a protocol version")
        if negotiated not in _SUPPORTED_PROTOCOL_VERSIONS:
            raise McpError(
                f"MCP server negotiates unsupported protocol version "
                f"{negotiated!r} (this client speaks "
                f"{', '.join(_SUPPORTED_PROTOCOL_VERSIONS)})"
            )
        self.protocol_version = negotiated
        # Handshake completion notification (no response body expected).
        initialized_response, _ = self._post(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            timeout=self.connect_timeout,
        )
        initialized_response.close()
        logger.debug("MCP initialize to %s in %.2fs", self.url, time.perf_counter() - started)
        return result

    def list_tools(self) -> list[dict]:
        """Return the server's tool list: [{name, description?, inputSchema?}].

        Follows the spec's `nextCursor` pagination with hard page and item
        caps — a server cannot page forever or flood the catalogue."""
        cleaned: list[dict] = []
        cursor: str | None = None
        for _ in range(_TOOLS_LIST_MAX_PAGES):
            params: dict = {} if cursor is None else {"cursor": cursor}
            result = self._request("tools/list", params)
            tools = result.get("tools") if isinstance(result, dict) else None
            if not isinstance(tools, list):
                raise McpError("tools/list returned no tool list")
            for t in tools:
                if not isinstance(t, dict) or not isinstance(t.get("name"), str):
                    continue
                cleaned.append(t)
            if len(cleaned) >= _TOOLS_LIST_MAX_ITEMS:
                logger.warning(
                    "MCP tool catalogue capped at %d items; extra tools ignored",
                    _TOOLS_LIST_MAX_ITEMS,
                )
                break
            next_cursor = result.get("nextCursor") if isinstance(result, dict) else None
            if not isinstance(next_cursor, str) or not next_cursor:
                break
            cursor = next_cursor
        else:
            raise McpError(
                f"tools/list exceeded {_TOOLS_LIST_MAX_PAGES} pages without terminating"
            )
        return cleaned

    def call_tool(self, name: str, arguments: dict) -> str:
        """Execute a tool. Returns the text content; raises McpToolError when
        the server marks the result as an error (the agent loop surfaces that
        to the model as a recoverable tool failure). Structured content
        (spec: `structuredContent`) is returned as serialized JSON when the
        server provides no text items."""
        with _mcp_slot(self.url):
            return self._call_tool_bulkheaded(name, arguments)

    def _call_tool_bulkheaded(self, name: str, arguments: dict) -> str:
        # Telemetry sees the server HOST and tool name only — never the
        # arguments, URL query, headers or returned content.
        host = (urlsplit(self.url).hostname or "unknown").lower()
        started = time.perf_counter()
        status = "success"
        try:
            from utils.telemetry import span as _telemetry_span

            span_cm = _telemetry_span(
                "mcp.tool_call",
                {"mcp.server": host, "mcp.tool": name, "mcp.method": "tools/call"},
            )
            span_cm.__enter__()
        except Exception:  # noqa: BLE001 — tracing must never break a call
            span_cm = None
        try:
            payload_result = self._request("tools/call", {"name": name, "arguments": arguments})
        except BaseException:
            status = "error"
            raise
        finally:
            if span_cm is not None:
                try:
                    span_cm.__exit__(None, None, None)
                except Exception:  # noqa: BLE001
                    pass
            try:
                from utils.telemetry import record_mcp

                record_mcp(
                    server=host,
                    method="tools/call",
                    status=status,
                    duration_ms=round((time.perf_counter() - started) * 1000, 2),
                )
            except Exception:  # noqa: BLE001 — metrics never break a call
                pass
        content = payload_result.get("content") if isinstance(payload_result, dict) else None
        texts: list[str] = []
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                    texts.append(item["text"])
        if payload_result.get("isError"):
            raise McpToolError("\n".join(texts)[:500] or "MCP tool reported an error")
        if texts:
            return "\n".join(texts)
        structured = (
            payload_result.get("structuredContent")
            if isinstance(payload_result, dict)
            else None
        )
        if isinstance(structured, dict):
            return json.dumps(structured, ensure_ascii=False, default=str)
        return "(no content returned)"

    def close(self) -> None:
        """Terminate the MCP session (protocol-level DELETE where the server
        supports it) and release the HTTP session. Idempotent."""
        if self._http is not None:
            try:
                self._terminate_session()
            finally:
                http, self._http = self._http, None
                try:
                    http.close()
                except Exception as exc:  # noqa: BLE001 — close must never raise
                    logger.debug("MCP HTTP session close failed: %s", exc)

    def _terminate_session(self) -> None:
        """Best-effort protocol session termination for the streamable HTTP
        transport: DELETE the server endpoint with the negotiated session
        id so the server releases its per-session state. Servers that do not
        implement it (405/404) are simply left to expire the session; this
        must never fail a close."""
        if not self.session_id or self._http is None:
            return
        try:
            timeout = _SESSION_TERMINATE_TIMEOUT
            remaining = self._remaining_seconds()
            if remaining is not None:
                timeout = min(timeout, max(0.05, remaining))
            resp = self._http.delete(
                self.url,
                headers={"Mcp-Session-Id": self.session_id},
                timeout=timeout,
                allow_redirects=False,
            )
            resp.close()
            logger.debug(
                "MCP session terminated for %s (DELETE %s)",
                self.url, resp.status_code,
            )
        except Exception as exc:  # noqa: BLE001 — termination is best-effort
            logger.debug("MCP session termination failed for %s: %s", self.url, exc)


def new_request_id() -> str:
    return uuid.uuid4().hex
