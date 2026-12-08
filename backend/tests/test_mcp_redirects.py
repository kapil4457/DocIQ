"""MCP redirect policy tests.

DB-free: same-origin HTTPS redirects keep credentials; any origin change
strips them (sticky); protocol downgrades are refused; every hop is
SSRF-revalidated (private-IP redirects never connect).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.mcp_client import McpError, McpServerClient  # noqa: E402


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
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None, allow_redirects=False):
        self.calls.append({"url": url, "headers": dict(headers or {})})
        return self.responses.pop(0)

    def close(self):
        pass


def _client(url, responses, headers=None):
    stub = _StubHttp(responses)
    client = McpServerClient(url=url, headers=headers or {})
    client._http = stub
    return client, stub


class TestMcpRedirectPolicy(unittest.TestCase):
    def _ok(self, session_header=None):
        response_headers = {"Mcp-Session-Id": session_header} if session_header else {}
        return _StubResponse(200, response_headers, {"jsonrpc": "2.0", "result": {}})

    def test_same_origin_https_redirect_keeps_credentials(self):
        client, stub = _client(
            "https://api.example.com/mcp",
            [
                _StubResponse(302, {"Location": "https://api.example.com/v2/mcp"}),
                self._ok(),
            ],
            headers={"Authorization": "Bearer sekret"},
        )
        with patch("services.mcp_client._assert_public_host", lambda url: None):
            client._post({"jsonrpc": "2.0", "id": 1}, timeout=5)
        self.assertEqual(len(stub.calls), 2)
        self.assertEqual(stub.calls[0]["url"], "https://api.example.com/mcp")
        self.assertEqual(stub.calls[1]["url"], "https://api.example.com/v2/mcp")
        self.assertEqual(
            stub.calls[1]["headers"].get("Authorization"), "Bearer sekret",
            "same-origin redirect must keep configured credentials",
        )

    def test_https_to_http_downgrade_is_refused(self):
        client, _ = _client(
            "https://api.example.com/mcp",
            [
                _StubResponse(302, {"Location": "http://api.example.com/other"}),
                self._ok(),
            ],
            headers={"Authorization": "Bearer sekret"},
        )
        with patch("services.mcp_client._assert_public_host", lambda url: None):
            with self.assertRaises(McpError):
                client._post({"jsonrpc": "2.0", "id": 1}, timeout=5)

    def test_cross_origin_redirect_strips_credentials(self):
        client, stub = _client(
            "https://api.example.com/mcp",
            [
                _StubResponse(302, {"Location": "https://evil.example.net/mcp"}),
                self._ok(),
            ],
            headers={"Authorization": "Bearer sekret"},
        )
        with patch("services.mcp_client._assert_public_host", lambda url: None):
            client._post({"jsonrpc": "2.0", "id": 1}, timeout=5)
        second_hop_headers = stub.calls[1]["headers"]
        self.assertNotIn("Authorization", second_hop_headers)
        # Protocol headers survive — only credentials are stripped.
        self.assertEqual(second_hop_headers["Content-Type"], "application/json")
        self.assertEqual(second_hop_headers["Accept"], "application/json, text/event-stream")

    def test_origin_change_is_sticky_across_the_chain(self):
        """a→evil→a: once the chain leaves the configured origin, the
        credentials never come back — not even when a later hop RETURNS to
        the configured origin (the return hop itself is attacker-influenced)."""
        client, stub = _client(
            "https://api.example.com/mcp",
            [
                _StubResponse(302, {"Location": "https://evil.example.net/mcp"}),
                _StubResponse(302, {"Location": "https://api.example.com/mcp"}),
                self._ok(),
            ],
            headers={"Authorization": "Bearer sekret"},
        )
        with patch("services.mcp_client._assert_public_host", lambda url: None):
            client._post({"jsonrpc": "2.0", "id": 1}, timeout=5)
        for hop in stub.calls[1:]:
            self.assertNotIn("Authorization", hop["headers"])

    def test_session_header_is_not_forwarded_across_origins(self):
        client, stub = _client(
            "https://api.example.com/mcp",
            [
                _StubResponse(302, {"Location": "https://mirror.example.net/mcp"}),
                self._ok(session_header="sess-1"),
            ],
            headers={"Authorization": "Bearer sekret"},
        )
        with patch("services.mcp_client._assert_public_host", lambda url: None):
            client._post({"jsonrpc": "2.0", "id": 1}, timeout=5)
        self.assertNotIn("Mcp-Session-Id", stub.calls[1]["headers"])

    def test_port_change_is_an_origin_change(self):
        client, stub = _client(
            "https://api.example.com:9443/mcp",
            [
                _StubResponse(302, {"Location": "https://api.example.com:8443/mcp"}),
                self._ok(),
            ],
            headers={"Authorization": "Bearer sekret"},
        )
        with patch("services.mcp_client._assert_public_host", lambda url: None):
            client._post({"jsonrpc": "2.0", "id": 1}, timeout=5)
        self.assertNotIn("Authorization", stub.calls[1]["headers"])

    def test_non_http_scheme_redirect_is_refused(self):
        client, _ = _client(
            "https://api.example.com/mcp",
            [_StubResponse(302, {"Location": "ftp://api.example.com/exfil"})],
        )
        with patch("services.mcp_client._assert_public_host", lambda url: None):
            with self.assertRaises(McpError):
                client._post({"jsonrpc": "2.0", "id": 1}, timeout=5)

    def test_private_ip_redirect_target_is_rejected_by_ssrf_guard(self):
        """Every hop is re-validated — a public endpoint may not bounce the
        request to an internal address (no connection is attempted)."""
        from urllib.parse import urlparse

        client, stub = _client(
            "https://api.example.com/mcp",
            [
                _StubResponse(302, {"Location": "https://169.254.169.254/latest/meta-data"}),
                self._ok(),
            ],
        )
        requested = []

        def _assert(url):
            host = urlparse(url).hostname
            requested.append(url)
            if host and (host.startswith("169.254.") or host.startswith("10.")
                         or host.startswith("192.168.") or host == "metadata"):
                raise McpError(f"Refusing to connect to local address: {host!r}")

        with patch("services.mcp_client._assert_public_host", _assert):
            with self.assertRaises(McpError):
                client._post({"jsonrpc": "2.0", "id": 1}, timeout=5)
        # The private target never received a request.
        self.assertEqual(len(stub.calls), 1)

    def test_opted_in_http_config_stays_reachable_same_origin(self):
        """A configured plain-HTTP endpoint (explicit dev opt-in) may stay
        on HTTP across a same-origin redirect — no bogus 'downgrade'."""
        client, stub = _client(
            "http://api.example.com/mcp",
            [
                _StubResponse(302, {"Location": "http://api.example.com/v2/mcp"}),
                self._ok(),
            ],
            headers={"Authorization": "Bearer sekret"},
        )
        with patch("services.mcp_client._assert_public_host", lambda url: None):
            client._post({"jsonrpc": "2.0", "id": 1}, timeout=5)
        self.assertEqual(len(stub.calls), 2)
        self.assertEqual(stub.calls[1]["headers"].get("Authorization"), "Bearer sekret")

    def test_redirect_loop_is_bounded(self):
        redirect = _StubResponse(302, {"Location": "https://api.example.com/loop"})
        client, _ = _client(
            "https://api.example.com/mcp", [redirect] * 6,
        )
        with patch("services.mcp_client._assert_public_host", lambda url: None):
            with self.assertRaisesRegex(McpError, "redirect loop"):
                client._post({"jsonrpc": "2.0", "id": 1}, timeout=5)


if __name__ == "__main__":
    unittest.main()
