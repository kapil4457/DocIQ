"""Tests for remote MCP transport failure and response lifecycle handling.

Redirect policy (credential forwarding / HTTPS downgrade / origin changes)
is covered by tests/test_mcp_redirects.py and the fixed-behavior tests in
tests/characterization/test_known_defect_regressions.py.
"""

import unittest
from unittest.mock import Mock, patch

import requests

from services.mcp_client import McpError, McpServerClient


class TestMcpServerClientTransport(unittest.TestCase):
    def test_request_exception_is_wrapped_without_exposing_request_details(self):
        client = McpServerClient(
            url="https://mcp.example.com",
            headers={},
        )
        client._http = Mock()
        client._http.post.side_effect = requests.Timeout(
            "https://mcp.example.com/path?token=secret"
        )

        with self.assertRaises(McpError) as raised:
            client._post({"jsonrpc": "2.0", "id": 1}, timeout=1)

        self.assertIn("Timeout", str(raised.exception))
        self.assertNotIn("secret", str(raised.exception))

    def test_json_response_is_closed_after_parsing(self):
        client = McpServerClient(
            url="https://mcp.example.com",
            headers={},
        )
        response = Mock()
        response.status_code = 200
        response.headers = {"Content-Type": "application/json"}
        response.json.return_value = {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"tools": []},
        }
        client._http = Mock()
        client._http.post.return_value = response

        result = client._request("tools/list", {})

        self.assertEqual(result, {"tools": []})
        response.close.assert_called_once_with()

    def test_json_response_with_mismatched_id_is_refused(self):
        client = McpServerClient(
            url="https://mcp.example.com",
            headers={},
        )
        response = Mock()
        response.status_code = 200
        response.headers = {"Content-Type": "application/json"}
        # A response that does not answer THIS request is never interpreted.
        response.json.return_value = {
            "jsonrpc": "2.0",
            "id": 999,
            "result": {"tools": []},
        }
        client._http = Mock()
        client._http.post.return_value = response

        with self.assertRaisesRegex(McpError, "id mismatch"):
            client._request("tools/list", {})

        response.close.assert_called_once_with()

    def test_non_jsonrpc_response_is_refused(self):
        client = McpServerClient(
            url="https://mcp.example.com",
            headers={},
        )
        response = Mock()
        response.status_code = 200
        response.headers = {"Content-Type": "application/json"}
        response.json.return_value = {"id": 1, "result": {}}
        client._http = Mock()
        client._http.post.return_value = response

        with self.assertRaisesRegex(McpError, "JSON-RPC 2.0"):
            client._request("tools/list", {})

        response.close.assert_called_once_with()

    def test_stream_read_failure_is_wrapped_and_response_is_closed(self):
        client = McpServerClient(
            url="https://mcp.example.com",
            headers={},
        )
        response = Mock()
        response.status_code = 200
        response.headers = {"Content-Type": "text/event-stream"}
        response.iter_lines.side_effect = requests.exceptions.ChunkedEncodingError("secret")
        client._http = Mock()
        client._http.post.return_value = response

        with self.assertRaisesRegex(McpError, "response stream failed"):
            client._request("tools/list", {})

        response.close.assert_called_once_with()

    def test_connect_closes_initialize_and_notification_responses(self):
        client = McpServerClient(
            url="https://mcp.example.com",
            headers={},
        )
        initialize_response = Mock()
        initialize_response.status_code = 200
        initialize_response.headers = {"Content-Type": "application/json"}
        initialize_response.json.return_value = {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"protocolVersion": "2025-03-26", "capabilities": {}},
        }
        notification_response = Mock()
        notification_response.status_code = 202
        notification_response.headers = {}
        session = Mock()
        session.post.side_effect = [initialize_response, notification_response]

        with (
            patch("services.mcp_client._assert_public_host"),
            patch("services.mcp_client.requests.Session", return_value=session),
        ):
            client.connect()

        initialize_response.close.assert_called_once_with()
        notification_response.close.assert_called_once_with()
        self.assertEqual(client.protocol_version, "2025-03-26")

    def test_connect_rejects_unsupported_negotiated_protocol(self):
        client = McpServerClient(
            url="https://mcp.example.com",
            headers={},
        )
        initialize_response = Mock()
        initialize_response.status_code = 200
        initialize_response.headers = {"Content-Type": "application/json"}
        initialize_response.json.return_value = {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"protocolVersion": "1999-01-01"},
        }
        notification_response = Mock()
        session = Mock()
        session.post.return_value = initialize_response

        with (
            patch("services.mcp_client._assert_public_host"),
            patch("services.mcp_client.requests.Session", return_value=session),
        ):
            with self.assertRaisesRegex(McpError, "unsupported protocol version"):
                client.connect()

    def test_connect_rejects_missing_protocol_version(self):
        client = McpServerClient(
            url="https://mcp.example.com",
            headers={},
        )
        initialize_response = Mock()
        initialize_response.status_code = 200
        initialize_response.headers = {"Content-Type": "application/json"}
        initialize_response.json.return_value = {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"capabilities": {}},
        }
        session = Mock()
        session.post.return_value = initialize_response

        with (
            patch("services.mcp_client._assert_public_host"),
            patch("services.mcp_client.requests.Session", return_value=session),
        ):
            with self.assertRaisesRegex(McpError, "protocol version"):
                client.connect()

    def test_connect_rejects_sse_transport_explicitly(self):
        client = McpServerClient(
            url="https://mcp.example.com",
            headers={},
            transport="sse",
        )
        with patch("services.mcp_client._assert_public_host"):
            with self.assertRaisesRegex(McpError, "SSE transport is not supported"):
                client.connect()

    def test_list_tools_follows_pagination_with_bounds(self):
        client = McpServerClient(
            url="https://mcp.example.com",
            headers={},
        )
        page_one = Mock()
        page_one.status_code = 200
        page_one.headers = {"Content-Type": "application/json"}
        page_one.json.return_value = {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"tools": [{"name": "a"}], "nextCursor": "p2"},
        }
        page_two = Mock()
        page_two.status_code = 200
        page_two.headers = {"Content-Type": "application/json"}
        page_two.json.return_value = {
            "jsonrpc": "2.0",
            "id": 2,
            "result": {"tools": [{"name": "b"}]},
        }
        client._http = Mock()
        client._http.post.side_effect = [page_one, page_two]

        tools = client.list_tools()

        self.assertEqual([t["name"] for t in tools], ["a", "b"])

    def test_list_tools_stops_at_page_cap(self):
        client = McpServerClient(
            url="https://mcp.example.com",
            headers={},
        )
        looping = Mock()
        looping.status_code = 200
        looping.headers = {"Content-Type": "application/json"}
        looping.json.side_effect = lambda: {
            "jsonrpc": "2.0",
            "id": client._next_id,
            "result": {"tools": [{"name": "x"}], "nextCursor": "again"},
        }
        client._http = Mock()
        client._http.post.return_value = looping

        with self.assertRaisesRegex(McpError, "pages without terminating"):
            client.list_tools()

    def test_call_tool_returns_structured_content_without_text(self):
        client = McpServerClient(
            url="https://mcp.example.com",
            headers={},
        )
        response = Mock()
        response.status_code = 200
        response.headers = {"Content-Type": "application/json"}
        response.json.return_value = {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "content": [],
                "structuredContent": {"rows": [{"id": 7}]},
            },
        }
        client._http = Mock()
        client._http.post.return_value = response

        import json as _json

        self.assertEqual(
            client.call_tool("get_rows", {}),
            _json.dumps({"rows": [{"id": 7}]}),
        )


if __name__ == "__main__":
    unittest.main()
