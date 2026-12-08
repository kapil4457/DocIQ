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
        response.json.return_value = {"result": {"tools": []}}
        client._http = Mock()
        client._http.post.return_value = response

        result = client._request("tools/list", {})

        self.assertEqual(result, {"tools": []})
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
        initialize_response.json.return_value = {"result": {}}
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


if __name__ == "__main__":
    unittest.main()
