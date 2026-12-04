"""Unit tests for the per-user MCP config validation."""

import unittest

from services.mcp_service import parse_mcp_config, get_active_mcp_config
from utils.exception_handler import BadRequestError

GOOD = {
    "mcpServers": {
        "github": {
            "url": "https://mcp.example.com/github",
            "headers": {"Authorization": "Bearer xyz"},
        }
    }
}


def _reject(config) -> str:
    with unittest.TestCase().assertRaises(BadRequestError) as ctx:
        parse_mcp_config(config)
    return str(ctx.exception)


class TestMcpConfigValidation(unittest.TestCase):
    def test_valid_http_server(self):
        parsed = parse_mcp_config(GOOD)
        self.assertEqual([s.name for s in parsed.servers], ["github"])
        self.assertEqual(parsed.servers[0].url, "https://mcp.example.com/github")
        self.assertEqual(parsed.servers[0].headers, {"Authorization": "Bearer xyz"})

    def test_valid_json_string(self):
        import json
        parsed = parse_mcp_config(json.dumps(GOOD))
        self.assertEqual(parsed.server_names, ["github"])

    def test_sse_transport_allowed(self):
        parsed = parse_mcp_config({"mcpServers": {"a": {"url": "https://x", "transport": "sse"}}})
        self.assertEqual(parsed.servers[0].transport, "sse")

    def test_empty_rejected(self):
        self.assertIn("cannot be empty", _reject("   "))

    def test_invalid_json_reports_position(self):
        self.assertIn("line 1", _reject('{"mcpServers": }'))

    def test_non_object_rejected(self):
        self.assertIn("JSON object", _reject([1, 2]))

    def test_unknown_top_level_keys_rejected(self):
        self.assertIn("Unknown top-level keys", _reject({"mcpServers": {"a": {"url": "https://x"}}, "foo": 1}))

    def test_empty_mcp_servers_rejected(self):
        self.assertIn("at least one", _reject({"mcpServers": {}}))

    def test_stdio_rejected(self):
        msg = _reject({"mcpServers": {"local": {"command": "npx", "args": ["-y", "x"]}}})
        self.assertIn("stdio", msg)
        self.assertIn("HTTP/SSE", msg)

    def test_missing_url_rejected(self):
        self.assertIn("must define a 'url'", _reject({"mcpServers": {"x": {"transport": "http"}}}))

    def test_non_https_rejected(self):
        self.assertIn("must start with https://", _reject({"mcpServers": {"x": {"url": "http://x.example.com"}}}))

    def test_bad_transport_rejected(self):
        self.assertIn("transport", _reject({"mcpServers": {"x": {"url": "https://x", "transport": "websocket"}}}))

    def test_bad_server_name_rejected(self):
        self.assertIn("Invalid server name", _reject({"mcpServers": {"x y": {"url": "https://x"}}}))

    def test_unknown_server_keys_rejected(self):
        self.assertIn("unsupported keys", _reject({"mcpServers": {"x": {"url": "https://x", "env": {"A": "B"}}}}))

    def test_header_value_must_be_string(self):
        self.assertIn("must be a string", _reject({"mcpServers": {"x": {"url": "https://x", "headers": {"A": 1}}}}))

    def test_case_insensitive_duplicate_names_rejected(self):
        self.assertIn("Duplicate", _reject({"mcpServers": {"x": {"url": "https://a"}, "X": {"url": "https://b"}}}))

    def test_max_servers_cap(self):
        big = {"mcpServers": {f"s{i}": {"url": "https://x"} for i in range(21)}}
        self.assertIn("At most 20", _reject(big))

    def test_round_trip_sanitized(self):
        parsed = parse_mcp_config(GOOD)
        again = parse_mcp_config(parsed.sanitized())
        self.assertEqual(again.server_names, parsed.server_names)

    def test_runtime_accessor_gates_on_enabled(self):
        class FakeUser:
            id = "u-test"
            mcp_config = GOOD
            mcp_enabled = False
        self.assertIsNone(get_active_mcp_config(FakeUser()))

        FakeUser.mcp_enabled = True
        self.assertEqual(get_active_mcp_config(FakeUser()).server_names, ["github"])

        class BrokenUser:
            id = "u-test"
            mcp_config = {"mcpServers": {"x": {"url": "https://bad.example.com", "transport": "websocket"}}}
            mcp_enabled = True
        self.assertIsNone(get_active_mcp_config(BrokenUser()))


if __name__ == "__main__":
    unittest.main()


class TestCredentialEncryptionAtRest(unittest.TestCase):
    def test_round_trip(self):
        from services.mcp_service import _encrypt_header_value, _decrypt_header_value
        token = "Bearer super-secret-token-1234567890"
        stored = _encrypt_header_value(token)
        self.assertNotIn(token, stored)          # plaintext never in storage
        self.assertTrue(stored.startswith("enc:v1:"))
        self.assertEqual(_decrypt_header_value(stored), token)

    def test_save_encrypts_headers_and_read_decrypts(self):
        import json
        from services.mcp_service import parse_mcp_config, _encrypt_config_headers, _decrypt_config_headers
        raw = {"mcpServers": {"github": {"url": "https://x", "headers": {"Authorization": "Bearer xyz"}}}}
        stored = _encrypt_config_headers(parse_mcp_config(raw).sanitized())
        self.assertNotIn("Bearer xyz", json.dumps(stored))
        decrypted = _decrypt_config_headers(stored)
        self.assertEqual(decrypted["mcpServers"]["github"]["headers"]["Authorization"], "Bearer xyz")
