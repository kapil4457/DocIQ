from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai.gateways.base import GatewayError, GenerationResult
from services.ai.gateways.openai_compat import _parse
from services.ai.gateways import registry


class TestOpenAICompatibleGateway(unittest.TestCase):
    def test_default_gateway_proxy_delegates_to_database_gateway(self):
        gateway = MagicMock()
        gateway.provider_name = "custom-provider"
        gateway.complete.return_value = GenerationResult(
            text="answer", model="model-1", provider="custom-provider",
        )
        proxy = registry.DatabaseDefaultGateway()
        with patch.object(registry, "_resolve_default_gateway", return_value=gateway):
            self.assertEqual(proxy.provider_name, "custom-provider")
            result = proxy.complete(
                system="", messages=[], max_tokens=8, temperature=0,
                timeout=1, model="model-1",
            )

        self.assertEqual(result.text, "answer")
        gateway.complete.assert_called_once()

    def test_parse_normalizes_tool_calls_and_usage(self):
        result = _parse(
            {
                "model": "model-1",
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "call-1",
                            "function": {"name": "search", "arguments": "{\"q\":\"x\"}"},
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
            },
            elapsed_ms=12,
            provider="custom-provider",
            requested_model="model-1",
        )

        self.assertIsInstance(result, GenerationResult)
        self.assertEqual(result.provider, "custom-provider")
        self.assertEqual(result.prompt_tokens, 4)
        tool_calls = result.tool_calls
        self.assertIsNotNone(tool_calls)
        assert tool_calls is not None
        self.assertEqual(tool_calls[0]["function"]["name"], "search")

    def test_parse_preserves_usage_when_output_cap_returns_no_answer(self):
        with self.assertRaises(GatewayError) as raised:
            _parse(
                {
                    "choices": [{
                        "finish_reason": "length",
                        "message": {"content": ""},
                    }],
                    "usage": {
                        "prompt_tokens": 8,
                        "completion_tokens": 5,
                        "completion_tokens_details": {"reasoning_tokens": 5},
                    },
                },
                elapsed_ms=1,
                provider="custom-provider",
                requested_model="reasoning-model",
            )

        self.assertEqual(raised.exception.prompt_tokens, 8)
        self.assertEqual(raised.exception.completion_tokens, 5)
        self.assertIn("reasoning tokens", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
