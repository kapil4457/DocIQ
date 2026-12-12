from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai.gateways.base import GatewayError, GenerationResult
from services.ai.gateways.openai_compat import OpenAICompatGateway, _parse
from services.ai.gateways import registry


class TestOpenAICompatibleGateway(unittest.TestCase):
    def test_completion_streams_text_tool_arguments_and_usage(self):
        response = MagicMock()
        response.status_code = 200
        response.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"draft "},"finish_reason":null}]}',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"name":"submit_answer","arguments":"{\\"answer\\":\\"A long "}}]},"finish_reason":null}]}',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"answer text [1]\\"}"}}]},"finish_reason":"tool_calls"}]}',
            b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8}}',
            b"data: [DONE]",
        ]
        gateway = OpenAICompatGateway(
            provider_name="custom-provider",
            base_url="https://gateway.invalid/v1",
            api_key="test-key",
        )
        gateway._session.post = MagicMock(return_value=response)
        deltas = []

        result = gateway.complete(
            system="", messages=[], max_tokens=8, temperature=0,
            timeout=1, model="model-1", on_delta=deltas.append,
        )

        self.assertEqual(result.text, "draft")
        self.assertEqual(result.prompt_tokens, 12)
        self.assertEqual(result.completion_tokens, 8)
        self.assertEqual(result.tool_calls[0]["function"]["name"], "submit_answer")
        self.assertEqual(
            result.tool_calls[0]["function"]["arguments"],
            '{"answer":"A long answer text [1]"}',
        )
        self.assertEqual(deltas[0], {"type": "text", "content": "draft "})
        self.assertEqual(
            "".join(d["arguments"] for d in deltas if d["type"] == "tool_call"),
            '{"answer":"A long answer text [1]"}',
        )
        request = gateway._session.post.call_args
        self.assertTrue(request.kwargs["json"]["stream"])
        self.assertTrue(request.kwargs["json"]["stream_options"]["include_usage"])
        response.iter_lines.assert_called_once_with(
            decode_unicode=True, chunk_size=1,
        )
        response.close.assert_called_once()

    def test_completion_http_error_preserves_provider_usage(self):
        response = MagicMock()
        response.status_code = 503
        response.text = "temporarily unavailable"
        response.json.return_value = {
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        }
        gateway = OpenAICompatGateway(
            provider_name="custom-provider",
            base_url="https://gateway.invalid/v1",
            api_key="test-key",
        )
        gateway._session.post = MagicMock(return_value=response)

        with self.assertRaises(GatewayError) as raised:
            gateway.complete(
                system="", messages=[], max_tokens=8, temperature=0,
                timeout=1, model="model-1",
            )

        self.assertEqual(raised.exception.prompt_tokens, 12)
        self.assertEqual(raised.exception.completion_tokens, 3)
        gateway._session.post.assert_called_once()

    def test_embedding_error_preserves_usage_without_adapter_retries(self):
        response = MagicMock()
        response.status_code = 503
        response.text = "temporarily unavailable"
        response.json.return_value = {
            "usage": {"prompt_tokens": 9, "completion_tokens": 2},
        }
        gateway = OpenAICompatGateway(
            provider_name="custom-provider",
            base_url="https://gateway.invalid/v1",
            api_key="test-key",
        )
        gateway._session.post = MagicMock(return_value=response)

        with self.assertRaises(GatewayError) as raised:
            gateway.embed_query("query", model="embed-model", timeout=1)

        self.assertEqual(raised.exception.prompt_tokens, 9)
        self.assertEqual(raised.exception.completion_tokens, 2)
        gateway._session.post.assert_called_once()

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
        # A deterministic output-cap failure (reasoning burned the whole
        # budget) cannot succeed on a same-model retry at the same cap, so
        # resilience must advance the chain instead of retrying — and must
        # not count it toward the provider circuit breaker.
        self.assertFalse(raised.exception.retryable)
        self.assertTrue(raised.exception.permanent)
        self.assertEqual(raised.exception.error_kind, "permanent")


if __name__ == "__main__":
    unittest.main()
