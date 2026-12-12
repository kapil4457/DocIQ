"""Native structured-output gates for the generation seam.

The gateway must obtain JSON-Schema-conforming model payloads through
NATIVE channels only — ``response_format`` json_schema, or a forced
schema-returning function call when the provider rejects the first.
Every non-native escape hatch is a rejected call:

  * code-fenced or prose responses are NEVER fence-stripped/brace-sliced
  * truncated payloads (finish_reason="length") are never accepted
  * extra keys / wrong types fail the strict contract validation
  * a provider with no structured channel at all fails safely

The typed contracts (turn routing, answer drafts) are validated against
scripted payloads exactly the way live ones are: parse once, validate
strictly, never repair.

DB-free, provider-free.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai.contracts import (  # noqa: E402
    AnswerDraft,
    AnswerStatus,
    StructuredOutputError,
    TurnDecision,
    answer_draft_schema,
    parse_json_payload,
    parse_structured,
    turn_decision_schema,
)
from services.ai.gateways.base import GatewayError  # noqa: E402
from services.ai.gateways import openai_compat as oc  # noqa: E402
from services.ai.gateways.openai_compat import OpenAICompatGateway  # noqa: E402


def _ok_response(content, *, finish_reason="stop", model="model-1"):
    response = MagicMock()
    response.status_code = 200
    response.text = content
    response.json.return_value = {
        "model": model,
        "choices": [{
            "message": {"content": content},
            "finish_reason": finish_reason,
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    return response


def _error_response(status, body):
    response = MagicMock()
    response.status_code = status
    response.text = body
    response.json.return_value = {}
    return response


def _gateway(provider="struct-provider"):
    gateway = OpenAICompatGateway(
        provider_name=provider,
        base_url="https://gateway.invalid/v1",
        api_key="test-key",
    )
    oc._structured_capabilities.pop(provider, None)
    return gateway


ROUTE_PAYLOAD = (
    '{"standalone_question": "what is the notice period?", '
    '"intent": "document_qa", "source": "documents", '
    '"confidence": 0.9, "subqueries": []}'
)


class TestNativeResponseFormatChannel(unittest.TestCase):
    def test_valid_payload_is_parsed_and_attached(self):
        gateway = _gateway()
        gateway._session.post = MagicMock(
            return_value=_ok_response(ROUTE_PAYLOAD))
        result = gateway.complete(
            system="route", messages=[], max_tokens=64, temperature=0,
            timeout=1, model="model-1",
            response_schema=turn_decision_schema(), schema_name="turn_decision",
        )
        self.assertEqual(result.structured["intent"], "document_qa")
        decision = parse_structured(result.structured, TurnDecision)
        self.assertEqual(decision.intent, "document_qa")
        self.assertEqual(decision.standalone_question, "what is the notice period?")
        # The native channel was used on the wire.
        body = gateway._session.post.call_args.kwargs["json"]
        self.assertEqual(
            body["response_format"]["json_schema"]["name"], "turn_decision")
        self.assertEqual(body["response_format"]["type"], "json_schema")

    def test_code_fenced_output_is_rejected_never_stripped(self):
        gateway = _gateway()
        fenced = "```json\n" + ROUTE_PAYLOAD + "\n```"
        gateway._session.post = MagicMock(return_value=_ok_response(fenced))
        with self.assertRaises(GatewayError):
            gateway.complete(
                system="route", messages=[], max_tokens=64, temperature=0,
                timeout=1, model="model-1", response_schema=turn_decision_schema(),
            )

    def test_prose_output_is_rejected_never_brace_sliced(self):
        gateway = _gateway()
        gateway._session.post = MagicMock(
            return_value=_ok_response("Sure! Here is the JSON you asked for: "
                                      + ROUTE_PAYLOAD + " — hope that helps."))
        with self.assertRaises(GatewayError):
            gateway.complete(
                system="route", messages=[], max_tokens=64, temperature=0,
                timeout=1, model="model-1", response_schema=turn_decision_schema(),
            )

    def test_truncated_structured_output_is_rejected(self):
        gateway = _gateway()
        gateway._session.post = MagicMock(return_value=_ok_response(
            '{"standalone_question": "what is the notice per', finish_reason="length"))
        with self.assertRaises(GatewayError) as raised:
            gateway.complete(
                system="route", messages=[], max_tokens=64, temperature=0,
                timeout=1, model="model-1", response_schema=turn_decision_schema(),
            )
        # Truncated at the same cap, a same-model retry cannot recover.
        self.assertFalse(raised.exception.retryable)
        self.assertTrue(raised.exception.permanent)

    def test_non_object_payload_is_rejected(self):
        gateway = _gateway()
        gateway._session.post = MagicMock(
            return_value=_ok_response('["not", "an", "object"]'))
        with self.assertRaises(GatewayError):
            gateway.complete(
                system="route", messages=[], max_tokens=64, temperature=0,
                timeout=1, model="model-1", response_schema=turn_decision_schema(),
            )


class TestForcedFunctionFallbackChannel(unittest.TestCase):
    def _tool_response(self, arguments, *, finish_reason="tool_calls"):
        response = MagicMock()
        response.status_code = 200
        response.text = ""
        response.json.return_value = {
            "model": "model-1",
            "choices": [{
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": oc.STRUCTURED_OUTPUT_TOOL,
                            "arguments": arguments,
                        },
                    }],
                },
                "finish_reason": finish_reason,
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        return response

    def test_response_format_rejection_falls_back_once_to_the_tool_channel(self):
        gateway = _gateway()
        rejection = _error_response(
            400, '{"error": {"message": "response_format: unsupported parameter"}}')
        gateway._session.post = MagicMock(side_effect=[
            rejection, self._tool_response(ROUTE_PAYLOAD),
        ])
        result = gateway.complete(
            system="route", messages=[], max_tokens=64, temperature=0,
            timeout=1, model="model-1", response_schema=turn_decision_schema(),
        )
        self.assertEqual(result.structured["intent"], "document_qa")
        # Capability recorded: later calls go straight to the tool channel.
        self.assertEqual(
            oc.structured_output_capability(gateway.provider_name), "tool")
        second = MagicMock(return_value=self._tool_response(ROUTE_PAYLOAD))
        gateway._session.post = second
        gateway.complete(
            system="route", messages=[], max_tokens=64, temperature=0,
            timeout=1, model="model-1", response_schema=turn_decision_schema(),
        )
        self.assertEqual(second.call_count, 1)
        body = second.call_args.kwargs["json"]
        self.assertEqual(
            body["tool_choice"]["function"]["name"], oc.STRUCTURED_OUTPUT_TOOL)
        self.assertEqual(body["tools"][0]["function"]["parameters"]["type"], "object")

    def test_truncated_tool_channel_payload_is_rejected(self):
        gateway = _gateway()
        oc._structured_capabilities[gateway.provider_name] = "tool"
        gateway._session.post = MagicMock(return_value=self._tool_response(
            '{"standalone_question": "what is the notice p',
            finish_reason="length",
        ))
        with self.assertRaises(GatewayError):
            gateway.complete(
                system="route", messages=[], max_tokens=64, temperature=0,
                timeout=1, model="model-1", response_schema=turn_decision_schema(),
            )

    def test_wrong_tool_in_fallback_channel_is_rejected(self):
        gateway = _gateway()
        oc._structured_capabilities[gateway.provider_name] = "tool"
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {
            "choices": [{
                "message": {
                    "tool_calls": [{
                        "id": "call-1",
                        "function": {
                            "name": "some_other_tool",
                            "arguments": ROUTE_PAYLOAD,
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        }
        gateway._session.post = MagicMock(return_value=response)
        with self.assertRaises(GatewayError):
            gateway.complete(
                system="route", messages=[], max_tokens=64, temperature=0,
                timeout=1, model="model-1", response_schema=turn_decision_schema(),
            )


class TestNoStructuredChannelFailsSafely(unittest.TestCase):
    def test_both_channels_rejected_records_unsupported_and_fails_closed(self):
        gateway = _gateway()
        gateway._session.post = MagicMock(side_effect=[
            _error_response(400, "response_format: unsupported parameter"),
            _error_response(400, "tools: unsupported parameter"),
        ])
        with self.assertRaises(GatewayError):
            gateway.complete(
                system="route", messages=[], max_tokens=64, temperature=0,
                timeout=1, model="model-1", response_schema=turn_decision_schema(),
            )
        self.assertIsNone(
            oc.structured_output_capability(gateway.provider_name))
        # A recorded-unsupported provider fails on the NEXT call without
        # another provider round-trip.
        gateway._session.post = MagicMock()
        with self.assertRaises(GatewayError):
            gateway.complete(
                system="route", messages=[], max_tokens=64, temperature=0,
                timeout=1, model="model-1", response_schema=turn_decision_schema(),
            )
        gateway._session.post.assert_not_called()

    def test_schema_and_tools_cannot_be_combined(self):
        gateway = _gateway()
        with self.assertRaises(GatewayError):
            gateway.complete(
                system="s", messages=[], max_tokens=8, temperature=0,
                timeout=1, model="m", tools=[{"type": "function"}],
                response_schema=turn_decision_schema(),
            )

    def test_empty_schema_is_rejected_before_the_wire(self):
        gateway = _gateway()
        with self.assertRaises(GatewayError):
            gateway.complete(
                system="s", messages=[], max_tokens=8, temperature=0,
                timeout=1, model="m", response_schema={},
            )


class TestStrictContractValidation(unittest.TestCase):
    """Extra keys / wrong types / out-of-range values never become a
    decision: the contract models reject them at the boundary."""

    def _payload(self, **overrides):
        base = {
            "standalone_question": "what is the notice period?",
            "intent": "document_qa",
            "source": "documents",
            "confidence": 0.9,
        }
        base.update(overrides)
        return base

    def test_extra_key_is_rejected(self):
        with self.assertRaises(StructuredOutputError):
            parse_structured(self._payload(evil="inject"), TurnDecision)

    def test_wrong_type_is_rejected(self):
        with self.assertRaises(StructuredOutputError):
            parse_structured(self._payload(confidence="high"), TurnDecision)

    def test_unknown_enum_value_is_rejected(self):
        with self.assertRaises(StructuredOutputError):
            parse_structured(self._payload(intent="destroy_documents"), TurnDecision)

    def test_out_of_range_confidence_is_rejected(self):
        with self.assertRaises(StructuredOutputError):
            parse_structured(self._payload(confidence=7.5), TurnDecision)

    def test_oversized_standalone_question_is_rejected(self):
        with self.assertRaises(StructuredOutputError):
            parse_structured(
                self._payload(standalone_question="x" * 5000), TurnDecision)

    def test_too_many_subqueries_is_rejected(self):
        subs = [{"question": f"part {i}?"} for i in range(6)]
        with self.assertRaises(StructuredOutputError):
            parse_structured(self._payload(subqueries=subs), TurnDecision)

    def test_truncated_json_payload_is_rejected_not_repaired(self):
        with self.assertRaises(StructuredOutputError):
            parse_json_payload('{"standalone_question": "notice perio')

    def test_wire_schema_never_advertises_server_only_fields(self):
        schema = turn_decision_schema()
        self.assertNotIn("router", schema.get("properties", {}))
        self.assertNotIn("router", schema.get("required", []))
        # ... and everything advertised is required-or-bounded in the model.
        decision = parse_structured(self._payload(), TurnDecision)
        self.assertEqual(decision.router, "unified")

    def test_wire_schemas_are_self_contained_and_closed(self):
        def walk(node):
            if isinstance(node, dict):
                self.assertNotIn("$ref", node)      # no dangling $defs pointer
                if node.get("type") == "object":
                    self.assertIs(node.get("additionalProperties"), False)
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)

        for schema in (turn_decision_schema(), answer_draft_schema()):
            self.assertNotIn("$defs", schema)
            walk(schema)

    def test_answer_draft_needs_info_is_the_only_status_with_clarification(self):
        draft = parse_structured({
            "status": "needs_info",
            "blocks": [{"markdown": "Partial findings so far.",
                        "document_chunk_ids": ["c1"]}],
            "clarification": "Which fiscal year?",
        }, AnswerDraft)
        self.assertEqual(draft.status, AnswerStatus.NEEDS_INFO)
        self.assertEqual(draft.cited_chunk_ids(), {"c1"})

        with self.assertRaises(StructuredOutputError):
            # clarification outside needs_info is rejected
            parse_structured({
                "status": "answered",
                "blocks": [{"markdown": "Done.",
                            "document_chunk_ids": ["c1"]}],
                "clarification": "Which fiscal year?",
            }, AnswerDraft)


class TestOversizedStructuredResponse(unittest.TestCase):
    def test_huge_structured_payload_is_rejected_by_the_contract_bounds(self):
        # A payload within transport limits but far beyond contract bounds
        # (block count / markdown length) must fail validation, not render.
        payload = {
            "status": "answered",
            "blocks": [
                {"markdown": "b" * 100_001} for _ in range(21)
            ],
        }
        with self.assertRaises(StructuredOutputError):
            parse_structured(payload, AnswerDraft)

    def test_answer_wire_schema_can_disable_clarification(self):
        schema = answer_draft_schema(allow_clarification=False)
        self.assertNotIn("clarification", schema.get("properties", {}))


if __name__ == "__main__":
    unittest.main()
