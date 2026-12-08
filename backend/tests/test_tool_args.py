"""Unit tests for the strict tool-call argument boundary.

The contract: a tool call's arguments are parsed exactly once as standard
JSON. Malformed, truncated or non-object payloads are REJECTED before any
handler runs — there is no repair path (closing truncated arguments would
fabricate an executable call out of an output-cap truncation).
"""

import unittest

from services.tools.contracts import (
    ErrorType,
    ToolContractError,
    parse_tool_arguments,
)


def _tc(arguments, name="submit_answer") -> dict:
    return {"function": {"name": name, "arguments": arguments}}


class TestParseToolArguments(unittest.TestCase):
    def test_valid_json(self):
        args = parse_tool_arguments(_tc('{"answer": "42%", "source_nos": [1]}'))
        self.assertEqual(args, {"answer": "42%", "source_nos": [1]})

    def test_empty_string_is_well_formed_empty(self):
        args = parse_tool_arguments(_tc(""))
        self.assertEqual(args, {})

    def test_none_arguments(self):
        args = parse_tool_arguments(_tc(None))
        self.assertEqual(args, {})

    def test_non_string_object_passthrough(self):
        args = parse_tool_arguments(_tc({"answer": "x"}))
        self.assertEqual(args, {"answer": "x"})

    def test_non_dict_json_rejected(self):
        with self.assertRaises(ToolContractError) as raised:
            parse_tool_arguments(_tc('"just a string"'))
        self.assertIs(raised.exception.error.type, ErrorType.INVALID_ARGUMENTS)

    def test_non_object_json_types_rejected(self):
        for payload in ("[1, 2]", "42", "true", "null"):
            with self.assertRaises(ToolContractError):
                parse_tool_arguments(_tc(payload))

    def test_non_string_non_dict_arguments_rejected(self):
        with self.assertRaises(ToolContractError):
            parse_tool_arguments(_tc(["not", "an", "object"]))

    def test_malformed_json_rejected(self):
        with self.assertRaises(ToolContractError) as raised:
            parse_tool_arguments(_tc("{not json"))
        self.assertIs(raised.exception.error.type, ErrorType.INVALID_JSON)

    def test_truncated_string_value_rejected_not_repaired(self):
        # finish_reason=length mid-string: the common truncation shape.
        # The partial payload must never be closed into an executable dict.
        with self.assertRaises(ToolContractError) as raised:
            parse_tool_arguments(_tc('{"answer": "The penalties under clause'))
        self.assertIs(raised.exception.error.type, ErrorType.INVALID_JSON)

    def test_truncated_with_open_bracket_rejected_not_repaired(self):
        with self.assertRaises(ToolContractError) as raised:
            parse_tool_arguments(_tc('{"answer": "x", "source_nos": [1, 2'))
        self.assertIs(raised.exception.error.type, ErrorType.INVALID_JSON)

    def test_truncated_mid_value_rejected(self):
        with self.assertRaises(ToolContractError):
            parse_tool_arguments(_tc('{"answer":'))

    def test_error_names_the_tool(self):
        try:
            parse_tool_arguments(_tc("{bad", name="search_documents"))
        except ToolContractError as exc:
            self.assertEqual(exc.tool, "search_documents")
        else:
            self.fail("expected ToolContractError")


if __name__ == "__main__":
    unittest.main()
