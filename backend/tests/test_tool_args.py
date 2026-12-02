"""Unit tests for tool-call argument parsing and truncated-JSON repair."""

import unittest

from services.ai.rag.agent import _parse_tool_args, _repair_truncated_json


def _tc(arguments) -> dict:
    return {"function": {"name": "submit_answer", "arguments": arguments}}


class TestParseToolArgs(unittest.TestCase):
    def test_valid_json(self):
        args, ok = _parse_tool_args(_tc('{"answer": "42%", "source_nos": [1]}'))
        self.assertTrue(ok)
        self.assertEqual(args, {"answer": "42%", "source_nos": [1]})

    def test_empty_string_is_well_formed_empty(self):
        args, ok = _parse_tool_args(_tc(""))
        self.assertTrue(ok)
        self.assertEqual(args, {})

    def test_none_arguments(self):
        args, ok = _parse_tool_args(_tc(None))
        self.assertTrue(ok)
        self.assertEqual(args, {})

    def test_non_string_object_passthrough(self):
        args, ok = _parse_tool_args(_tc({"answer": "x"}))
        self.assertTrue(ok)
        self.assertEqual(args, {"answer": "x"})

    def test_truncated_string_value_repaired(self):
        # finish_reason=length mid-string: the common truncation shape.
        args, ok = _parse_tool_args(_tc('{"answer": "The penalties under clause'))
        self.assertTrue(ok)
        self.assertEqual(args.get("answer"), "The penalties under clause")

    def test_truncated_with_open_bracket_repaired(self):
        args, ok = _parse_tool_args(_tc('{"answer": "x", "source_nos": [1, 2'))
        self.assertTrue(ok)
        self.assertEqual(args.get("source_nos"), [1, 2])

    def test_mid_value_cannot_be_repaired(self):
        args, ok = _parse_tool_args(_tc('{"answer":'))
        self.assertFalse(ok)
        self.assertEqual(args, {})

    def test_non_dict_rejected(self):
        args, ok = _parse_tool_args(_tc('"just a string"'))
        self.assertFalse(ok)
        self.assertEqual(args, {})

    def test_repair_handles_trailing_escaped_quote(self):
        # a dangling backslash-escaped quote closes into a valid string
        args, ok = _parse_tool_args(_tc('{"answer": "say \\"'))
        self.assertTrue(ok)
        self.assertEqual(args.get("answer"), 'say "')

    def test_garbage_is_not_repaired(self):
        self.assertIsNone(_repair_truncated_json("this is not json at all"))

    def test_repair_handles_nested(self):
        repaired = _repair_truncated_json('{"a": {"b": [1, {"c": "x"')
        self.assertEqual(repaired, {"a": {"b": [1, {"c": "x"}]}})


if __name__ == "__main__":
    unittest.main()
