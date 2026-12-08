"""Unit tests for tool-call argument parsing.

Well-formed payloads are the execution contract. The repair helper tested at
the bottom is legacy: AUDIT F7 requires truncated/mid-value arguments to be
rejected before any handler runs. Its mechanics are characterized here only
for as long as the helper exists; the DESIRED rejection behavior is an xfail
in ``tests/characterization/test_known_defect_regressions.py``.
"""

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

    def test_mid_value_cannot_be_repaired(self):
        args, ok = _parse_tool_args(_tc('{"answer":'))
        self.assertFalse(ok)
        self.assertEqual(args, {})

    def test_non_dict_rejected(self):
        args, ok = _parse_tool_args(_tc('"just a string"'))
        self.assertFalse(ok)
        self.assertEqual(args, {})


class TestLegacyRepairHelper(unittest.TestCase):
    """Characterizes the repair helper that must leave the execution path.

    AUDIT F7: closing truncated arguments turns an output-cap truncation into
    an executable tool call. These are mechanics tests for as long as the
    helper exists — not an endorsement of accepting truncated calls. The
    desired contract (rejection) is asserted by the F7 xfails in
    ``tests/characterization``. Delete this class together with the helper.
    """

    def test_truncated_string_value_is_closed(self):
        # finish_reason=length mid-string: the common truncation shape.
        args, ok = _parse_tool_args(_tc('{"answer": "The penalties under clause'))
        self.assertTrue(ok)
        self.assertEqual(args.get("answer"), "The penalties under clause")

    def test_truncated_with_open_bracket_is_closed(self):
        args, ok = _parse_tool_args(_tc('{"answer": "x", "source_nos": [1, 2'))
        self.assertTrue(ok)
        self.assertEqual(args.get("source_nos"), [1, 2])

    def test_trailing_escaped_quote_is_closed(self):
        # a dangling backslash-escaped quote closes into a valid string
        args, ok = _parse_tool_args(_tc('{"answer": "say \\"'))
        self.assertTrue(ok)
        self.assertEqual(args.get("answer"), 'say "')

    def test_nested_structures_are_closed(self):
        repaired = _repair_truncated_json('{"a": {"b": [1, {"c": "x"')
        self.assertEqual(repaired, {"a": {"b": [1, {"c": "x"}]}})

    def test_garbage_is_not_repaired(self):
        self.assertIsNone(_repair_truncated_json("this is not json at all"))


if __name__ == "__main__":
    unittest.main()
