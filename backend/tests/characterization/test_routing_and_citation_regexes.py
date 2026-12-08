"""Frozen behavior fixtures for the deterministic routing/presentation surfaces.

The typed structured-output migration retired the keyword intent routers, the
classifier greeting matcher, the ``[n]`` citation parsers and the not-found /
greeting prose rewriting. What remains is pinned here: the lexical MCP tool
ranking and the deterministic presentation cleanup that typed model output
still flows through. The deterministic validation, PII and security patterns
are pinned separately in ``test_validation_regex_bounds.py``.

Every value below was verified against the live code (not inferred).

This file is characterization, not endorsement: if one of these surfaces
changes, update the corresponding fixture in the SAME commit.

DB-free, provider-free.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from services.ai.rag import answer as ans  # noqa: E402
from services.ai.rag.agent import _bounded_about  # noqa: E402
import services.mcp_gateway as mcp_gateway  # noqa: E402


class TestMcpLexicalSelectionFixture(unittest.TestCase):
    """mcp_gateway.py:85 — lexical query/tool token matching — frozen operation."""

    def test_query_tokens_with_aliases_and_stopwords(self):
        # "pr" expands to its alias set; stopwords are dropped.
        self.assertEqual(
            mcp_gateway._query_tokens("show me open pr status"),
            {"open", "pr", "pull", "request", "status"},
        )
        # Generic request tokens survive; everything else is a stopword.
        self.assertEqual(mcp_gateway._query_tokens("can you help me with this?"),
                         {"help", "you"})


class TestAnswerPresentationFixtures(unittest.TestCase):
    """answer.py — horizontal whitespace cleanup (KEEP)."""

    def test_clean_markdown_collapses_horizontal_whitespace_only(self):
        self.assertEqual(ans._clean_markdown("a    b\t\tc"), "a b c")
        # Newlines survive: markdown lists/tables are a client contract.
        self.assertEqual(ans._clean_markdown("- one\n- two"), "- one\n- two")
        self.assertEqual(ans._clean_markdown("   padded   "), "padded")
        self.assertEqual(ans._clean_markdown(""), "")


class TestAgentMetadataFixtures(unittest.TestCase):
    """agent.py — ingestion-supplied document summary presentation."""

    # agent.py — corpus "about" cleanup → MIGRATED: the ingestion-supplied
    # summary is now trusted and only length-bounded at presentation time;
    # runtime no longer sniffs boilerplate keywords out of summaries.
    def test_bounded_about(self):
        # Ingestion metadata is taken at face value — boilerplate keyword
        # removal in code was corpus-specific tuning, removed with the
        # structured-metadata migration.
        self.assertEqual(
            _bounded_about("Document control: generated for the training corpus"),
            "Document control: generated for the training corpus",
        )
        self.assertEqual(_bounded_about("An overview of Q3 payroll policy"),
                         "An overview of Q3 payroll policy")
        self.assertEqual(len(_bounded_about("word " * 40)), 100)  # word-boundary truncation
        self.assertEqual(_bounded_about(None), "")


if __name__ == "__main__":
    unittest.main()
