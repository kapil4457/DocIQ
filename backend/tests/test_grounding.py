"""Deterministic grounding, quote verification and citation-quality metrics."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("JWT_SECRET_KEY", "unit-test-secret")

from services.ai.rag.grounding import (  # noqa: E402
    CitationMetrics,
    normalize_span,
    quote_matches_chunk,
    validate_blocks,
)


class FakeChunk:
    def __init__(self, chunk_id: str, content: str):
        self.chunk_id = chunk_id
        self.content = content


CHUNKS = {
    "c1": FakeChunk("c1", "The notice period is 30 days from the start date."),
    "c2": FakeChunk("c2", "Payment terms are net 45 days."),
}


class TestQuoteVerification(unittest.TestCase):
    def test_normalization_is_whitespace_and_case_insensitive(self):
        self.assertEqual(
            normalize_span("  The   NOTICE\n period  "),
            "the notice period",
        )
        self.assertTrue(
            quote_matches_chunk(
                "notice period is 30 DAYS",
                "The notice period is 30 days from the start date.",
            )
        )
        self.assertFalse(quote_matches_chunk("", "anything"))
        self.assertFalse(quote_matches_chunk("not present", "anything"))

    def test_verified_quote_keeps_the_block(self):
        blocks = [{
            "markdown": "The notice period is 30 days.",
            "document_chunk_ids": ["c1"],
            "quotes": ["notice period is 30 days"],
        }]
        validated, metrics = validate_blocks(blocks, CHUNKS)
        self.assertEqual(len(validated), 1)
        self.assertTrue(validated[0].quote_verified)
        self.assertEqual(metrics.quotes_checked, 1)
        self.assertEqual(metrics.quotes_verified, 1)
        self.assertEqual(metrics.quote_verification_rate, 1.0)

    def test_unverifiable_quote_drops_the_block(self):
        blocks = [{
            "markdown": "The notice period is 90 days.",
            "document_chunk_ids": ["c1"],
            "quotes": ["notice period is 90 days"],
        }]
        validated, metrics = validate_blocks(blocks, CHUNKS)
        self.assertEqual(validated, [])
        self.assertEqual(metrics.quotes_checked, 1)
        self.assertEqual(metrics.quotes_verified, 0)
        self.assertEqual(metrics.blocks_grounded, 0)
        self.assertEqual(metrics.unsupported_claim_rate, 1.0)

    def test_quote_without_a_document_reference_is_ungrounded(self):
        blocks = [{
            "markdown": "Some claim.",
            "document_chunk_ids": [],
            "quotes": ["anything"],
        }]
        validated, _ = validate_blocks(blocks, CHUNKS)
        self.assertEqual(validated, [])


class TestCitationMetrics(unittest.TestCase):
    def test_precision_recall_and_unsupported_rate(self):
        blocks = [
            {
                "markdown": "Grounded one.",
                "document_chunk_ids": ["c1"],
            },
            {
                "markdown": "Grounded two.",
                "document_chunk_ids": ["c2"],
            },
            {
                "markdown": "Invented source.",
                "document_chunk_ids": ["nope"],
            },
        ]
        validated, metrics = validate_blocks(blocks, CHUNKS)
        self.assertEqual(len(validated), 2)
        self.assertEqual(metrics.blocks_total, 3)
        self.assertEqual(metrics.blocks_grounded, 2)
        self.assertEqual(metrics.references_total, 3)
        self.assertEqual(metrics.references_valid, 2)
        self.assertAlmostEqual(metrics.citation_precision, 2 / 3)
        self.assertAlmostEqual(metrics.citation_recall, 2 / 3)
        self.assertAlmostEqual(metrics.unsupported_claim_rate, 1 / 3)

    def test_no_references_means_perfect_precision_and_no_claims(self):
        metrics = CitationMetrics(
            blocks_total=0, blocks_grounded=0, references_total=0,
            references_valid=0, quotes_checked=0, quotes_verified=0,
        )
        self.assertEqual(metrics.citation_precision, 1.0)
        self.assertEqual(metrics.citation_recall, 1.0)
        self.assertEqual(metrics.unsupported_claim_rate, 0.0)
        self.assertEqual(metrics.quote_verification_rate, 1.0)

    def test_evidence_only_blocks_require_a_valid_tool_call(self):
        blocks = [{
            "markdown": "The record says 12 units.",
            "document_chunk_ids": [],
            "evidence_call_ids": ["q1"],
        }]
        validated, metrics = validate_blocks(
            blocks, CHUNKS, valid_evidence_ids={"q1"},
        )
        self.assertEqual(len(validated), 1)
        self.assertEqual(validated[0].evidence_call_ids, ("q1",))
        self.assertEqual(metrics.citation_precision, 1.0)

        validated, metrics = validate_blocks(
            blocks, CHUNKS, valid_evidence_ids={"other"},
        )
        self.assertEqual(validated, [])
        self.assertEqual(metrics.unsupported_claim_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
