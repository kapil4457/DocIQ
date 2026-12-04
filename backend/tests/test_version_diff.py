"""Deterministic tests for the version-diff engine.

The engine is the source of truth — the LLM only interprets its output.
Every change category (added/removed/modified/moved/renamed/table diffs)
must be detected structurally, never by model judgment.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.version_diff.engine import diff_canonical_documents


def _el(eid, etype, text, order, page=1, table=None):
    return {
        "element_id": eid, "element_type": etype, "text": text,
        "order": order, "page_numbers": [page], "label": None,
        "table_data": table, "metadata": {},
    }


def _table(rows: list[list[str]]) -> dict:
    cells = [
        {"row": r, "column": c, "text": v}
        for r, row in enumerate(rows)
        for c, v in enumerate(row)
    ]
    return {"num_rows": len(rows), "num_cols": len(rows[0]) if rows else 0, "cells": cells}


def _doc(elements) -> dict:
    return {"elements": elements, "metadata": {}, "warnings": []}


def _same_vectors(texts):
    """Perfect similarity for every pair — forces semantic matches."""
    return [[1.0] * 4 for _ in texts]


class TestExactChanges(unittest.TestCase):
    def test_added_and_removed(self):
        old = _doc([_el("a", "text", "Original paragraph one.", 0)])
        new = _doc([
            _el("a", "text", "Original paragraph one.", 0),
            _el("b", "text", "Brand new paragraph two.", 1),
        ])
        diff = diff_canonical_documents(old, new, from_version="v1", to_version="v2")
        self.assertEqual(len(diff.added), 1)
        self.assertEqual(diff.added[0]["text_excerpt"], "Brand new paragraph two.")
        self.assertEqual(len(diff.removed), 0)

        diff2 = diff_canonical_documents(new, old, from_version="v2", to_version="v1")
        self.assertEqual(len(diff2.removed), 1)
        self.assertIn("Brand new paragraph two", diff2.removed[0]["text_excerpt"])

    def test_modified_detected_structurally(self):
        old = _doc([_el("a", "text", "The notice period is 30 days.", 0)])
        new = _doc([_el("x", "text", "The notice period is 45 days.", 0)])
        diff = diff_canonical_documents(
            old, new, from_version="v1", to_version="v2",
            embed_fn=lambda texts: [[1.0] * 8] * len(texts),  # perfect similarity
        )
        self.assertEqual(len(diff.modified), 1)
        self.assertIn("30 days", diff.modified[0]["old_text"])
        self.assertIn("45 days", diff.modified[0]["new_text"])
        self.assertNotIn("45 days", diff.modified[0]["old_text"])

    def test_identical_documents_yield_nothing(self):
        elements = [_el("a", "text", "Same text.", 0), _el("b", "heading", "Title", 1)]
        diff = diff_canonical_documents(_doc(elements), _doc(elements), from_version="v1", to_version="v1")
        self.assertEqual(diff.summary, {"added": 0, "removed": 0, "modified": 0, "moved": 0, "tables_changed": 0})


class TestSemanticMatching(unittest.TestCase):
    def test_renamed_section_matched_by_semantics(self):
        # ids differ (docling positions), text renamed but same meaning
        old = _doc([_el("/doc/1", "text", "The supplier must deliver goods within 14 days of order confirmation.", 0)])
        new = _doc([_el("/doc/9", "text", "The supplier is required to deliver the goods within fourteen days after the order has been confirmed.", 0)])

        calls = {"n": 0}
        def fake_embed(texts):
            calls["n"] += 1
            # deterministic pseudo-embedding: same content → same vector
            return [[hash(t) % 97 / 97.0] * 4 for t in texts]

        # identical hashes for the two texts would need equal hash() — force
        # similarity by returning the SAME vector for both sides:
        diff = diff_canonical_documents(old, new, from_version="v1", to_version="v2",
                                        embed_fn=lambda texts: [[0.1, 0.9, 0.5, 0.2]] * len(texts))
        self.assertEqual(len(diff.modified), 1, "renamed-but-equivalent text must match semantically")
        self.assertGreater(diff.modified[0]["similarity"], 0.0)
        self.assertEqual(diff.summary["added"], 0)
        self.assertEqual(diff.summary["removed"], 0)

    def test_below_threshold_stays_added_removed(self):
        old = _doc([_el("a", "text", "Payment terms net 30.", 0)])
        new = _doc([_el("b", "text", "Completely unrelated new clause about insurance.", 0)])
        diff = diff_canonical_documents(old, new, from_version="v1", to_version="v2",
                                        embed_fn=lambda texts: [[0.0, 1.0] if "insurance" in t else [1.0, 0.0] for t in texts])
        # orthogonal vectors → similarity 0 → no semantic match
        self.assertEqual(len(diff.added), 1)
        self.assertEqual(len(diff.removed), 1)
        self.assertEqual(len(diff.modified), 0)


class TestTables(unittest.TestCase):
    def test_table_cell_change_detected(self):
        old = _doc([_el("t1", "table", "", 0, table=_table([["Item", "Qty"], ["Widget", "10"], ["Gadget", "5"]]))])
        new = _doc([_el("t2", "table", "", 0, table=_table([["Item", "Qty"], ["Widget", "12"], ["Gadget", "5"]]))])
        diff = diff_canonical_documents(old, new, from_version="v1", to_version="v2",
                                        embed_fn=_same_vectors)
        self.assertEqual(len(diff.tables), 1)
        cells = diff.tables[0]["cells_changed"]
        self.assertEqual(len(cells), 1)
        self.assertEqual(cells[0]["before"], "10")
        self.assertEqual(cells[0]["after"], "12")

    def test_table_rows_added_removed(self):
        old = _doc([_el("t1", "table", "", 0, table=_table([["Item", "Qty"], ["Widget", "10"]]))])
        new = _doc([_el("t2", "table", "", 0, table=_table([["Item", "Qty"], ["Widget", "10"], ["Gizmo", "3"]]))])
        diff = diff_canonical_documents(old, new, from_version="v1", to_version="v2",
                                        embed_fn=_same_vectors)
        self.assertEqual(len(diff.tables), 1)
        self.assertEqual(diff.tables[0]["total_rows_added"], 1)
        self.assertEqual(diff.tables[0]["total_rows_removed"], 0)

    def test_table_added_wholesale(self):
        old = _doc([_el("a", "text", "Intro.", 0)])
        new = _doc([
            _el("a", "text", "Intro.", 0),
            _el("t1", "table", "", 1, table=_table([["Item", "Qty"], ["Widget", "10"]])),
        ])
        diff = diff_canonical_documents(old, new, from_version="v1", to_version="v2")
        self.assertEqual(len(diff.added), 1)
        self.assertEqual(diff.added[0]["type"], "table")
        self.assertEqual(diff.added[0]["table"]["total_rows_added"], 2)


class TestScopeAndMoves(unittest.TestCase):
    def test_scope_restricts_diff(self):
        old = _doc([
            _el("a", "text", "Payment is due within 30 days.", 0),
            _el("b", "text", "The termination notice period is 60 days.", 1),
        ])
        new = _doc([
            _el("a2", "text", "Payment is due within 45 days.", 0),
            _el("b2", "text", "The termination notice period is 60 days.", 1),
        ])
        diff = diff_canonical_documents(old, new, from_version="v1", to_version="v2", scope=["payment"],
                                        embed_fn=_same_vectors)
        self.assertEqual(len(diff.modified), 1)
        self.assertIn("payment", diff.modified[0]["old_text"].lower())

    def test_moved_identical_element_flagged(self):
        old = _doc([
            _el("h1", "heading", "Section A", 0),
            _el("p1", "text", "The indemnification cap is one million.", 1),
            _el("h2", "heading", "Section B", 2),
        ])
        new = _doc([
            _el("h2", "heading", "Section B", 0),
            _el("h1", "heading", "Section A", 1),
            _el("p1", "text", "The indemnification cap is one million.", 2),
        ])
        diff = diff_canonical_documents(old, new, from_version="v1", to_version="v2")
        self.assertGreaterEqual(len(diff.moved), 1)
        self.assertTrue(any("Section B" in m["text_excerpt"] for m in diff.moved))


if __name__ == "__main__":
    unittest.main()
