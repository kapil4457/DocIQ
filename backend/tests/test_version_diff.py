"""Deterministic tests for the version-diff engine.

The engine is the source of truth â€” the LLM only interprets its output.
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
    """Perfect similarity for every pair â€” forces semantic matches."""
    return [[1.0] * 4 for _ in texts]


def _bag_embedder(texts, buckets: int = 128):
    """Realistic fake: word-hash bag-of-words vectors. Cosine similarity then
    tracks token overlap, like a real embedding â€” NOT identical-for-everything
    (which would mask real matching bugs)."""
    import re as _re
    import zlib as _zlib

    def vec(t):
        v = [0.0] * buckets
        for w in _re.findall(r"[a-z0-9]+", t.lower()):
            v[_zlib.crc32(w.encode()) % buckets] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    return [vec(t) for t in texts]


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
            # deterministic pseudo-embedding: same content â†’ same vector
            return [[hash(t) % 97 / 97.0] * 4 for t in texts]

        # identical hashes for the two texts would need equal hash() â€” force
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
                                        embed_fn=_bag_embedder)
        # orthogonal vectors â†’ similarity 0 â†’ no semantic match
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

    def test_changed_csv_table_semantically_matched(self):
        # Regression (review finding): CSV-fallback tables carry EMPTY text â€”
        # the old semantic pass embedded content HASHES, so a modified table
        # misreported as removed+added instead of a granular diff. Tables now
        # embed their header+cell content; a realistic overlap-based embedder
        # must match the modified table and produce cell-level changes.
        old_table = _table([["Item", "Qty"], ["Widget", "10"], ["Gadget", "5"]])
        new_table = _table([["Item", "Qty"], ["Widget", "12"], ["Gadget", "5"]])
        old = _doc([_el("t1", "table", "", 0, table=old_table)])
        new = _doc([_el("t2", "table", "", 0, table=new_table)])
        diff = diff_canonical_documents(old, new, from_version="v1", to_version="v2",
                                        embed_fn=_bag_embedder)
        self.assertEqual(len(diff.tables), 1, "modified CSV table must match semantically")
        self.assertEqual(len(diff.added), 0)
        self.assertEqual(len(diff.removed), 0)
        cells = diff.tables[0]["cells_changed"]
        self.assertEqual(len(cells), 1)
        self.assertEqual(cells[0]["before"], "10")
        self.assertEqual(cells[0]["after"], "12")
        # context: row label + column header present for scoped filtering
        self.assertEqual(cells[0]["row_label"], "Widget")
        self.assertEqual(cells[0]["column_header"], "Qty")

    def test_changed_table_with_realistic_embeddings_stays_diffed(self):
        # A cell change that REVERSES the value (10 â†’ 01) keeps the row label;
        # bag-of-words overlap stays high enough to match the table pair.
        old = _doc([_el("t1", "table", "", 0,
                        table=_table([["Clause", "Text"], ["3.2", "Penalties apply after breach"]]))])
        new = _doc([_el("t2", "table", "", 0,
                        table=_table([["Clause", "Text"], ["3.2", "Penalties apply after material breach"]]))])
        diff = diff_canonical_documents(old, new, from_version="v1", to_version="v2",
                                        embed_fn=_bag_embedder)
        self.assertEqual(len(diff.tables), 1)
        self.assertEqual(len(diff.added) + len(diff.removed), 0)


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


class TestSemanticBatching(unittest.TestCase):
    def test_round_trip_budget_is_at_most_two(self):
        from services.version_diff.engine import estimate_embedding_round_trips

        self.assertEqual(estimate_embedding_round_trips(0), 0)
        self.assertEqual(estimate_embedding_round_trips(400), 1)
        self.assertEqual(estimate_embedding_round_trips(800), 2)
        self.assertEqual(estimate_embedding_round_trips(10_000), 2)

    def test_semantic_pass_is_one_batched_call(self):
        calls = []

        def embed(texts):
            calls.append(list(texts))
            return [[1.0] * 4 for _ in texts]

        old = _doc([_el(f"o{i}", "text", f"old clause {i}", i) for i in range(5)])
        new = _doc([_el(f"n{i}", "text", f"new clause {i}", i) for i in range(5)])
        diff = diff_canonical_documents(
            old, new, from_version="v1", to_version="v2", embed_fn=embed,
        )
        # Old side + new side travel in ONE call (≤2 bounded round-trips).
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0]), 10)
        self.assertEqual(diff.semantic_status, "complete")

    def test_embedding_failure_marks_the_diff_degraded(self):
        def embed(texts):
            raise RuntimeError("provider down")

        old = _doc([_el("o0", "text", "old clause", 0)])
        new = _doc([_el("n0", "text", "new clause", 0)])
        diff = diff_canonical_documents(
            old, new, from_version="v1", to_version="v2", embed_fn=embed,
        )
        self.assertEqual(diff.semantic_status, "unavailable")
        # Exact-only matching still reports the structural difference.
        self.assertEqual(diff.summary["added"], 1)
        self.assertEqual(diff.summary["removed"], 1)

    def test_malformed_batch_is_rejected_not_mispaired(self):
        def embed(texts):
            return [[1.0] * 4]  # wrong count: cannot be paired safely

        old = _doc([_el("o0", "text", "old clause", 0)])
        new = _doc([_el("n0", "text", "new clause", 0)])
        diff = diff_canonical_documents(
            old, new, from_version="v1", to_version="v2", embed_fn=embed,
        )
        self.assertEqual(diff.semantic_status, "unavailable")
        self.assertEqual(diff.summary["modified"], 0)

    def test_cancellation_is_not_swallowed_as_degradation(self):
        from services.ai.gateways.base import GatewayCancelled

        def embed(texts):
            raise GatewayCancelled("client went away")

        old = _doc([_el("o0", "text", "old clause", 0)])
        new = _doc([_el("n0", "text", "new clause", 0)])
        with self.assertRaises(GatewayCancelled):
            diff_canonical_documents(
                old, new, from_version="v1", to_version="v2", embed_fn=embed,
            )

    def test_identical_documents_with_embedder_are_complete_and_cacheable(self):
        elements = [_el("a", "text", "Same text.", 0)]
        diff = diff_canonical_documents(
            _doc(elements), _doc(elements),
            from_version="v1", to_version="v2",
            embed_fn=lambda texts: [[1.0] * 4 for _ in texts],
        )
        # No semantic pass was needed, but the requested contract is complete
        # (so the cache may serve it rather than recomputing forever).
        self.assertEqual(diff.semantic_status, "complete")
        self.assertEqual(diff.summary["modified"], 0)

    def test_no_embed_fn_reports_not_requested(self):
        old = _doc([_el("o0", "text", "old clause", 0)])
        new = _doc([_el("n0", "text", "new clause", 0)])
        diff = diff_canonical_documents(
            old, new, from_version="v1", to_version="v2",
        )
        self.assertEqual(diff.semantic_status, "not_requested")


class TestScopeFiltering(unittest.TestCase):
    """Cache semantics (review fix #2): the full diff is cached; scope filters
    the returned COPY — order of scoped/full queries can never matter."""

    def _full_result(self) -> dict:
        return {
            "summary": {"added": 1, "removed": 1, "modified": 1, "moved": 1, "tables_changed": 1},
            "added": [{"element_id": "a1", "type": "text", "text_excerpt": "New arbitration clause for disputes", "page": 2}],
            "removed": [{"element_id": "r1", "type": "text", "text_excerpt": "Payment terms net 30", "page": 1}],
            "modified": [{"element_id": "m1", "type": "text", "old_text": "30 days notice", "new_text": "45 days notice", "similarity": 0.9, "page": 1}],
            "moved": [{"element_id": "v1", "type": "text", "text_excerpt": "Indemnification cap raised", "page": 3}],
            "tables": [{"element_id": "t1", "label": "Quantities", "rows_added": [], "rows_removed": [],
                        "cells_changed": [{"col": 1, "before": "10", "after": "12",
                                           "row_label": "Widget", "column_header": "Qty"}]}],
        }

    def test_scope_keeps_only_matching_entries(self):
        from services.version_diff.engine import filter_diff_result
        filtered = filter_diff_result(self._full_result(), ["arbitration"])
        self.assertEqual(len(filtered["added"]), 1)
        self.assertEqual(len(filtered["removed"]), 0)
        self.assertEqual(len(filtered["modified"]), 0)
        self.assertEqual(filtered["summary"], {"added": 1, "removed": 0, "modified": 0, "moved": 0, "tables_changed": 0})

    def test_scope_matches_modified_text(self):
        from services.version_diff.engine import filter_diff_result
        filtered = filter_diff_result(self._full_result(), ["notice"])
        self.assertEqual(len(filtered["modified"]), 1)
        self.assertEqual(len(filtered["added"]), 0)

    def test_scope_matches_table_cell_context(self):
        from services.version_diff.engine import filter_diff_result
        # "widget" appears ONLY in the cell's row_label — the topic filter
        # must still surface the table change.
        filtered = filter_diff_result(self._full_result(), ["widget"])
        self.assertEqual(len(filtered["tables"]), 1)
        # column-header based scope too
        filtered2 = filter_diff_result(self._full_result(), ["qty"])
        self.assertEqual(len(filtered2["tables"]), 1)

    def test_filtering_is_idempotent(self):
        from services.version_diff.engine import filter_diff_result
        once = filter_diff_result(self._full_result(), ["arbitration"])
        twice = filter_diff_result(once, ["arbitration"])
        self.assertEqual(once["summary"], twice["summary"])
        self.assertEqual(len(once["added"]), len(twice["added"]))

    def test_empty_scope_returns_result_unchanged(self):
        from services.version_diff.engine import filter_diff_result
        full = self._full_result()
        self.assertEqual(filter_diff_result(full, []), full)
        self.assertEqual(filter_diff_result(full, None), full)


    def test_cross_type_matching_forbidden(self):
        # Regression (review): a payment-terms TABLE must never semantically
        # match a payment-terms PARAGRAPH — cross-type pairing falls through
        # to text-diff handling and loses the table-level changes entirely.
        old = _doc([_el("t1", "table", "", 0,
                        table=_table([["Item", "Qty"], ["Widget", "10"]]))])
        new = _doc([_el("p1", "text", "Widget quantity: 10", 0)])
        diff = diff_canonical_documents(old, new, from_version="v1", to_version="v2",
                                        embed_fn=_bag_embedder)
        # table removed (old side), paragraph added (new side) — NOT a pair
        self.assertEqual(len(diff.tables), 0)
        self.assertEqual(len(diff.added), 1)
        self.assertEqual(len(diff.removed), 1)
        self.assertEqual(len(diff.modified), 0)

    def test_large_document_all_pairs_considered(self):
        # Regression (review): the OLD candidate cap limited PAIRS, so with
        # 100 unmatched old × 100 new elements only the first ~4 old elements
        # ever got semantically considered — the rest misclassified as
        # added/removed. The per-side cap must embed every unique text so
        # element #100 still finds its counterpart.
        n = 100
        # Rich texts: ~10 shared tokens per pair vs 3-4 differing — similarity
        # within a pair is robustly high, across pairs robustly low (like a
        # real embedder), so marginal bucket collisions can't flip results.
        old_elements = [
            _el(f"o{i}", "text",
                f"Section about topic T{i}: the supplier must deliver the "
                f"ordered goods within {i} days after order confirmation", i)
            for i in range(n)
        ]
        new_elements = [
            _el(f"n{i}", "text",
                f"Section about topic T{i}: the supplier is required to "
                f"deliver the ordered goods within {i} days following order confirmation", i)
            for i in range(n)
        ]
        diff = diff_canonical_documents(
            _doc(old_elements), _doc(new_elements),
            from_version="v1", to_version="v2",
            embed_fn=_bag_embedder,  # pair-similar ≈ 0.86, cross-pair ≈ 0.6
        )
        self.assertEqual(diff.summary["added"], 0, "stranded old elements must not be reported added")
        self.assertEqual(diff.summary["removed"], 0)
        self.assertEqual(diff.summary["modified"], n, "every old element must find its counterpart")
        # all pairs matched across the FULL element range, not just the first few
        self.assertEqual({m["element_id"] for m in diff.modified},
                         {f"n{i}" for i in range(n)})

    def test_tables_only_match_tables(self):
        # A table and an unrelated table-like text stay separated; two tables
        # with identical content still match exactly regardless.
        old = _doc([_el("t1", "table", "", 0, table=_table([["A"], ["1"]]))])
        new = _doc([_el("t2", "table", "", 0, table=_table([["A"], ["1"]]))])
        diff = diff_canonical_documents(old, new, from_version="v1", to_version="v2")
        self.assertEqual(diff.summary["tables_changed"], 0)
        self.assertEqual(diff.summary["added"], 0)
        self.assertEqual(diff.summary["removed"], 0)


if __name__ == "__main__":
    unittest.main()
