"""Chunk ordering: tables must appear inline in reading order (review P1).

A document of Heading / Paragraph / Table / Paragraph / Table / Paragraph
must produce chunks in exactly that order — not text-first-then-tables.
"""

import unittest

from document_service.chunking.structural import StructuralChunker
from document_service.intelligence.canonical.document import CanonicalDocument
from document_service.intelligence.canonical.elements import CanonicalElement, ElementType


def _table(num_rows: int = 2, label: str = "x") -> dict:
    cells = [
        {"row": r, "column": c, "text": f"h{c}" if r == 0 else f"cell{label}{r}{c}",
         "column_header": r == 0}
        for r in range(num_rows)
        for c in range(2)
    ]
    return {"num_rows": num_rows, "num_cols": 2, "cells": cells}


def _document() -> CanonicalDocument:
    doc = CanonicalDocument(
        document_id="d-1", version_id="v-1", file_name="test.md",
        media_type="text/markdown", parser_name="docling",
    )
    def add(eid, etype, text=None, table=None):
        doc.elements.append(CanonicalElement(
            element_id=eid, element_type=etype, text=text, table_data=table,
            order=len(doc.elements), metadata={},
        ))
    add("e1", ElementType.HEADING, "Title")
    add("e2", ElementType.TEXT, "Paragraph A")
    add("e3", ElementType.TABLE, table=_table(label="a"))
    add("e4", ElementType.TEXT, "Paragraph B")
    add("e5", ElementType.TABLE, table=_table(label="b"))
    add("e6", ElementType.TEXT, "Paragraph C")
    return doc


class TestChunkOrdering(unittest.TestCase):
    def test_tables_interleave_in_reading_order(self):
        chunks = StructuralChunker().chunk_document(_document())
        texts = [c.text for c in chunks]
        self.assertTrue(any("Paragraph A" in t for t in texts))
        self.assertTrue(any("Paragraph B" in t for t in texts))
        self.assertTrue(any("Paragraph C" in t for t in texts))

        # First table chunk (contains header h0/h1 + cell rows) must appear
        # between "Paragraph A" and "Paragraph B" in the emitted order.
        positions = {t: i for i, t in enumerate(texts)}
        para_a = next(i for t, i in positions.items() if "Paragraph A" in t)
        para_b = next(i for t, i in positions.items() if "Paragraph B" in t)
        table_a = next(i for t, i in positions.items() if "cella11" in t)
        table_b = next(i for t, i in positions.items() if "cellb11" in t)
        self.assertLess(para_a, table_a < para_b, "table A must come between paragraphs")
        self.assertLess(table_b, positions[next(t for t, i in positions.items() if "Paragraph C" in t)],
                        "table B must come before Paragraph C")

    def test_table_metadata_carries_element_context(self):
        chunks = StructuralChunker().chunk_document(_document())
        table_chunks = [c for c in chunks if c.chunk_type == "table"]
        self.assertEqual(len(table_chunks), 2)
        for chunk in table_chunks:
            self.assertIn("table_label", chunk.metadata or {})
            self.assertIn("element_id", chunk.metadata or {})

    def test_tables_without_data_are_skipped(self):
        doc = _document()
        doc.elements[2].table_data = None
        doc.elements[4].table_data = None
        chunks = StructuralChunker().chunk_document(doc)
        self.assertFalse(any(c.chunk_type == "table" for c in chunks))

    def test_short_lead_in_merges_into_table_context(self):
        """A buffered paragraph shorter than min_chunk_chars directly before a
        table merges into the table chunk (with the heading path) instead of
        becoming a standalone chunk that the pipeline's noise floor would drop
        (review finding: the Widget penalty table vanished from the index)."""
        doc = CanonicalDocument(
            document_id="d-2", version_id="v-1", file_name="test.md",
            media_type="text/markdown", parser_name="docling",
        )
        def add(eid, etype, text=None, table=None, heading_level=None):
            doc.elements.append(CanonicalElement(
                element_id=eid, element_type=etype, text=text, table_data=table,
                order=len(doc.elements),
                metadata={"heading_level": heading_level} if heading_level else {},
            ))
        add("h1", ElementType.HEADING, "5. Penalties for late delivery", heading_level=2)
        add("p1", ElementType.TEXT, "The following penalty schedule applies to late delivery of the Widget:")
        add("t1", ElementType.TABLE, table=_table(label="pen"))

        chunks = StructuralChunker(min_chunk_chars=80).chunk_document(doc)
        table_chunks = [c for c in chunks if c.chunk_type == "table"]
        self.assertEqual(len(table_chunks), 1)
        text = table_chunks[0].text
        # lead-in and heading context travel with the rows
        self.assertIn("The following penalty schedule applies", text)
        self.assertIn("Table: 5. Penalties for late delivery", text)
        self.assertIn("cellpen11", text)
        # and no doomed standalone paragraph chunk was emitted
        self.assertFalse(any(c.chunk_type == "text" and "penalty schedule" in (c.text or "")
                             for c in chunks))

    def test_multi_row_headers_are_merged(self):
        from document_service.chunking.tabular import TabularChunker

        cells = [
            {"row": 0, "column": 0, "text": "Financials", "column_header": True},
            {"row": 0, "column": 1, "text": "", "column_header": True},
            {"row": 1, "column": 0, "text": "Revenue", "column_header": True},
            {"row": 1, "column": 1, "text": "Margin", "column_header": True},
            {"row": 2, "column": 0, "text": "100"},
            {"row": 2, "column": 1, "text": "20%"},
        ]
        table = {"num_rows": 3, "num_cols": 2, "cells": cells}
        chunks = TabularChunker().chunk_table(table)
        self.assertEqual(len(chunks), 1)
        header_line = chunks[0].text.splitlines()[0]
        self.assertIn("Financials / Revenue", header_line)
        self.assertIn("Margin", header_line)
        self.assertNotIn("100", header_line)  # data row not swallowed into header


if __name__ == "__main__":
    unittest.main()
