"""Table-aware chunking with repeated headers and row boundaries."""

from __future__ import annotations

from document_service.chunking.base import DocumentChunk, estimate_tokens
from document_service.intelligence.canonical.document import CanonicalDocument
from document_service.intelligence.canonical.elements import ElementType


class TabularChunker:
    def __init__(self, max_tokens: int = 700, max_rows: int = 25) -> None:
        self.max_tokens = max_tokens
        self.max_rows = max_rows

    def chunk_document(self, document: CanonicalDocument) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        for element in document.elements:
            if element.element_type != ElementType.TABLE or not element.table_data:
                continue
            chunks.extend(self.chunk_table(element.table_data, {
                "document_id": document.document_id,
                "version_id": document.version_id,
                "element_id": element.element_id,
                "source_pages": element.page_numbers,
                "table_label": element.label,
                # CSV-fallback tables carry their own engine; Docling tables
                # default to docling's parser.
                "extraction": element.metadata.get("extraction") or {"engine": "docling"},
            }))
        return chunks

    def chunk_table(self, table_data: dict, metadata: dict | None = None) -> list[DocumentChunk]:
        cells = table_data.get("cells", [])
        rows_count = int(table_data.get("num_rows", 0) or 0)
        cols_count = int(table_data.get("num_cols", 0) or 0)
        if not cells or rows_count <= 0 or cols_count <= 0:
            return []

        grid = [["" for _ in range(cols_count)] for _ in range(rows_count)]
        for cell in cells:
            row = cell.get("row")
            col = cell.get("column")
            if row is None or col is None:
                continue
            row, col = int(row), int(col)
            if 0 <= row < rows_count and 0 <= col < cols_count:
                grid[row][col] = str(cell.get("text", ""))

        header_rows = [i for i in range(rows_count) if any(
            c.get("column_header") and c.get("row") == i for c in cells
        )]
        header_index = min(header_rows) if header_rows else 0
        header = grid[header_index]
        data_rows = [row for idx, row in enumerate(grid) if idx != header_index]

        result: list[DocumentChunk] = []
        batch: list[list[str]] = []
        for row in data_rows:
            candidate = batch + [row]
            candidate_text = self._render(header, candidate)
            if batch and (len(candidate) > self.max_rows or estimate_tokens(candidate_text) > self.max_tokens):
                result.append(DocumentChunk.create(
                    self._render(header, batch), "table",
                    {**(metadata or {}), "header_repeated": True, "row_count": len(batch)},
                ))
                batch = [row]
            else:
                batch = candidate
        if batch:
            result.append(DocumentChunk.create(
                self._render(header, batch), "table",
                {**(metadata or {}), "header_repeated": True, "row_count": len(batch)},
            ))
        if not data_rows:
            result.append(DocumentChunk.create(
                self._render(header, []), "table",
                {**(metadata or {}), "header_repeated": True, "row_count": 0},
            ))
        return result

    @staticmethod
    def _render(header: list[str], rows: list[list[str]]) -> str:
        def clean(value: str) -> str:
            return str(value).replace("|", "\\|").replace("\n", " ").strip()
        lines = [" | ".join(clean(v) for v in header), " | ".join("---" for _ in header)]
        lines.extend(" | ".join(clean(v) for v in row) for row in rows)
        return "\n".join(lines)
