"""Structure-aware chunking that retains heading and page context."""

from __future__ import annotations

from document_service.chunking.base import BaseChunker, DocumentChunk, estimate_tokens
from document_service.chunking.fallback import FallbackChunker
from document_service.chunking.tabular import TabularChunker
from document_service.intelligence.canonical.document import CanonicalDocument
from document_service.intelligence.canonical.elements import ElementType


class StructuralChunker(BaseChunker):
    def __init__(
        self,
        max_tokens: int = 700,
        max_chars: int = 3500,
        overlap_chars: int = 250,
        tabular_chunker: TabularChunker | None = None,
        min_chunk_chars: int = 0,
    ) -> None:
        self.max_tokens = max_tokens
        self.max_chars = max_chars
        # Pipeline noise floor (MIN_CHUNK_CHARS). When > 0, a buffered text run
        # shorter than this immediately before a TABLE is merged into the table
        # chunk's context instead of being emitted as a doomed standalone chunk
        # (it would be dropped by the pipeline's min-chunk filter anyway).
        self.min_chunk_chars = min_chunk_chars
        self.fallback = FallbackChunker(max_chars=max_chars, overlap_chars=overlap_chars)
        # Tables are chunked INLINE at their document position by a single
        # traversal, so chunk order always matches reading order (a document
        # of paragraph/table/paragraph/table no longer yields all text chunks
        # followed by all table chunks — that scrambled the context that
        # depends on "the paragraph right before this table").
        self.tabular = tabular_chunker or TabularChunker()

    def chunk_document(self, document: CanonicalDocument) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        heading_stack: list[tuple[int, str]] = []
        buffer: list[str] = []
        current_elements: list[str] = []
        current_pages: set[int] = set()
        current_extractions: list[dict] = []

        def current_heading_path() -> list[str]:
            return [title for _, title in heading_stack]

        def provenance() -> dict:
            """Extraction provenance of the buffered elements.

            Elements without an explicit "extraction" key were produced by the
            primary parser (docling/text_parser). Fallback elements carry
            {"engine": "nebius_vlm", "model": ...}. A chunk mixing both gets
            engine="mixed" with per-engine counts.
            """
            engines: list[str] = []
            models: list[str] = []
            for extraction in current_extractions:
                engine = extraction.get("engine")
                if engine:
                    engines.append(engine)
                if extraction.get("model"):
                    models.append(extraction["model"])
            if not engines:
                # No explicit provenance anywhere -> all primary parser.
                return {"engine": document.parser_name or "unknown"}
            unique = sorted(set(engines))
            if len(unique) == 1:
                out = {"engine": unique[0]}
                if models:
                    out["model"] = models[-1]
                return out
            return {"engine": "mixed", "engines": {e: engines.count(e) for e in unique}}

        def flush() -> None:
            nonlocal buffer, current_elements, current_pages, current_extractions
            text = "\n\n".join(part for part in buffer if part).strip()
            if text:
                metadata = {
                    "document_id": document.document_id,
                    "version_id": document.version_id,
                    "heading_path": current_heading_path(),
                    "source_element_ids": current_elements.copy(),
                    "source_pages": sorted(current_pages),
                    # Provenance from the underlying elements (engine/model);
                    # fallback elements carry {"engine": "nebius_vlm", ...}.
                    "extraction": provenance(),
                }
                chunks.extend(self.fallback.split_text(text, metadata, "text"))
            buffer = []
            current_elements = []
            current_pages = set()
            current_extractions = []

        for element in sorted(document.elements, key=lambda e: e.order):
            if element.element_type == ElementType.HEADING:
                flush()
                heading = element.text.strip()
                if heading:
                    raw_level = element.metadata.get("heading_level")
                    try:
                        level = max(1, int(raw_level)) if raw_level is not None else 1
                    except (TypeError, ValueError):
                        level = 1

                    # Retain ancestor headings instead of replacing the
                    # complete path whenever a subsection heading appears.
                    heading_stack[:] = [
                        (existing_level, title)
                        for existing_level, title in heading_stack
                        if existing_level < level
                    ]
                    heading_stack.append((level, heading))
                continue

            if element.element_type == ElementType.TABLE:
                # Merge a short buffered lead-in (e.g. "The following penalty
                # schedule applies to late delivery of the Widget:") into the
                # table context instead of flushing it as its own chunk —
                # standalone it sits below the min-chunk noise floor and would
                # be dropped, orphaning the table from its caption.
                pending_text = "\n\n".join(part for part in buffer if part).strip()
                merge_pending = (
                    self.min_chunk_chars > 0
                    and 0 < len(pending_text) < self.min_chunk_chars
                )
                if merge_pending:
                    buffer = []
                    current_elements = []
                    current_pages = set()
                    current_extractions = []
                else:
                    flush()
                # Tables are chunked inline here by TabularChunker, so the
                # emitted chunk order mirrors the document order.
                if element.table_data:
                    chunks.extend(self.tabular.chunk_table(element.table_data, {
                        "document_id": document.document_id,
                        "version_id": document.version_id,
                        "element_id": element.element_id,
                        "source_pages": sorted(element.page_numbers),
                        "table_label": element.label,
                        "heading_path": current_heading_path(),
                        "table_context": pending_text if merge_pending else "",
                        # CSV-fallback tables carry their own engine; Docling
                        # tables default to docling's parser.
                        "extraction": element.metadata.get("extraction") or {"engine": "docling"},
                    }))
                continue

            if element.element_type == ElementType.PICTURE:
                flush()
                # A VLM-generated description is useful searchable text;
                # the raw image itself remains an asset, not a text chunk.
                if element.text.strip():
                    metadata = {
                        "document_id": document.document_id,
                        "version_id": document.version_id,
                        "heading_path": current_heading_path(),
                        "source_element_ids": [element.element_id],
                        "source_pages": sorted(element.page_numbers),
                        "asset_id": element.asset_id,
                        "label": element.label,
                        "extraction": element.metadata.get("extraction") or {"engine": "docling"},
                    }
                    chunks.extend(
                        self.fallback.split_text(
                            element.text.strip(), metadata, "image_description"
                        )
                    )
                continue

            # Forms and fields may contain meaningful extracted values;
            # retain their text instead of discarding them.
            text = element.text.strip()
            if not text:
                continue

            candidate = "\n\n".join(buffer + [text])
            if buffer and (
                len(candidate) > self.max_chars
                or estimate_tokens(candidate) > self.max_tokens
            ):
                flush()

            buffer.append(text)
            current_elements.append(element.element_id)
            current_pages.update(element.page_numbers)
            if element.metadata.get("extraction"):
                current_extractions.append(element.metadata["extraction"])

        flush()
        return chunks
