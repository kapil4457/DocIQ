"""Length-based fallback splitter for oversized text blocks."""

from __future__ import annotations

import re

from document_service.chunking.base import DocumentChunk


class FallbackChunker:
    """Split long text without cutting blindly at arbitrary page boundaries."""

    def __init__(self, max_chars: int = 4000, overlap_chars: int = 300) -> None:
        if max_chars <= 0 or overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("Require max_chars > overlap_chars >= 0")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def split_text(self, text: str, metadata: dict | None = None, chunk_type: str = "text") -> list[DocumentChunk]:
        text = text.strip()
        if not text:
            return []
        if len(text) <= self.max_chars:
            return [DocumentChunk.create(text, chunk_type, metadata)]

        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
        segments: list[str] = []
        current = ""
        for paragraph in paragraphs or [text]:
            if len(paragraph) > self.max_chars:
                if current:
                    segments.append(current)
                    current = ""
                start = 0
                while start < len(paragraph):
                    end = min(start + self.max_chars, len(paragraph))
                    if end < len(paragraph):
                        boundary = max(paragraph.rfind(". ", start, end), paragraph.rfind(" ", start, end))
                        if boundary > start + self.max_chars // 2:
                            end = boundary + 1
                    segments.append(paragraph[start:end].strip())
                    if end >= len(paragraph):
                        break
                    start = max(end - self.overlap_chars, start + 1)
                continue
            candidate = f"{current}\n\n{paragraph}" if current else paragraph
            if len(candidate) > self.max_chars:
                segments.append(current)
                current = paragraph
            else:
                current = candidate
        if current:
            segments.append(current)

        chunks: list[DocumentChunk] = []
        for index, segment in enumerate(segments):
            chunks.append(DocumentChunk.create(
                segment,
                chunk_type,
                {**(metadata or {}), "split_index": index},
            ))
        return chunks
