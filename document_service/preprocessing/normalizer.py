"""Deterministic text normalization while preserving structural boundaries."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from document_service.intelligence.canonical.document import CanonicalDocument
from document_service.intelligence.canonical.elements import ElementType


class TextNormalizer:
    """Normalize extracted text and table cells without flattening structure."""

    _ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\ufeff]")
    _CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
    _MULTI_SPACE = re.compile(r"[ \t\xa0]+")
    _EXCESS_NEWLINES = re.compile(r"\n{3,}")

    def normalize_text(self, value: str) -> str:
        if not value:
            return ""
        value = unicodedata.normalize("NFKC", value)
        value = value.replace("\r\n", "\n").replace("\r", "\n")
        value = self._ZERO_WIDTH.sub("", value)
        value = self._CONTROL.sub("", value)
        lines = [self._MULTI_SPACE.sub(" ", line).strip() for line in value.split("\n")]
        value = "\n".join(lines)
        value = self._EXCESS_NEWLINES.sub("\n\n", value)
        return value.strip()

    def normalize_document(self, document: CanonicalDocument) -> CanonicalDocument:
        for element in document.elements:
            element.text = self.normalize_text(element.text)
            if element.table_data:
                for cell in element.table_data.get("cells", []):
                    cell["text"] = self.normalize_text(str(cell.get("text", "")))
        document.metadata["normalization"] = {
            "unicode": "NFKC",
            "whitespace": "normalized",
            "structure_preserved": True,
        }
        return document
