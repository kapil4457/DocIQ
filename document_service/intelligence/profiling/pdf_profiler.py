"""PDF-specific page profiling layered on top of Docling extraction."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class PDFPageProfile:
    page_no: int
    width: float | None = None
    height: float | None = None
    text_item_count: int = 0
    text_char_count: int = 0
    word_count: int = 0
    table_count: int = 0
    picture_count: int = 0
    picture_image_count: int = 0
    has_page_image: bool = False
    element_counts: dict[str, int] = field(default_factory=dict)
    review_reasons: list[str] = field(default_factory=list)
    needs_review: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class PDFDocumentProfile:
    total_pages: int
    pages: list[PDFPageProfile]
    total_text_chars: int
    total_tables: int
    total_pictures: int
    total_items: int

    @property
    def pages_needing_review(self) -> list[PDFPageProfile]:
        return [page for page in self.pages if page.needs_review]

    def to_dict(self) -> dict:
        return {
            "total_pages": self.total_pages,
            "total_text_chars": self.total_text_chars,
            "total_tables": self.total_tables,
            "total_pictures": self.total_pictures,
            "total_items": self.total_items,
            "pages": [page.to_dict() for page in self.pages],
        }


class PDFProfiler:
    """Measure content available on each page of a Docling PDF result."""

    def __init__(self, min_text_chars: int = 40) -> None:
        if min_text_chars < 0:
            raise ValueError("min_text_chars cannot be negative")
        self.min_text_chars = min_text_chars

    def profile(self, document: Any) -> PDFDocumentProfile:
        if document is None:
            raise ValueError("DoclingDocument cannot be None")

        pages: dict[int, PDFPageProfile] = {}
        for key, page in (getattr(document, "pages", {}) or {}).items():
            page_no = int(getattr(page, "page_no", key))
            size = getattr(page, "size", None)
            pages[page_no] = PDFPageProfile(
                page_no=page_no,
                width=getattr(size, "width", None) if size else None,
                height=getattr(size, "height", None) if size else None,
                has_page_image=getattr(page, "image", None) is not None,
            )

        total_items = 0
        total_tables = total_pictures = 0
        for item, _level in document.iterate_items():
            total_items += 1
            label = self._label(item)
            text = getattr(item, "text", None)
            provenance = list(getattr(item, "prov", None) or [])
            page_numbers = {int(p.page_no) for p in provenance if getattr(p, "page_no", None) is not None}
            if label == "table":
                total_tables += 1
            elif label == "picture":
                total_pictures += 1

            for page_no in page_numbers:
                page = pages.setdefault(page_no, PDFPageProfile(page_no=page_no))
                page.element_counts[label] = page.element_counts.get(label, 0) + 1
                if label == "table":
                    page.table_count += 1
                elif label == "picture":
                    page.picture_count += 1
                    page.picture_image_count += int(getattr(item, "image", None) is not None)
                elif isinstance(text, str) and text.strip():
                    cleaned = text.strip()
                    page.text_item_count += 1
                    page.text_char_count += len(cleaned)
                    page.word_count += len(cleaned.split())

        for page in pages.values():
            if page.text_char_count < self.min_text_chars and page.table_count == 0:
                page.needs_review = True
                page.review_reasons.append("low_extracted_text")
            if page.picture_count > page.picture_image_count:
                page.needs_review = True
                page.review_reasons.append("picture_image_reference_missing")

        ordered = [pages[key] for key in sorted(pages)]
        return PDFDocumentProfile(
            total_pages=len(ordered),
            pages=ordered,
            total_text_chars=sum(p.text_char_count for p in ordered),
            total_tables=total_tables,
            total_pictures=total_pictures,
            total_items=total_items,
        )

    @staticmethod
    def _label(item: Any) -> str:
        label = getattr(item, "label", None)
        if label is None:
            return "unknown"
        value = getattr(label, "value", None)
        return str(value if value is not None else label).lower().split(".")[-1]
