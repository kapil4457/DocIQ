"""Format-independent inventory of content extracted by Docling."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class LocationProfile:
    """Content statistics for one page/slide-like provenance location."""

    page_no: int
    element_counts: dict[str, int] = field(default_factory=dict)
    text_item_count: int = 0
    text_char_count: int = 0
    word_count: int = 0
    table_count: int = 0
    picture_count: int = 0
    picture_image_ref_count: int = 0
    has_page_image: bool = False


@dataclass(slots=True)
class DocumentProfile:
    file_name: str | None
    file_extension: str | None
    media_type: str | None
    parser_name: str | None
    docling_document_name: str | None
    docling_schema_version: str | None
    content_counts: dict[str, int]
    total_elements: int
    total_groups: int
    text_item_count: int
    non_empty_text_item_count: int
    total_text_chars: int
    total_words: int
    total_tables: int
    total_table_cells: int
    total_pictures: int
    pictures_with_image_reference: int
    label_counts: dict[str, int]
    table_dimensions: list[dict[str, int]]
    elements_with_provenance: int
    elements_without_provenance: int
    location_count: int
    locations_with_page_images: int
    locations: list[LocationProfile]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


class DocumentProfiler:
    """Produce format-independent extraction statistics from DoclingDocument."""

    COLLECTIONS = {
        "texts": "text",
        "tables": "table",
        "pictures": "picture",
        "key_value_items": "key_value",
        "form_items": "form",
        "field_regions": "field_region",
        "field_items": "field",
        "groups": "group",
        "tracks": "track",
    }

    def profile(
        self,
        document: Any,
        source_path: str | Path | None = None,
        parser_name: str | None = None,
    ) -> DocumentProfile:
        if document is None:
            raise ValueError("DoclingDocument cannot be None")

        path = Path(source_path) if source_path is not None else None
        origin = getattr(document, "origin", None)
        file_name = path.name if path else getattr(origin, "filename", None)
        extension = path.suffix.lower() if path else self._extension(file_name)
        media_type = getattr(origin, "mimetype", None)

        counts: dict[str, int] = {}
        for attr, output_name in self.COLLECTIONS.items():
            value = getattr(document, attr, None)
            try:
                counts[output_name] = len(value) if value is not None else 0
            except TypeError:
                counts[output_name] = 0

        locations: dict[int, dict[str, Any]] = defaultdict(self._new_location)
        labels: Counter[str] = Counter()
        text_items = nonempty_text_items = total_chars = total_words = 0
        total_table_cells = 0
        total_pictures = picture_refs = 0
        with_prov = without_prov = 0
        total_elements = 0
        table_dimensions: list[dict[str, int]] = []

        for item, _level in document.iterate_items():
            total_elements += 1
            label = self._label(item)
            labels[label] += 1
            provenance = list(getattr(item, "prov", None) or [])
            if provenance:
                with_prov += 1
            else:
                without_prov += 1

            text = getattr(item, "text", None)
            if isinstance(text, str):
                text_items += 1
                if text.strip():
                    cleaned = text.strip()
                    nonempty_text_items += 1
                    total_chars += len(cleaned)
                    total_words += len(cleaned.split())

            if label == "picture":
                total_pictures += 1
                picture_refs += int(getattr(item, "image", None) is not None)
            elif label == "table":
                data = getattr(item, "data", None)
                cells = list(getattr(data, "table_cells", []) or []) if data else []
                total_table_cells += len(cells)
                table_dimensions.append({
                    "rows": int(getattr(data, "num_rows", 0) or 0) if data else 0,
                    "columns": int(getattr(data, "num_cols", 0) or 0) if data else 0,
                    "cells": len(cells),
                })

            for prov in provenance:
                page_no = getattr(prov, "page_no", None)
                if page_no is None:
                    continue
                try:
                    page_no = int(page_no)
                except (TypeError, ValueError):
                    continue
                stats = locations[page_no]
                stats["element_counts"][label] += 1
                if label not in {"table", "picture"} and isinstance(text, str) and text.strip():
                    stats["text_item_count"] += 1
                    stats["text_char_count"] += len(text.strip())
                    stats["word_count"] += len(text.split())
                elif label == "table":
                    stats["table_count"] += 1
                elif label == "picture":
                    stats["picture_count"] += 1
                    if getattr(item, "image", None) is not None:
                        stats["picture_image_ref_count"] += 1

        page_images = 0
        pages = getattr(document, "pages", {}) or {}
        for key, page in pages.items():
            page_no = int(getattr(page, "page_no", key))
            locations[page_no]["has_page_image"] = getattr(page, "image", None) is not None
            page_images += int(locations[page_no]["has_page_image"])

        location_profiles = [
            LocationProfile(
                page_no=page_no,
                element_counts=dict(stats["element_counts"]),
                text_item_count=stats["text_item_count"],
                text_char_count=stats["text_char_count"],
                word_count=stats["word_count"],
                table_count=stats["table_count"],
                picture_count=stats["picture_count"],
                picture_image_ref_count=stats["picture_image_ref_count"],
                has_page_image=stats["has_page_image"],
            )
            for page_no, stats in sorted(locations.items())
        ]

        return DocumentProfile(
            file_name=file_name,
            file_extension=extension,
            media_type=media_type,
            parser_name=parser_name,
            docling_document_name=getattr(document, "name", None),
            docling_schema_version=getattr(document, "version", None),
            content_counts=counts,
            total_elements=total_elements,
            total_groups=counts.get("group", 0),
            text_item_count=text_items,
            non_empty_text_item_count=nonempty_text_items,
            total_text_chars=total_chars,
            total_words=total_words,
            total_tables=counts.get("table", 0),
            total_table_cells=total_table_cells,
            total_pictures=total_pictures,
            pictures_with_image_reference=picture_refs,
            label_counts=dict(labels),
            table_dimensions=table_dimensions,
            elements_with_provenance=with_prov,
            elements_without_provenance=without_prov,
            location_count=len(location_profiles),
            locations_with_page_images=page_images,
            locations=location_profiles,
        )

    @staticmethod
    def _new_location() -> dict[str, Any]:
        return {
            "element_counts": Counter(), "text_item_count": 0,
            "text_char_count": 0, "word_count": 0,
            "table_count": 0, "picture_count": 0,
            "picture_image_ref_count": 0,
            "has_page_image": False,
        }

    @staticmethod
    def _label(item: Any) -> str:
        label = getattr(item, "label", None)
        if label is None:
            return "unknown"
        value = getattr(label, "value", None)
        return str(value if value is not None else label).lower().split(".")[-1]

    @staticmethod
    def _extension(file_name: str | None) -> str | None:
        return Path(file_name).suffix.lower() if file_name else None
