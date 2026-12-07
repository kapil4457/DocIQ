"""Canonical document model and Docling-to-DocuSama mapping."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from document_service.intelligence.canonical.elements import (
    BoundingBox,
    CanonicalElement,
    ElementType,
)
from document_service.intelligence.canonical.page import CanonicalPage


_LABEL_TYPES = {
    "title": ElementType.HEADING,
    "section_header": ElementType.HEADING,
    "paragraph": ElementType.TEXT,
    "text": ElementType.TEXT,
    "list_item": ElementType.LIST_ITEM,
    "table": ElementType.TABLE,
    "picture": ElementType.PICTURE,
    "key_value_region": ElementType.KEY_VALUE,
    "form": ElementType.FORM,
    "field": ElementType.FIELD,
    "code": ElementType.CODE,
    "formula": ElementType.FORMULA,
    "caption": ElementType.CAPTION,
    "page_header": ElementType.HEADER,
    "page_footer": ElementType.FOOTER,
}


def _label_value(item: Any) -> str:
    label = getattr(item, "label", None)
    if label is None:
        return "unknown"
    value = getattr(label, "value", None)
    if value is not None:
        return str(value).lower()
    return str(label).lower().split(".")[-1]


def _bbox_dict(prov: Any) -> dict[str, Any] | None:
    bbox = getattr(prov, "bbox", None)
    if bbox is None:
        return None
    out: dict[str, Any] = {}
    for source, target in (("l", "l"), ("t", "t"), ("r", "r"), ("b", "b")):
        value = getattr(bbox, source, None)
        if value is not None:
            out[target] = float(value)
    origin = getattr(bbox, "coord_origin", None)
    if origin is not None:
        out["coord_origin"] = str(getattr(origin, "value", origin))
    return out or None


def _table_to_dict(item: Any) -> dict[str, Any]:
    """Preserve cell-level table structure instead of flattening to Markdown."""
    data = getattr(item, "data", None)
    if data is None:
        return {"rows": [], "num_rows": 0, "num_cols": 0, "cells": []}

    cells = []
    for cell in getattr(data, "table_cells", []) or []:
        cell_dict = {
            "text": getattr(cell, "text", "") or "",
            "row": getattr(cell, "start_row_offset_idx", None),
            "column": getattr(cell, "start_col_offset_idx", None),
            "row_span": getattr(cell, "row_span", 1),
            "col_span": getattr(cell, "col_span", 1),
            "column_header": bool(getattr(cell, "column_header", False)),
            "row_header": bool(getattr(cell, "row_header", False)),
        }
        cell_bbox = getattr(cell, "bbox", None)
        if cell_bbox is not None:
            cell_dict["bbox"] = {
                key: getattr(cell_bbox, key, None)
                for key in ("l", "t", "r", "b")
            }
        cells.append(cell_dict)

    return {
        "num_rows": int(getattr(data, "num_rows", 0) or 0),
        "num_cols": int(getattr(data, "num_cols", 0) or 0),
        "cells": cells,
    }


def _parent_ref(item: Any) -> str | None:
    parent = getattr(item, "parent", None)
    if parent is None:
        return None
    return getattr(parent, "cref", None) or str(parent)


@dataclass(slots=True)
class CanonicalDocument:
    """Format-independent document representation used downstream."""

    document_id: str
    version_id: str | None
    file_name: str
    media_type: str
    parser_name: str
    pages: list[CanonicalPage] = field(default_factory=list)
    elements: list[CanonicalElement] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def from_docling(
        cls,
        docling_document: Any,
        source_path: str | Path,
        parser_name: str = "docling",
        version_id: str | None = None,
        image_result: Any | None = None,
    ) -> CanonicalDocument:
        """Map one complete DoclingDocument into the canonical model."""
        path = Path(source_path)
        doc_id = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:32]
        assets = getattr(image_result, "assets", []) if image_result else []
        asset_manifest = [a.to_dict() if hasattr(a, "to_dict") else dict(a) for a in assets]

        page_assets: dict[int, str] = {}
        picture_assets: list[str] = []
        table_assets: list[str] = []
        for asset in asset_manifest:
            asset_id = asset.get("asset_id")
            if asset.get("asset_type") == "page" and asset.get("page_numbers"):
                page_assets[int(asset["page_numbers"][0])] = asset_id
            elif asset.get("asset_type") == "picture":
                picture_assets.append(asset_id)
            elif asset.get("asset_type") == "table":
                table_assets.append(asset_id)

        pages: dict[int, CanonicalPage] = {}
        for key, page_item in (getattr(docling_document, "pages", {}) or {}).items():
            page_no = int(getattr(page_item, "page_no", key))
            size = getattr(page_item, "size", None)
            pages[page_no] = CanonicalPage(
                page_no=page_no,
                width=getattr(size, "width", None) if size else None,
                height=getattr(size, "height", None) if size else None,
                page_image_asset_id=page_assets.get(page_no),
            )

        elements: list[CanonicalElement] = []
        picture_index = 0
        table_index = 0
        iterator = docling_document.iterate_items()
        for order, pair in enumerate(iterator):
            item = pair[0] if isinstance(pair, tuple) else pair
            label = _label_value(item)
            element_type = _LABEL_TYPES.get(label, ElementType.OTHER)
            provenance = list(getattr(item, "prov", None) or [])
            page_numbers = sorted({int(p.page_no) for p in provenance if getattr(p, "page_no", None) is not None})
            boxes = [BoundingBox.from_mapping(_bbox_dict(p)) for p in provenance]
            boxes = [box for box in boxes if box is not None]
            text_value = getattr(item, "text", "") or ""
            table_data = None
            asset_id = None

            if label == "table":
                table_data = _table_to_dict(item)
                if table_index < len(table_assets):
                    asset_id = table_assets[table_index]
                table_index += 1
            elif label == "picture":
                if picture_index < len(picture_assets):
                    asset_id = picture_assets[picture_index]
                picture_index += 1

            self_ref = getattr(item, "self_ref", None)
            element_id = str(self_ref or f"element-{order:08d}")
            metadata = {
                "docling_label": label,
                "docling_type": type(item).__name__,
                "provenance": [
                    {
                        "page_no": int(p.page_no),
                        "bbox": _bbox_dict(p),
                    }
                    for p in provenance
                    if getattr(p, "page_no", None) is not None
                ],
            }
            if hasattr(item, "level"):
                metadata["heading_level"] = getattr(item, "level")
            if hasattr(item, "orig") and getattr(item, "orig", None):
                metadata["original_text"] = getattr(item, "orig")

            element = CanonicalElement(
                element_id=element_id,
                element_type=element_type,
                text=str(text_value),
                order=order,
                page_numbers=page_numbers,
                label=label,
                parent_ref=_parent_ref(item),
                bounding_boxes=boxes,
                table_data=table_data,
                asset_id=asset_id,
                metadata=metadata,
            )
            elements.append(element)
            for page_no in page_numbers:
                pages.setdefault(page_no, CanonicalPage(page_no=page_no)).element_ids.append(element_id)

        # Page images may exist for pages with no extracted elements.
        page_list = [pages[k] for k in sorted(pages)]
        origin = getattr(docling_document, "origin", None)
        metadata = {
            "docling_name": getattr(docling_document, "name", None),
            "docling_version": getattr(docling_document, "version", None),
            "origin_filename": getattr(origin, "filename", None),
            "origin_mimetype": getattr(origin, "mimetype", None),
            "assets": asset_manifest,
        }

        return cls(
            document_id=doc_id,
            version_id=version_id,
            file_name=path.name,
            media_type=(path.suffix.lower().lstrip(".") or "unknown"),
            parser_name=parser_name,
            pages=page_list,
            elements=elements,
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "version_id": self.version_id,
            "file_name": self.file_name,
            "media_type": self.media_type,
            "parser_name": self.parser_name,
            "pages": [p.to_dict() for p in self.pages],
            "elements": [e.to_dict() for e in self.elements],
            "metadata": self.metadata,
            "warnings": self.warnings,
        }
