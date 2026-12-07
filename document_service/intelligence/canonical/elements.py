"""Canonical element types shared by all DocuSama document formats."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class ElementType(str, Enum):
    TEXT = "text"
    HEADING = "heading"
    LIST_ITEM = "list_item"
    TABLE = "table"
    PICTURE = "picture"
    KEY_VALUE = "key_value"
    FORM = "form"
    FIELD = "field"
    CODE = "code"
    FORMULA = "formula"
    CAPTION = "caption"
    HEADER = "header"
    FOOTER = "footer"
    OTHER = "other"


@dataclass(slots=True)
class BoundingBox:
    """Bounding box in the coordinate system supplied by the parser."""

    left: float | None = None
    top: float | None = None
    right: float | None = None
    bottom: float | None = None
    coordinate_origin: str | None = None

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> BoundingBox | None:
        if not value:
            return None
        return cls(
            left=value.get("l", value.get("left")),
            top=value.get("t", value.get("top")),
            right=value.get("r", value.get("right")),
            bottom=value.get("b", value.get("bottom")),
            coordinate_origin=value.get("coord_origin", value.get("coordinate_origin")),
        )


@dataclass(slots=True)
class CanonicalElement:
    """A normalized text, table, picture or structured element."""

    element_id: str
    element_type: ElementType
    text: str = ""
    order: int = 0
    page_numbers: list[int] = field(default_factory=list)
    label: str | None = None
    parent_ref: str | None = None
    bounding_boxes: list[BoundingBox] = field(default_factory=list)
    table_data: dict[str, Any] | None = None
    asset_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["element_type"] = self.element_type.value
        return result
