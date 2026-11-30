"""Canonical page/location representation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class CanonicalPage:
    """A page-like location in a source document (PDF page, slide, etc.)."""

    page_no: int
    width: float | None = None
    height: float | None = None
    element_ids: list[str] = field(default_factory=list)
    page_image_asset_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
