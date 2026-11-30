"""Persist page and picture assets referenced by a DoclingDocument."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image
from docling_core.types.doc import PictureItem, TableItem

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ImageAsset:
    asset_id: str
    asset_type: str
    relative_path: str
    mime_type: str
    page_numbers: list[int]
    width: int
    height: int
    file_size_bytes: int
    sha256: str
    bounding_box: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ImageProcessingResult:
    output_directory: str
    assets: list[ImageAsset] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def page_image_count(self) -> int:
        return sum(a.asset_type == "page" for a in self.assets)

    @property
    def picture_image_count(self) -> int:
        return sum(a.asset_type == "picture" for a in self.assets)

    @property
    def table_image_count(self) -> int:
        return sum(a.asset_type == "table" for a in self.assets)

    @property
    def total_assets(self) -> int:
        return len(self.assets)

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_directory": self.output_directory,
            "page_image_count": self.page_image_count,
            "picture_image_count": self.picture_image_count,
            "table_image_count": self.table_image_count,
            "total_assets": self.total_assets,
            "warnings": self.warnings,
            "assets": [a.to_dict() for a in self.assets],
        }


class ImageProcessor:
    """Export full-page renders and individual Docling picture assets."""

    def __init__(
        self,
        include_page_images: bool = True,
        include_picture_images: bool = True,
        include_table_images: bool = False,
    ) -> None:
        self.include_page_images = include_page_images
        self.include_picture_images = include_picture_images
        self.include_table_images = include_table_images

    def process(
        self,
        document: Any,
        output_directory: Path | str,
        source_path: Path | str | None = None,
    ) -> ImageProcessingResult:
        if document is None:
            raise ValueError("DoclingDocument cannot be None")
        root = Path(output_directory)
        root.mkdir(parents=True, exist_ok=True)
        result = ImageProcessingResult(output_directory=str(root.resolve()))

        if self.include_page_images:
            self._export_page_images(document, root, result)
        if self.include_picture_images:
            self._export_item_images(document, root, result, PictureItem, "picture", "pictures")
        if self.include_table_images:
            self._export_item_images(document, root, result, TableItem, "table", "tables")

        # Standalone image inputs are themselves the page visual. Some image
        # backends do not attach a separate rendered page image to Docling.
        if source_path is not None:
            path = Path(source_path)
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"} and result.page_image_count == 0:
                try:
                    with Image.open(path) as source_image:
                        self._save(
                            source_image.convert("RGB"), root, "pages",
                            "page_000001", "page", [1], None, result,
                        )
                except Exception as exc:
                    result.warnings.append(f"Could not preserve source image as page asset: {exc}")
        return result

    def _export_page_images(self, document: Any, root: Path, result: ImageProcessingResult) -> None:
        for key, page in (getattr(document, "pages", {}) or {}).items():
            page_no = int(getattr(page, "page_no", key))
            image_ref = getattr(page, "image", None)
            image = getattr(image_ref, "pil_image", None) if image_ref else None
            if image is None:
                result.warnings.append(f"Page {page_no}: rendered image unavailable")
                continue
            self._save(image, root, "pages", f"page_{page_no:06d}", "page", [page_no], None, result)

    def _export_item_images(
        self,
        document: Any,
        root: Path,
        result: ImageProcessingResult,
        item_type: type,
        asset_type: str,
        subdirectory: str,
    ) -> None:
        index = 0
        for item, _level in document.iterate_items():
            if not isinstance(item, item_type):
                continue
            index += 1
            provenance = list(getattr(item, "prov", None) or [])
            page_numbers = sorted({int(p.page_no) for p in provenance if getattr(p, "page_no", None) is not None})
            bbox = self._bbox(provenance[0]) if provenance else None
            try:
                image = item.get_image(document)
                if image is None:
                    result.warnings.append(f"{asset_type} {index}: image unavailable")
                    continue
                self._save(
                    image, root, subdirectory,
                    f"{asset_type}_{index:06d}", asset_type,
                    page_numbers, bbox, result,
                )
            except Exception as exc:
                logger.exception("Failed to export %s %s", asset_type, index)
                result.warnings.append(f"{asset_type} {index}: {exc}")

    def _save(
        self,
        image: Image.Image,
        root: Path,
        subdirectory: str,
        stem: str,
        asset_type: str,
        page_numbers: list[int],
        bbox: dict[str, Any] | None,
        result: ImageProcessingResult,
    ) -> None:
        if not isinstance(image, Image.Image):
            raise TypeError(f"Expected PIL Image, got {type(image).__name__}")
        if image.width <= 0 or image.height <= 0:
            raise ValueError("Image has invalid dimensions")

        directory = root / subdirectory
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{stem}.png"
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", suffix=".tmp", prefix=".asset-", dir=directory, delete=False
            ) as handle:
                temp_path = Path(handle.name)
            image.save(temp_path, format="PNG")
            os.replace(temp_path, target)
            digest = hashlib.sha256()
            with target.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            result.assets.append(ImageAsset(
                asset_id=stem,
                asset_type=asset_type,
                relative_path=str(target.relative_to(root)).replace("\\", "/"),
                mime_type="image/png",
                page_numbers=page_numbers,
                width=image.width,
                height=image.height,
                file_size_bytes=target.stat().st_size,
                sha256=digest.hexdigest(),
                bounding_box=bbox,
            ))
        except Exception:
            if temp_path:
                temp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _bbox(provenance: Any) -> dict[str, Any] | None:
        bbox = getattr(provenance, "bbox", None)
        if bbox is None:
            return None
        result = {}
        for key in ("l", "t", "r", "b"):
            value = getattr(bbox, key, None)
            if value is not None:
                result[key] = float(value)
        origin = getattr(bbox, "coord_origin", None)
        if origin is not None:
            result["coord_origin"] = str(getattr(origin, "value", origin))
        return result or None
