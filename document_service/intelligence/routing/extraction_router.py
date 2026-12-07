"""Choose selective fallbacks after the first Docling conversion."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from document_service.intelligence.classification.page_classifier import (
    DocumentClassification,
    PageProcessingDecision,
)
from document_service.intelligence.extraction.csv_parser import CSVParser, CSVParseResult
from document_service.intelligence.extraction.text_parser import TextParser, TextParseResult

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class FallbackOutput:
    page_no: int | None
    kind: str
    text: str
    source_asset: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExtractionRoutingResult:
    """Routing plan and any content supplied by configured fallbacks."""

    file_extension: str
    fallback_outputs: list[FallbackOutput] = field(default_factory=list)
    pending_actions: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    csv_data: CSVParseResult | None = None
    text_data: TextParseResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_extension": self.file_extension,
            "fallback_outputs": [asdict(v) for v in self.fallback_outputs],
            "pending_actions": self.pending_actions,
            "warnings": self.warnings,
            "csv_data": ({
                "source_file": self.csv_data.source_file,
                "row_count": self.csv_data.row_count,
                "column_count": self.csv_data.column_count,
                "delimiter": self.csv_data.delimiter,
                "encoding": self.csv_data.encoding,
                "warnings": self.csv_data.warnings,
            } if self.csv_data else None),
            "text_data": ({
                "encoding": self.text_data.encoding,
                "block_count": len(self.text_data.blocks),
                "character_count": len(self.text_data.full_text),
            } if self.text_data else None),
        }


class ExtractionRouter:
    """Coordinate optional OCR/VLM fallback processors without owning them.

    Docling remains the primary parser. Optional processors are injected as
    callables so DocuSama is not tied to one OCR or VLM vendor.

    OCR callable signature: ``ocr_processor(image_path: Path) -> str``
    Vision callable signature: ``vision_processor(image_path: Path) -> str``
    """

    def __init__(
        self,
        text_parser: TextParser | None = None,
        csv_parser: CSVParser | None = None,
        ocr_processor: Callable[[Path], str] | None = None,
        vision_processor: Callable[[Path], str] | None = None,
    ) -> None:
        self.text_parser = text_parser or TextParser()
        self.csv_parser = csv_parser or CSVParser()
        self.ocr_processor = ocr_processor
        self.vision_processor = vision_processor

    def route(
        self,
        source_path: Path | str,
        classification: DocumentClassification,
        image_result: Any | None = None,
        docling_document: Any | None = None,
    ) -> ExtractionRoutingResult:
        path = Path(source_path)
        extension = path.suffix.lower()
        result = ExtractionRoutingResult(file_extension=extension)

        # Text/Markdown source parsing is used as an exact-content fallback
        # and for auditing Docling's output. Docling remains the main parse.
        if extension in {".txt", ".md", ".markdown"}:
            result.text_data = self.text_parser.parse(path)
            has_docling_text = bool(getattr(docling_document, "texts", None))
            if not has_docling_text and result.text_data.full_text.strip():
                for block in result.text_data.blocks:
                    result.fallback_outputs.append(FallbackOutput(
                        page_no=None,
                        kind=block.block_type,
                        text=block.text,
                        metadata={
                            "line_start": block.line_start,
                            "line_end": block.line_end,
                            "heading_level": block.heading_level,
                            "source": "text_parser_fallback",
                        },
                    ))

        elif extension == ".csv":
            result.csv_data = self.csv_parser.parse(path)
            has_docling_table = bool(getattr(docling_document, "tables", None))
            if not has_docling_table and result.csv_data.headers:
                result.warnings.append(
                    "Docling produced no table; exact CSV rows are available from CSVParser fallback."
                )

        # Execute only requested page-level fallbacks.
        asset_by_page: dict[int, Path] = {}
        if image_result is not None:
            root = Path(image_result.output_directory)
            for asset in image_result.assets:
                if asset.asset_type == "page":
                    for page_no in asset.page_numbers:
                        asset_by_page[page_no] = root / asset.relative_path

        # Office/HTML documents may contain standalone figures without a
        # stable PDF-style page image. Route their picture assets individually,
        # capped: a DOCX with dozens of decorative images must not trigger
        # dozens of external VLM calls (cost + sending business imagery to a
        # third-party API). Overflow becomes manual-review pending actions.
        MAX_PICTURE_VISION_CALLS = 10
        page_based = path.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
        if not page_based and image_result is not None:
            vision_calls_made = 0
            for asset in image_result.assets:
                if asset.asset_type != "picture":
                    continue
                image_path = Path(image_result.output_directory) / asset.relative_path
                page_no = asset.page_numbers[0] if asset.page_numbers else None
                if self.vision_processor is None:
                    result.pending_actions.append({
                        "page_no": page_no,
                        "asset_id": asset.asset_id,
                        "action": "vision_review",
                        "status": "processor_not_configured",
                        "image_path": str(image_path),
                    })
                    continue
                if vision_calls_made >= MAX_PICTURE_VISION_CALLS:
                    result.pending_actions.append({
                        "page_no": page_no,
                        "asset_id": asset.asset_id,
                        "action": "vision_review",
                        "status": "call_budget_exhausted",
                        "image_path": str(image_path),
                        "reasons": [f"Picture vision-call budget ({MAX_PICTURE_VISION_CALLS}) exhausted; queued for manual review."],
                    })
                    continue
                try:
                    description = self.vision_processor(image_path)
                    vision_calls_made += 1
                    if description and description.strip():
                        result.fallback_outputs.append(FallbackOutput(
                            page_no=page_no,
                            kind="vision_description",
                            text=description.strip(),
                            source_asset=str(image_path),
                            metadata={"fallback_processor": "vision_review", "asset_id": asset.asset_id},
                        ))
                except Exception as exc:
                    vision_calls_made += 1
                    logger.exception("Picture visual processing failed for %s", asset.asset_id)
                    result.warnings.append(f"Picture {asset.asset_id}: vision processing failed: {exc}")

        for page in classification.classifications:
            if page.decision == PageProcessingDecision.NORMAL:
                continue

            if page.decision == PageProcessingDecision.MANUAL_REVIEW:
                result.pending_actions.append({
                    "page_no": page.page_no,
                    "action": "manual_review",
                    "reasons": page.reasons,
                })
                continue

            image_path = asset_by_page.get(page.page_no)
            processor = (
                self.ocr_processor
                if page.decision == PageProcessingDecision.OCR_RETRY
                else self.vision_processor
            )
            action = page.decision.value

            if image_path is None or not image_path.is_file():
                result.pending_actions.append({
                    "page_no": page.page_no,
                    "action": action,
                    "status": "missing_page_image",
                    "reasons": page.reasons,
                })
                result.warnings.append(
                    f"Page {page.page_no}: {action} requested but page image is unavailable."
                )
                continue

            if processor is None:
                result.pending_actions.append({
                    "page_no": page.page_no,
                    "action": action,
                    "status": "processor_not_configured",
                    "image_path": str(image_path),
                    "reasons": page.reasons,
                })
                continue

            try:
                output_text = processor(image_path)
                if output_text and output_text.strip():
                    result.fallback_outputs.append(FallbackOutput(
                        page_no=page.page_no,
                        kind="ocr_text" if action == "ocr_retry" else "vision_description",
                        text=output_text.strip(),
                        source_asset=str(image_path),
                        metadata={"fallback_processor": action},
                    ))
                else:
                    result.warnings.append(
                        f"Page {page.page_no}: {action} processor returned empty output."
                    )
            except Exception as exc:
                logger.exception("Fallback processing failed on page %s", page.page_no)
                result.warnings.append(
                    f"Page {page.page_no}: {action} processor failed: {exc}"
                )

        return result
