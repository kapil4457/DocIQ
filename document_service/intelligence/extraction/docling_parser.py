"""Primary Docling extraction engine for DocuSama."""

from __future__ import annotations

import logging
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from document_service.intelligence.extraction.base import (
    BaseDocumentParser,
    DocumentExtractionError,
    ExtractionResult,
)

logger = logging.getLogger(__name__)


class DoclingParser(BaseDocumentParser):
    """Convert a complete source file into one structured DoclingDocument."""

    def __init__(self, images_scale: float = 1.0, ocr_enabled: bool = True):
        if images_scale <= 0:
            raise ValueError("images_scale must be positive")

        pdf_options = PdfPipelineOptions(
            do_ocr=ocr_enabled,
            do_table_structure=True,
            generate_page_images=True,
            generate_picture_images=True,
            use_embedded_picture_images=True,
            images_scale=images_scale,
        )
        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options)
            }
        )
        logger.info("Docling parser initialized (OCR=%s)", ocr_enabled)

    def parse(self, source_path: Path) -> ExtractionResult:
        source_path = Path(source_path)
        if not source_path.exists() or not source_path.is_file():
            raise DocumentExtractionError(f"Input file not found: {source_path}")
        if source_path.stat().st_size == 0:
            raise DocumentExtractionError(f"Input file is empty: {source_path}")

        logger.info("Starting Docling conversion: %s", source_path.name)
        try:
            conversion_result = self.converter.convert(str(source_path))
            document = conversion_result.document
            if document is None:
                raise DocumentExtractionError(
                    f"Docling returned no document for {source_path.name}"
                )

            raw_errors = getattr(conversion_result, "errors", None) or []
            warnings = [str(error) for error in raw_errors]
            if warnings:
                logger.warning(
                    "Docling returned %d issue(s) for %s",
                    len(warnings), source_path.name,
                )
            return ExtractionResult(
                source_path=source_path,
                document=document,
                parser_name="docling",
                warnings=warnings,
            )
        except DocumentExtractionError:
            raise
        except Exception as exc:
            logger.exception("Docling conversion failed for %s", source_path.name)
            raise DocumentExtractionError(
                f"Failed to extract {source_path.name}: {exc}"
            ) from exc
