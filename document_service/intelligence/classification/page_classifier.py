"""Rule-based page classification; execution is delegated to ExtractionRouter."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum

from document_service.intelligence.profiling.document_profiler import DocumentProfile
from document_service.intelligence.profiling.pdf_profiler import PDFDocumentProfile


class PageProcessingDecision(str, Enum):
    NORMAL = "normal"
    OCR_RETRY = "ocr_retry"
    VISION_REVIEW = "vision_review"
    MANUAL_REVIEW = "manual_review"


@dataclass(slots=True)
class PageClassification:
    page_no: int
    decision: PageProcessingDecision
    reasons: list[str] = field(default_factory=list)
    text_char_count: int = 0
    word_count: int = 0
    table_count: int = 0
    picture_count: int = 0
    has_page_image: bool = False
    has_picture_image: bool = False

    def to_dict(self) -> dict:
        value = asdict(self)
        value["decision"] = self.decision.value
        return value


@dataclass(slots=True)
class DocumentClassification:
    file_name: str | None
    media_type: str | None
    total_pages: int
    classifications: list[PageClassification]
    requires_fallback: bool
    page_level_classification_available: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "file_name": self.file_name,
            "media_type": self.media_type,
            "total_pages": self.total_pages,
            "requires_fallback": self.requires_fallback,
            "page_level_classification_available": self.page_level_classification_available,
            "notes": self.notes,
            "summary": {
                decision.value: sum(p.decision == decision for p in self.classifications)
                for decision in PageProcessingDecision
            },
            "pages": [p.to_dict() for p in self.classifications],
        }


class PageClassifier:
    """Classify PDF/image pages using extraction metrics and available assets."""

    PAGE_BASED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

    def __init__(
        self,
        min_text_chars: int = 40,
        visual_text_threshold: int = 150,
        picture_threshold: int = 2,
    ) -> None:
        self.min_text_chars = min_text_chars
        self.visual_text_threshold = visual_text_threshold
        self.picture_threshold = picture_threshold

    def classify(
        self,
        profile: DocumentProfile,
        pdf_profile: PDFDocumentProfile | None = None,
        image_result=None,
    ) -> DocumentClassification:
        if profile is None:
            raise ValueError("DocumentProfile cannot be None")
        extension = profile.file_extension or ""
        if extension not in self.PAGE_BASED_EXTENSIONS:
            return DocumentClassification(
                file_name=profile.file_name,
                media_type=profile.media_type,
                total_pages=0,
                classifications=[],
                requires_fallback=False,
                page_level_classification_available=False,
                notes=["Non-page-based or structurally parsed format; retain document hierarchy."],
            )

        pdf_pages = {p.page_no: p for p in pdf_profile.pages} if pdf_profile else {}
        locations = {p.page_no: p for p in profile.locations}
        page_image_numbers: set[int] = set()
        picture_image_numbers: set[int] = set()
        if image_result is not None:
            for asset in image_result.assets:
                target = page_image_numbers if asset.asset_type == "page" else picture_image_numbers if asset.asset_type == "picture" else None
                if target is not None:
                    target.update(int(page_no) for page_no in asset.page_numbers)
        # Image-only inputs can have a rendered page asset even when the
        # parser exposes no text provenance. Include asset page numbers so
        # those pages are still classified and can be routed to OCR/VLM.
        asset_page_numbers = page_image_numbers | picture_image_numbers
        page_numbers = sorted(set(locations) | set(pdf_pages) | asset_page_numbers)
        if not page_numbers:
            return DocumentClassification(
                profile.file_name, profile.media_type, 0, [], False, False,
                ["No page provenance was returned by the parser."],
            )

        results = []
        for page_no in page_numbers:
            generic = locations.get(page_no)
            pdf = pdf_pages.get(page_no)
            text_chars = pdf.text_char_count if pdf else (generic.text_char_count if generic else 0)
            words = pdf.word_count if pdf else (generic.word_count if generic else 0)
            tables = pdf.table_count if pdf else (generic.table_count if generic else 0)
            pictures = pdf.picture_count if pdf else (generic.picture_count if generic else 0)
            page_image = (
                (pdf.has_page_image if pdf else bool(generic.has_page_image if generic else False))
                or page_no in page_image_numbers
            )
            picture_image = (
                bool(pdf.picture_image_count if pdf else (generic.picture_image_ref_count if generic else 0))
                or page_no in picture_image_numbers
            )

            if text_chars < self.min_text_chars and tables == 0:
                if picture_image:
                    decision = PageProcessingDecision.VISION_REVIEW
                    reasons = ["Little extracted text and an extracted picture asset is available."]
                elif page_image:
                    decision = PageProcessingDecision.OCR_RETRY
                    reasons = ["Little extracted text despite a rendered page image."]
                else:
                    decision = PageProcessingDecision.MANUAL_REVIEW
                    reasons = ["Little extracted text and no usable page/picture image reference."]
            elif pictures >= self.picture_threshold and text_chars < self.visual_text_threshold and (page_image or picture_image):
                decision = PageProcessingDecision.VISION_REVIEW
                reasons = ["Multiple pictures with limited supporting text; visual review may add value."]
            else:
                decision = PageProcessingDecision.NORMAL
                reasons = ["Extracted text or structured table content is available."]

            results.append(PageClassification(
                page_no=page_no, decision=decision, reasons=reasons,
                text_char_count=text_chars, word_count=words,
                table_count=tables, picture_count=pictures,
                has_page_image=page_image, has_picture_image=picture_image,
            ))

        return DocumentClassification(
            file_name=profile.file_name,
            media_type=profile.media_type,
            total_pages=len(results),
            classifications=results,
            requires_fallback=any(p.decision != PageProcessingDecision.NORMAL for p in results),
            page_level_classification_available=True,
        )
