"""Extraction quality signals for canonical documents."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field

from document_service.intelligence.canonical.document import CanonicalDocument
from document_service.intelligence.canonical.elements import ElementType


@dataclass(slots=True)
class QualityIssue:
    code: str
    severity: str
    message: str
    element_id: str | None = None
    page_numbers: list[int] = field(default_factory=list)


@dataclass(slots=True)
class QualityReport:
    total_elements: int
    non_empty_text_elements: int
    empty_text_elements: int
    total_text_chars: int
    total_tables: int
    total_pictures: int
    duplicate_text_groups: int
    issues: list[QualityIssue] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    def to_dict(self) -> dict:
        return {
            "total_elements": self.total_elements,
            "non_empty_text_elements": self.non_empty_text_elements,
            "empty_text_elements": self.empty_text_elements,
            "total_text_chars": self.total_text_chars,
            "total_tables": self.total_tables,
            "total_pictures": self.total_pictures,
            "duplicate_text_groups": self.duplicate_text_groups,
            "passed": self.passed,
            "issues": [asdict(issue) for issue in self.issues],
        }


class ExtractionQualityChecker:
    """Detect likely extraction problems; does not silently reject documents."""

    def __init__(self, min_document_text_chars: int = 20) -> None:
        self.min_document_text_chars = min_document_text_chars

    def check(self, document: CanonicalDocument) -> QualityReport:
        issues: list[QualityIssue] = []
        nonempty = empty = total_chars = 0
        tables = pictures = 0
        occurrences: Counter[str] = Counter()

        for element in document.elements:
            if element.element_type == ElementType.TABLE:
                tables += 1
            elif element.element_type == ElementType.PICTURE:
                pictures += 1

            if element.text.strip():
                nonempty += 1
                total_chars += len(element.text)
                fingerprint = " ".join(element.text.casefold().split())
                if len(fingerprint) >= 80:
                    occurrences[fingerprint] += 1
            elif element.element_type not in {ElementType.PICTURE, ElementType.TABLE}:
                empty += 1

            if element.element_type == ElementType.PICTURE and not element.asset_id:
                issues.append(QualityIssue(
                    "picture_asset_missing", "warning",
                    "Picture element has no persisted image asset reference.",
                    element.element_id, element.page_numbers,
                ))

        duplicate_groups = sum(count > 1 for count in occurrences.values())
        if total_chars < self.min_document_text_chars and tables == 0 and pictures == 0:
            issues.append(QualityIssue(
                "document_content_nearly_empty", "error",
                "No meaningful text, table or picture content was extracted.",
            ))
        if duplicate_groups:
            issues.append(QualityIssue(
                "repeated_text", "warning",
                f"Detected {duplicate_groups} repeated long text block(s); inspect headers/footers or duplicate extraction.",
            ))
        if not document.elements:
            issues.append(QualityIssue(
                "no_elements", "error", "Canonical document contains no extracted elements."
            ))

        return QualityReport(
            total_elements=len(document.elements),
            non_empty_text_elements=nonempty,
            empty_text_elements=empty,
            total_text_chars=total_chars,
            total_tables=tables,
            total_pictures=pictures,
            duplicate_text_groups=duplicate_groups,
            issues=issues,
        )
