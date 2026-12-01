"""Conservative regex-based PII detection and optional redaction."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from document_service.intelligence.canonical.document import CanonicalDocument


@dataclass(slots=True)
class PIIFinding:
    category: str
    element_id: str
    start: int
    end: int
    replacement: str


@dataclass(slots=True)
class PIIDetectionReport:
    finding_count: int
    counts_by_category: dict[str, int]
    findings: list[PIIFinding] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "finding_count": self.finding_count,
            "counts_by_category": self.counts_by_category,
            "findings": [asdict(f) for f in self.findings],
        }


class PIIDetector:
    """Detect common identifiers; detection is heuristic, not exhaustive."""

    PATTERNS = {
        "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
        "phone": re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(?\d{2,4}\)?[ .-]?)\d{3,4}[ .-]?\d{3,4}(?!\w)"),
        "pan_india": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I),
        "aadhaar_india": re.compile(r"(?<!\d)(?:\d{4}[ -]?){2}\d{4}(?!\d)"),
        "iban": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b", re.I),
    }

    def scan_document(self, document: CanonicalDocument, redact: bool = True) -> PIIDetectionReport:
        findings: list[PIIFinding] = []
        counts: dict[str, int] = {}

        def scan_value(value: str, element_id: str) -> str:
            nonlocal findings, counts
            local: list[PIIFinding] = []
            for category, pattern in self.PATTERNS.items():
                for match in pattern.finditer(value):
                    local.append(PIIFinding(
                        category, element_id, match.start(), match.end(),
                        f"[REDACTED_{category.upper()}]",
                    ))
                    counts[category] = counts.get(category, 0) + 1
            findings.extend(local)
            if redact and local:
                for finding in sorted(local, key=lambda f: f.start, reverse=True):
                    value = value[:finding.start] + finding.replacement + value[finding.end:]
            return value

        for element in document.elements:
            if element.text:
                element.text = scan_value(element.text, element.element_id)
            if element.table_data:
                for cell_index, cell in enumerate(element.table_data.get("cells", [])):
                    cell_text = str(cell.get("text", ""))
                    cell["text"] = scan_value(cell_text, f"{element.element_id}:cell:{cell_index}")
            # original_text (raw docling item.orig copied by from_docling) can
            # contain PII that element.text redacted — scan and redact it too,
            # otherwise redacted content leaks back via canonical JSON.
            original = element.metadata.get("original_text")
            if isinstance(original, str) and original:
                element.metadata["original_text"] = scan_value(
                    original, f"{element.element_id}:original_text"
                )

        document.metadata["pii_detection"] = {
            "finding_count": len(findings),
            "counts_by_category": counts,
            "redacted": redact,
        }
        return PIIDetectionReport(len(findings), counts, findings)
