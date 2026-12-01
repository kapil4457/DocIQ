"""Detect common credential/secret patterns and optionally redact them."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from document_service.intelligence.canonical.document import CanonicalDocument


@dataclass(slots=True)
class SecretFinding:
    category: str
    element_id: str
    start: int
    end: int
    replacement: str = "[REDACTED_SECRET]"


@dataclass(slots=True)
class SecretScanReport:
    finding_count: int
    counts_by_category: dict[str, int]
    findings: list[SecretFinding] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "finding_count": self.finding_count,
            "counts_by_category": self.counts_by_category,
            "findings": [asdict(f) for f in self.findings],
        }


class SecretsScanner:
    """Detect common API keys and private-key material using patterns."""

    PATTERNS = {
        "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
        "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
        "bearer_token": re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}", re.I),
        "credential_assignment": re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|client[_-]?secret|password)\s*[:=]\s*['\"]?[^\s'\"]{8,}"),
    }

    def scan_document(self, document: CanonicalDocument, redact: bool = True) -> SecretScanReport:
        findings: list[SecretFinding] = []
        counts: dict[str, int] = {}

        def scan_value(value: str, element_id: str) -> str:
            nonlocal findings, counts
            local: list[SecretFinding] = []
            for category, pattern in self.PATTERNS.items():
                for match in pattern.finditer(value):
                    local.append(SecretFinding(category, element_id, match.start(), match.end()))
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
            # contain secrets that element.text redacted — scan it too.
            original = element.metadata.get("original_text")
            if isinstance(original, str) and original:
                element.metadata["original_text"] = scan_value(
                    original, f"{element.element_id}:original_text"
                )

        document.metadata["secret_scan"] = {
            "finding_count": len(findings),
            "counts_by_category": counts,
            "redacted": redact,
        }
        return SecretScanReport(len(findings), counts, findings)
