"""Regression tests: PII/secret scanners must cover every raw-text surface.

CanonicalDocument.from_docling() copies docling's raw item.orig into
metadata["original_text"]; the redaction pipeline must never let the raw
text leak into the canonical JSON through that channel (review finding #6a).
"""

import unittest

from document_service.intelligence.canonical.document import CanonicalDocument
from document_service.intelligence.canonical.elements import CanonicalElement, ElementType
from document_service.preprocessing.pii_detector import PIIDetector
from document_service.preprocessing.secrets_scanner import SecretsScanner


def _document_with_orig(orig: str) -> CanonicalDocument:
    doc = CanonicalDocument(
        document_id="d-1", version_id="v-1", file_name="test.txt",
        media_type="text/plain", parser_name="docling",
    )
    doc.elements.append(CanonicalElement(
        element_id="e-1",
        element_type=ElementType.TEXT,
        text="Contact our office for details.",
        order=0,
        metadata={"original_text": orig},
    ))
    return doc


class TestOriginalTextScanning(unittest.TestCase):
    def test_pii_in_original_text_is_redacted(self):
        doc = _document_with_orig("Call me at +1 555-123-4567 or jane@example.com")
        report = PIIDetector().scan_document(doc, redact=True)
        metadata = doc.elements[0].metadata["original_text"]
        self.assertNotIn("555-123-4567", metadata)
        self.assertNotIn("jane@example.com", metadata)
        self.assertGreater(report.finding_count, 0)

    def test_secrets_in_original_text_are_redacted(self):
        doc = _document_with_orig("api_key: supersecretvalue12345")
        SecretsScanner().scan_document(doc, redact=True)
        metadata = doc.elements[0].metadata["original_text"]
        self.assertNotIn("supersecretvalue12345", metadata)

    def test_plain_text_scan_still_works(self):
        doc = _document_with_orig("no sensitive data here")
        PIIDetector().scan_document(doc, redact=True)
        # untouched when clean
        self.assertEqual(doc.elements[0].metadata["original_text"], "no sensitive data here")


if __name__ == "__main__":
    unittest.main()
