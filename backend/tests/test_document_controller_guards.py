from __future__ import annotations

import sys
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api import document_controller
from core.exception_handler import BadRequestError
from database.models.document import Document
from database.models.document_version import DocumentVersion
from database.models.user import UserRole


class FakeSession:
    def __init__(self, document=None, version=None):
        self.document = document
        self.version = version

    def get(self, model, _identifier):
        if model is Document:
            return self.document
        if model is DocumentVersion:
            return self.version
        raise AssertionError(f"Unexpected model: {model}")


class TestDocumentControllerGuards(unittest.TestCase):
    def setUp(self):
        self.organization_id = uuid.uuid4()
        self.document_id = uuid.uuid4()
        self.version_id = uuid.uuid4()
        self.document = SimpleNamespace(
            id=self.document_id,
            organizationId=self.organization_id,
        )
        self.version = SimpleNamespace(documentId=self.document_id)
        self.admin = SimpleNamespace(
            role=UserRole.ORG_ADMIN,
            organizationId=self.organization_id,
        )
        self.db = FakeSession(self.document, self.version)

    def test_mark_safe_rejects_non_admin(self):
        user = SimpleNamespace(
            role=UserRole.PARTICIPANT,
            organizationId=self.organization_id,
        )

        with self.assertRaises(HTTPException) as raised:
            document_controller.mark_document_version_safe(
                self.document_id, self.version_id, self.db, user
            )

        self.assertEqual(raised.exception.status_code, 403)

    def test_quarantine_rejects_version_from_another_document(self):
        self.version.documentId = uuid.uuid4()

        with self.assertRaises(HTTPException) as raised:
            document_controller.quarantine_document_version(
                self.document_id, self.version_id, self.db, self.admin, "review"
            )

        self.assertEqual(raised.exception.status_code, 404)

    def test_mark_safe_success(self):
        with patch.object(
            document_controller, "transition_to_available"
        ) as transition:
            result = document_controller.mark_document_version_safe(
                self.document_id, self.version_id, self.db, self.admin
            )

        transition.assert_called_once_with(self.db, self.version)
        self.assertEqual(result, {"message": "Document version marked as safe"})

    def test_quarantine_success_returns_reason(self):
        with patch.object(
            document_controller, "transition_to_quarantined"
        ) as transition:
            result = document_controller.quarantine_document_version(
                self.document_id, self.version_id, self.db, self.admin, "suspicious"
            )

        transition.assert_called_once_with(self.db, self.version, "suspicious")
        self.assertEqual(result, {
            "message": "Document version quarantined",
            "reason": "suspicious",
        })

    def test_mark_safe_rejects_admin_from_another_org(self):
        outsider = SimpleNamespace(
            role=UserRole.ORG_ADMIN,
            organizationId=uuid.uuid4(),
        )

        with self.assertRaises(HTTPException) as raised:
            document_controller.mark_document_version_safe(
                self.document_id, self.version_id, self.db, outsider
            )

        self.assertEqual(raised.exception.status_code, 403)

    def test_review_action_bad_request_is_mapped(self):
        with patch.object(
            document_controller,
            "update_review_action_handler",
            side_effect=BadRequestError("invalid status"),
        ):
            with self.assertRaises(HTTPException) as raised:
                document_controller.update_review_action(
                    self.document_id,
                    uuid.uuid4(),
                    SimpleNamespace(status="invalid"),
                    self.admin,
                    self.db,
                )

        self.assertEqual(raised.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
