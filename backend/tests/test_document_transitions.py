"""Document transition integrity tests.

DB-free: mark-safe/quarantine transitions load the parent Document
EXPLICITLY (the models are relationship-free — the old
`document_version.document` attribute access 500'd every transition),
storage moves are compensated on commit failure, and the upload completion
stores the POST-MOVE source URL.
"""

from __future__ import annotations

import sys
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.exception_handler import NotFoundError  # noqa: E402
from database.models.document import Document, Scope as DocumentScope  # noqa: E402
from database.models.document_version import (  # noqa: E402
    DocumentVersion, DocumentVersionStatus, MediaType,
)
import services.document_service as document_service  # noqa: E402
from services.document_service import (  # noqa: E402
    transition_to_available,
    transition_to_quarantined,
)


class _StubDb:
    def __init__(self, document=None):
        self.document = document
        self.commits = 0
        self.rollbacks = 0
        self.fail_commit = False

    def get(self, model, _identifier):
        if model is Document:
            return self.document
        raise AssertionError(f"unexpected model {model}")

    def commit(self):
        if self.fail_commit:
            raise RuntimeError("commit failed")
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _version(doc_id, status=DocumentVersionStatus.INGESTING):
    return SimpleNamespace(
        versionId=uuid.uuid4(),
        documentId=doc_id,
        status=status,
        objectKey=f"unprocessed/org/{doc_id}/v1",
        storage_path=None,
        quarantine_reason=None,
    )


class TestTransitionToAvailable(unittest.TestCase):
    def setUp(self):
        self.org = uuid.uuid4()
        self.doc = SimpleNamespace(id=uuid.uuid4(), organizationId=self.org)
        self.db = _StubDb(document=self.doc)

    def test_parent_document_is_loaded_explicitly(self):
        version = _version(self.doc.id)
        with patch.object(document_service, "move_object") as move:
            transition_to_available(self.db, version)
        self.assertEqual(self.db.commits, 1)
        self.assertEqual(version.status, DocumentVersionStatus.AVAILABLE)
        expected_key = f"safe/{self.org}/{self.doc.id}/{version.versionId}"
        self.assertEqual(version.objectKey, expected_key)
        self.assertEqual(version.storage_path, expected_key)
        move.assert_called_once_with(
            f"unprocessed/org/{self.doc.id}/v1", expected_key)

    def test_missing_parent_document_fails_honestly(self):
        db = _StubDb(document=None)
        version = _version(uuid.uuid4())
        with patch.object(document_service, "move_object") as move:
            with self.assertRaises(NotFoundError):
                transition_to_available(db, version)
        move.assert_not_called()

    def test_commit_failure_is_compensated_by_move_back(self):
        """Storage commit-failure compensation: the object moves first; if
        the row commit fails the move is REVERSED so database and storage
        agree, and the failure surfaces."""
        version = _version(self.doc.id)
        self.db.fail_commit = True
        with patch.object(document_service, "move_object") as move:
            with self.assertRaises(RuntimeError):
                transition_to_available(self.db, version)
        # forward move, then compensating move back
        self.assertEqual(move.call_count, 2)
        forward, back = move.call_args_list
        self.assertEqual(
            forward.args[0], f"unprocessed/org/{self.doc.id}/v1")
        self.assertEqual(back.args[0], forward.args[1], "compensation reverses the move")
        self.assertEqual(back.args[1], forward.args[0])
        self.assertEqual(self.db.rollbacks, 1)

    def test_compensation_failure_does_not_mask_the_original_error(self):
        """Forward move succeeds, commit fails, AND the compensating move
        also fails: the original commit error still surfaces (logged
        critical, row unchanged, retry-safe) — never a silent split state."""
        version = _version(self.doc.id)
        self.db.fail_commit = True
        calls = {"n": 0}

        def _flaky_move(src, dst):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("compensation storage down")

        with patch.object(document_service, "move_object", side_effect=_flaky_move):
            with self.assertRaises(RuntimeError) as raised:
                transition_to_available(self.db, version)
        self.assertIn("commit failed", str(raised.exception))
        self.assertEqual(calls["n"], 2, "compensation was attempted")
        self.assertEqual(self.db.rollbacks, 1)

    def test_already_available_is_idempotent(self):
        version = _version(self.doc.id, status=DocumentVersionStatus.AVAILABLE)
        with patch.object(document_service, "move_object") as move:
            transition_to_available(self.db, version)
        move.assert_not_called()


class TestTransitionToQuarantined(unittest.TestCase):
    def setUp(self):
        self.org = uuid.uuid4()
        self.doc = SimpleNamespace(id=uuid.uuid4(), organizationId=self.org)
        self.db = _StubDb(document=self.doc)

    def test_quarantine_moves_and_records_reason(self):
        version = _version(self.doc.id, status=DocumentVersionStatus.SECURITY_FAILED)
        with patch.object(document_service, "move_object") as move:
            transition_to_quarantined(self.db, version, "malware detected")
        self.assertEqual(version.status, DocumentVersionStatus.QUARANTINED)
        self.assertEqual(version.quarantine_reason, "malware detected")
        expected_key = f"quarantined/{self.org}/{self.doc.id}/{version.versionId}"
        self.assertEqual(version.objectKey, expected_key)
        self.assertEqual(move.call_count, 1)

    def test_commit_failure_is_compensated(self):
        version = _version(self.doc.id, status=DocumentVersionStatus.SECURITY_FAILED)
        self.db.fail_commit = True
        with patch.object(document_service, "move_object") as move:
            with self.assertRaises(RuntimeError):
                transition_to_quarantined(self.db, version, "review")
        self.assertEqual(move.call_count, 2)

    def test_missing_parent_document_fails_honestly(self):
        db = _StubDb(document=None)
        version = _version(uuid.uuid4(), status=DocumentVersionStatus.SECURITY_FAILED)
        with patch.object(document_service, "move_object") as move:
            with self.assertRaises(NotFoundError):
                transition_to_quarantined(db, version, "review")
        move.assert_not_called()


class TestCompleteUploadFinalUrl(unittest.TestCase):
    """source_url must name the POST-MOVE key (the multipart result's
    finalUrl points at the pre-move pending key — dead after the move)."""

    def _run(self, scope=DocumentScope.GLOBAL):
        org = uuid.uuid4()
        doc = SimpleNamespace(
            id=uuid.uuid4(), organizationId=org, workspaceId=None, scope=scope,
            document_name="report.pdf",
        )
        version = SimpleNamespace(
            versionId=uuid.uuid4(), documentId=doc.id,
            status=DocumentVersionStatus.PENDING,
            objectKey=f"pending/{org}/{doc.id}/{uuid.uuid4()}",
            uploadId="upload-1", fileSize=10, mediaType=MediaType.PDF,
            hash=None, source_url=None, storage_path=None,
            createdAt=datetime.now(timezone.utc),
        )

        class _Db:
            def get(self, model, _id):
                if model is DocumentVersion:
                    return version
                if model is Document:
                    return doc
                raise AssertionError(f"unexpected model {model}")

            def commit(self):
                pass

            def refresh(self, _obj):
                pass

        from dto.request.complete_upload import CompleteUploadRequest

        request = CompleteUploadRequest(
            uploadId="upload-1",
            parts=[{"partNumber": 1, "etag": "e1", "partSize": 10}],
            hash=None,
        )
        user = SimpleNamespace(
            id=uuid.uuid4(), role="org_admin", organizationId=org,
        )

        finish_result = {
            "finalUrl": "https://r2.example.invalid/pending/OLD-KEY",
            "fileSize": 10,
            "etag": "e1",
        }
        publisher = SimpleNamespace(
            publish_document_ready=lambda event: None,
        )
        with (
            patch.object(document_service, "finish_upload",
                         return_value=finish_result),
            patch.object(document_service, "move_object") as move,
            patch.object(document_service, "_authorize_upload"),
            patch.object(document_service, "create_event_publisher",
                         return_value=publisher),
        ):
            response = document_service.complete_upload_handler(
                _Db(), version.versionId, request, user,
            )
        return version, move, response

    def test_source_url_names_the_post_move_key(self):
        version, move, response = self._run()
        self.assertEqual(version.status, DocumentVersionStatus.UPLOADED)
        org = version.objectKey.split("/")[1]
        expected_key = f"unprocessed/{org}/{version.documentId}/{version.versionId}"
        self.assertEqual(version.objectKey, expected_key)
        self.assertEqual(version.storage_path, expected_key)
        move.assert_called_once()
        # The final URL names where the object NOW lives — not the pending
        # pre-move key the multipart result reported.
        from utils.object_storage import build_object_url
        self.assertEqual(version.source_url, build_object_url(expected_key))
        self.assertNotIn("OLD-KEY", version.source_url)
        self.assertEqual(response.sourceUrl, version.source_url)


if __name__ == "__main__":
    unittest.main()
