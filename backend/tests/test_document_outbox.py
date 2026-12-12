"""Transactional outbox delivery and upload-completion compensation.

Outbox relay runs against an in-memory SQLite session; upload completion
reuses the stub-session pattern of the transition suite and additionally
proves the outbox row is written before the status commit lands.
"""

from __future__ import annotations

import os
import sys
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("JWT_SECRET_KEY", "unit-test-secret")

from events.publisher import DocumentReadyEvent, EventPublishError  # noqa: E402


def _event(version_id: str | None = None) -> DocumentReadyEvent:
    return DocumentReadyEvent(
        document_version_id=version_id or str(uuid.uuid4()),
        user_id=str(uuid.uuid4()),
        document_id=str(uuid.uuid4()),
        organization_id=str(uuid.uuid4()),
        workspace_id=None,
        object_key="unprocessed/org/doc/ver",
        file_size=10,
        media_type="pdf",
        sha256_hash="abc",
        published_at=datetime.now(timezone.utc).isoformat(),
    )


class _OkPublisher:
    def __init__(self):
        self.events = []

    def publish_document_ready(self, event):
        self.events.append(event)


class _FailingPublisher:
    def __init__(self):
        self.calls = 0

    def publish_document_ready(self, event):
        self.calls += 1
        raise EventPublishError("transport down (secret-url)")


class TestOutboxRelay(unittest.TestCase):
    def setUp(self):
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        from database.models.outbox_event import OutboxEvent

        self.engine = create_engine("sqlite://")
        OutboxEvent.__table__.create(self.engine)
        self.db = sessionmaker(bind=self.engine)()

    def tearDown(self):
        self.db.close()
        self.engine.dispose()

    def test_enqueue_then_deliver_marks_published(self):
        from events.outbox import deliver_pending, enqueue_document_ready, pending_count

        event = _event()
        row = enqueue_document_ready(self.db, event)
        self.assertIsNotNone(row)
        self.db.commit()
        self.assertEqual(pending_count(self.db), 1)

        publisher = _OkPublisher()
        counts = deliver_pending(self.db, publisher)
        self.assertEqual(counts["published"], 1)
        self.assertEqual(publisher.events[0].document_version_id, event.document_version_id)
        self.assertEqual(row.status, "published")
        self.assertIsNotNone(row.published_at)
        self.assertEqual(pending_count(self.db), 0)

    def test_failure_increments_attempts_backs_off_and_never_stores_message(self):
        from events.outbox import deliver_pending, enqueue_document_ready

        row = enqueue_document_ready(self.db, _event())
        self.db.commit()
        counts = deliver_pending(self.db, _FailingPublisher())
        self.assertEqual(counts["failed"], 1)
        self.assertEqual(row.attempts, 1)
        self.assertEqual(row.status, "pending")
        self.assertEqual(row.last_error_type, "EventPublishError")
        self.assertIsNone(row.last_error_detail)
        self.assertGreater(row.available_at, row.created_at)

    def test_dead_after_attempt_budget(self):
        from events.outbox import deliver_pending, enqueue_document_ready

        row = enqueue_document_ready(self.db, _event())
        self.db.commit()
        counts = deliver_pending(
            self.db, _FailingPublisher(), max_delivery_attempts=1
        )
        self.assertEqual(counts["dead"], 1)
        self.assertEqual(row.status, "dead")

    def test_not_due_rows_are_not_claimed(self):
        from events.outbox import deliver_pending, enqueue_document_ready

        row = enqueue_document_ready(self.db, _event())
        row.available_at = datetime.now(timezone.utc) + timedelta(hours=1)
        self.db.commit()
        publisher = _OkPublisher()
        counts = deliver_pending(self.db, publisher)
        self.assertEqual(counts["published"], 0)
        self.assertEqual(publisher.events, [])


class TestUploadCompletion(unittest.TestCase):
    def _fixtures(self):
        import services.document_service as document_service
        from database.models.document_version import DocumentVersionStatus, MediaType

        org = uuid.uuid4()
        doc = SimpleNamespace(
            id=uuid.uuid4(), organizationId=org, workspaceId=None,
            scope=SimpleNamespace(value="global"), document_name="report.pdf",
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
            def __init__(self):
                self.added = []
                self.commits = 0
                self.added_at_commit = None

            def get(self, model, _id):
                from database.models.document import Document
                from database.models.document_version import DocumentVersion

                if model is DocumentVersion:
                    return version
                if model is Document:
                    return doc
                raise AssertionError(f"unexpected model {model}")

            def add(self, obj):
                self.added.append(obj)

            def commit(self):
                self.commits += 1

            def rollback(self):
                pass

            def refresh(self, _obj):
                pass

        return document_service, _Db(), doc, version

    def _request(self):
        from dto.request.complete_upload import CompleteUploadRequest

        return CompleteUploadRequest(
            uploadId="upload-1",
            parts=[{"partNumber": 1, "etag": "e1", "partSize": 10}],
            hash=None,
        )

    def test_outbox_row_written_in_same_transaction_before_commit(self):
        from database.models.document_version import DocumentVersionStatus
        from database.models.outbox_event import OutboxEvent

        document_service, db, doc, version = self._fixtures()
        user = SimpleNamespace(id=uuid.uuid4(), role="org_admin")
        finish_result = {"finalUrl": "https://x/old", "fileSize": 10, "etag": "e1"}
        order = []

        real_commit = db.commit

        def commit_spy():
            order.append(("commit", [type(o).__name__ for o in db.added]))
            real_commit()

        db.commit = commit_spy
        with (
            patch.object(document_service, "finish_upload", return_value=finish_result),
            patch.object(document_service, "move_object") as move,
            patch.object(document_service, "_authorize_upload"),
        ):
            response = document_service.complete_upload_handler(
                db, version.versionId, self._request(), user
            )
        self.assertEqual(version.status, DocumentVersionStatus.UPLOADED)
        move.assert_called_once()
        outbox_rows = [o for o in db.added if isinstance(o, OutboxEvent)]
        self.assertEqual(len(outbox_rows), 1)
        self.assertEqual(outbox_rows[0].aggregate_id, str(version.versionId))
        self.assertEqual(outbox_rows[0].status, "pending")
        # The row existed BEFORE the first commit of the transition.
        self.assertIn("OutboxEvent", order[0][1])
        self.assertEqual(response.status, DocumentVersionStatus.UPLOADED)

    def test_move_failure_compensates_multipart_and_marks_aborted(self):
        from core.exception_handler import ObjectStorageError
        from database.models.document_version import DocumentVersionStatus

        document_service, db, doc, version = self._fixtures()
        user = SimpleNamespace(id=uuid.uuid4(), role="org_admin")
        finish_result = {"finalUrl": "https://x/old", "fileSize": 10, "etag": "e1"}
        old_key = version.objectKey
        with (
            patch.object(document_service, "finish_upload", return_value=finish_result),
            patch.object(document_service, "move_object", side_effect=RuntimeError("r2 down")),
            patch.object(document_service, "abort_upload") as abort,
            patch.object(document_service, "delete_object") as delete,
            patch.object(document_service, "_authorize_upload"),
        ):
            with self.assertRaises(ObjectStorageError):
                document_service.complete_upload_handler(
                    db, version.versionId, self._request(), user
                )
        abort.assert_called_once_with(old_key, "upload-1")
        delete.assert_called_once_with(old_key)
        self.assertEqual(version.status, DocumentVersionStatus.ABORTED)
        self.assertGreaterEqual(db.commits, 1)
        self.assertEqual(
            [o for o in db.added if type(o).__name__ == "OutboxEvent"], []
        )


class TestMcpBulkhead(unittest.TestCase):
    def tearDown(self):
        import services.mcp_client as mcp_client

        mcp_client.reset_mcp_bulkhead()
        os.environ.pop("MCP_GLOBAL_CONCURRENCY", None)
        os.environ.pop("MCP_BULKHEAD_TIMEOUT_SECONDS", None)

    def test_saturated_bulkhead_fails_fast_without_network(self):
        import services.mcp_client as mcp_client

        os.environ["MCP_GLOBAL_CONCURRENCY"] = "1"
        os.environ["MCP_BULKHEAD_TIMEOUT_SECONDS"] = "0.05"
        mcp_client.reset_mcp_bulkhead()
        client = mcp_client.McpServerClient(url="https://mcp.example.com", headers={})
        with mcp_client._mcp_slot("https://mcp.example.com"):
            with self.assertRaises(mcp_client.McpError):
                client.call_tool("some_tool", {})


if __name__ == "__main__":
    unittest.main()
