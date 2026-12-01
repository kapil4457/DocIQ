"""End-to-end flow test for document_service security pipeline.

Creates a real DB row + real R2 object (mimicking backend register+complete),
runs the real process_version with the real orchestrator + ClamAV, then audits:
  1. Status transitions in DB: uploaded -> security_running -> ingesting
     (clean) or security_failed (infected)
  2. R2 folder shift: uploaded/ -> ingesting/ on PASS, security_failed/ on
     quarantine
  3. objectKey/storage_path updated to the new location
  4. File actually exists at the new key (and not at the old one)
  5. Reason persisted for the quarantine path

NOTE: a clean document ends INGESTING, not AVAILABLE — the ingestion
pipeline is a separate stage that must run before AVAILABLE is set.

Usage:  python e2e_flow_test.py
Requires: document service deps, ClamAV container running, R2 credentials in .env
"""
import logging
import os
import uuid
from datetime import datetime, timezone

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("e2e")

from document_service.database import get_db_sync
from document_service.models import (
    Document, DocumentVersion, DocumentVersionStatus, DocumentScope, MediaType,
)
from document_service.utils.object_storage import (
    build_object_key, head_object, delete_object, get_object,
)
from document_service.config import get_settings

import boto3
from botocore.client import Config

s = get_settings()
s3 = boto3.client(
    "s3",
    endpoint_url=s.r2_endpoint,
    aws_access_key_id=s.r2_access_key_id,
    aws_secret_access_key=s.r2_secret_access_key,
    region_name="auto",
    config=Config(signature_version="s3v4"),
)

CLAMAV_TEST_FILE = (
    b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
)

SAFE_CONTENT = b"Hello end-to-end flow test - this is a clean text document.\n"


def upload(key: str, body: bytes):
    s3.put_object(Bucket=s.r2_bucket_name, Key=key, Body=body)


def cleanup_version(db, version_id: uuid.UUID, document_id: uuid.UUID):
    """Delete version row, document row, and any R2 objects for all folders."""
    v = db.query(DocumentVersion).filter(DocumentVersion.versionId == version_id).first()
    d = db.query(Document).filter(Document.id == document_id).first()
    if v:
        for folder in ("unprocessed", "safe", "quarantined", "pending",
                       "ingesting", "security_failed", "uploaded"):
            try:
                delete_object(f"{folder}/{v.objectKey.split('/', 1)[1]}")
            except Exception:
                pass
        if v.objectKey:
            try:
                delete_object(v.objectKey)
            except Exception:
                pass
        db.delete(v)
    if d:
        db.delete(d)
    db.commit()


def run_case(db, name: str, content: bytes, expect_status: DocumentVersionStatus,
             expect_folder: str, expect_reason: bool):
    """Run one security-check case.

    NOTE: expect_status is the status IMMEDIATELY after process_version().
    A clean document ends as INGESTING (not AVAILABLE) — it only becomes
    AVAILABLE after the separate ingestion pipeline claims and finishes it.
    The R2 folder shift still mirrors the new status value (ingesting/).
    """
    from document_service import main as svc

    org_id = uuid.UUID("3409d0ed-bbc8-447f-b1ec-df2d2ff33eaf")
    doc = Document(workspaceId=None, scope=DocumentScope.GLOBAL, organizationId=org_id,
                   document_name=name, createdAt=datetime.now(timezone.utc))
    db.add(doc)
    db.flush()
    ver = DocumentVersion(documentId=doc.id, status=DocumentVersionStatus.UPLOADED,
                          fileSize=len(content), mediaType=MediaType.TXT,
                          createdAt=datetime.now(timezone.utc))
    db.add(ver)
    db.flush()
    key = build_object_key(str(org_id), str(doc.id), str(ver.versionId), "uploaded")
    ver.objectKey = key
    ver.storage_path = key
    db.commit()
    db.expunge(ver)
    db.expunge(doc)
    vid, did = ver.versionId, doc.id

    try:
        upload(key, content)
        assert head_object(key), f"setup: file not at {key}"

        # Refresh version from DB (fresh copy like fetch_pending_versions does)
        v = db.query(DocumentVersion).filter(DocumentVersion.versionId == vid).first()
        db.expunge(v)

        from document_service.security import DocumentSecurityOrchestrator, SecurityConfig
        from document_service.security.scanners.antivirus import ClamAVScanner
        orch = DocumentSecurityOrchestrator(
            config=SecurityConfig(), antivirus_scanner=ClamAVScanner()
        )

        log.info("[%s] running process_version...", name)
        assert svc.process_version(v, orch), "process_version returned False"

        # ---- AUDIT ----
        db.expire_all()
        v2 = db.query(DocumentVersion).filter(DocumentVersion.versionId == vid).first()

        # 1. final status
        assert v2.status == expect_status, f"status={v2.status.value}, expected {expect_status.value}"

        # 2. objectKey points at the expected folder
        expected_key = build_object_key(str(org_id), str(doc.id), str(vid), expect_status.value)
        assert v2.objectKey == expected_key, f"objectKey={v2.objectKey}, expected {expected_key}"
        assert v2.storage_path == expected_key, "storage_path != objectKey"

        # 3. file really is at the new key, really gone from the old one
        assert head_object(expected_key), f"file missing at new key {expected_key}"
        old_key = build_object_key(str(org_id), str(doc.id), str(vid), "uploaded")
        if expected_key != old_key:
            assert head_object(old_key) is None, f"stale copy still at {old_key}"

        # 4. reason persisted for quarantine
        if expect_reason:
            assert v2.quarantine_reason, "quarantine_reason not persisted"

        # 5. content round-trips intact
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False) as t:
            tmp = t.name
        get_object(expected_key, tmp)
        with open(tmp, "rb") as f:
            assert f.read() == content, "content mismatch after move"
        os.remove(tmp)

        log.info("[%s] PASS: status=%s, file in %s/, keys synced, content intact",
                 name, v2.status.value, expect_folder)
        return True
    finally:
        cleanup_version(db, vid, did)


def main():
    db = get_db_sync()
    try:
        # Case 1: clean file -> INGESTING (the ingestion pipeline is a separate
        # stage; the version becomes AVAILABLE only after that worker finishes).
        run_case(db, "e2e_clean.txt", SAFE_CONTENT,
                 DocumentVersionStatus.INGESTING, "ingesting", expect_reason=False)

        # Case 2: EICAR test file -> ClamAV INFECTED -> SECURITY_FAILED in quarantined/
        run_case(db, "e2e_eicar.txt", CLAMAV_TEST_FILE,
                 DocumentVersionStatus.SECURITY_FAILED, "security_failed", expect_reason=True)
    finally:
        db.close()
    log.info("=== ALL END-TO-END CASES PASSED ===")


if __name__ == "__main__":
    main()
