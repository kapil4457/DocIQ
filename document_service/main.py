"""Document Service - Background Task Entry Point.

This service runs as a background worker that:
1. Polls for document versions with status PENDING
2. Runs file security checks on each document
7. Updates status based on security check results
8. Processes documents one by one until queue is empty
"""

import logging
import os
import socket
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from contextlib import contextmanager

from document_service.config import get_settings
from document_service.database import init_db, get_db_sync
from document_service.models import DocumentVersion, DocumentVersionStatus, MediaType
from document_service.security import DocumentSecurityOrchestrator, SecurityConfig, SecurityCheckResult
from document_service.security.scanners.antivirus import ClamAVScanner

# Canonical mapping from the DB MediaType enum to real MIME types AND the
# file extension used when staging downloads for validation/AV scanning.
# Single source of truth so mime and staged extension can never disagree.
MEDIA_TYPE_MAP = {
    MediaType.PDF: ("application/pdf", ".pdf"),
    MediaType.DOCX: ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".docx"),
    MediaType.TXT: ("text/plain", ".txt"),
    MediaType.MD: ("text/markdown", ".md"),
    MediaType.PNG: ("image/png", ".png"),
    MediaType.HTML: ("text/html", ".html"),
    MediaType.CSV: ("text/csv", ".csv"),
    MediaType.XLSX: ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", ".xlsx"),
    MediaType.PPTX: ("application/vnd.openxmlformats-officedocument.presentationml.presentation", ".pptx"),
}

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("document-service")

settings = get_settings()


@contextmanager
def get_db_session():
    """Context manager for database session."""
    db = get_db_sync()
    try:
        yield db
    finally:
        db.close()


def fetch_pending_versions(limit: int = 10, worker_id: str | None = None) -> list:
    """Atomically claim document versions queued for security checks, oldest first.

    UPLOADED is the canonical queue state (fresh uploads AND retries -
    retries are distinguished by retry_count > 0). SECURITY_PENDING only ever
    appears as a crash-recovery leftover.

    Claiming is atomic: FOR UPDATE SKIP LOCKED + status flip to
    SECURITY_RUNNING in the same transaction. Two workers can never claim the
    same version, and a claimed version is recoverable because the claim
    itself is the state change (no separate "mark running" step to crash on).
    The claim records `security_worker_id`, which fences every subsequent
    status transition — an expired-lease takeover by another worker cannot
    have its result overwritten by the previous (zombie) worker.
    """
    from sqlalchemy import text

    from document_service.database import engine

    with engine.begin() as connection:
        # Crash recovery first: a worker that died mid-check leaves rows in
        # security_running with a stale lease; requeue them for re-claiming.
        # Legacy rows (pre-fencing) may carry NO lease at all — they are
        # recoverable too, since every new claim always sets one.
        connection.execute(text("""
            UPDATE document_versions
            SET status = 'security_pending'::document_version_status,
                "modifiedAt" = :now
            WHERE status = 'security_running'::document_version_status
              AND (security_lease_expires_at IS NULL
                   OR security_lease_expires_at <= :now)
        """), {"now": datetime.now(timezone.utc)})

        rows = connection.execute(text("""
            WITH candidates AS (
                SELECT dv."versionId"
                FROM document_versions AS dv
                WHERE dv.status IN ('uploaded', 'security_pending')
                ORDER BY dv."createdAt" ASC, dv."versionId" ASC
                LIMIT :batch_size
                FOR UPDATE SKIP LOCKED
            )
            UPDATE document_versions AS dv
            SET status = 'security_running'::document_version_status,
                security_claimed_at = :now,
                security_lease_expires_at = :lease_expires,
                security_worker_id = :worker_id,
                "modifiedAt" = :now
            FROM candidates
            WHERE dv."versionId" = candidates."versionId"
            RETURNING dv."versionId"
        """), {
            "batch_size": limit,
            "now": datetime.now(timezone.utc),
            "lease_expires": datetime.now(timezone.utc) + timedelta(seconds=900),
            "worker_id": worker_id,
        }).fetchall()

    if not rows:
        return []
    claimed_ids = [row[0] for row in rows]

    # Load the claimed versions through the ORM (detached, like before).
    with get_db_session() as db:
        versions = db.query(DocumentVersion).filter(
            DocumentVersion.versionId.in_(claimed_ids)
        ).order_by(DocumentVersion.createdAt.asc()).all()
        for v in versions:
            db.expunge(v)
        return versions


def update_version_status(version_id: uuid.UUID, status: DocumentVersionStatus,
                          quarantine_reason: str | None = None,
                          retry_count: int | None = None,
                          worker_id: str | None = None) -> bool:
    """Update document version status and shift the R2 object folder to match.

    Lease fencing: when `worker_id` is supplied, the transition is only
    applied while the row is still SECURITY_RUNNING and still owned by that
    worker — a worker whose lease expired and whose claim was taken over by
    another worker cannot overwrite the newer owner's state. Transitions out
    of SECURITY_RUNNING also clear the lease columns (no stale claim fields
    on terminal states).

    Invariant: objectKey/storage_path always point to the key where the file
    actually exists. If the R2 move fails, the old key is kept (file still
    there) and the failure is logged loudly.
    """
    try:
        with get_db_session() as db:
            version = db.query(DocumentVersion).filter(
                DocumentVersion.versionId == version_id
            ).first()
            if not version:
                logger.warning(f"Version {version_id} not found")
                return False

            if worker_id is not None:
                owner = (version.status, version.security_worker_id)
                if owner != (DocumentVersionStatus.SECURITY_RUNNING, worker_id):
                    logger.warning(
                        f"Version {version_id} status change to {status.value} REJECTED: "
                        f"lease owned by {version.security_worker_id!r} in state "
                        f"{version.status.value!r}, claimant was {worker_id!r}"
                    )
                    return False

            old_status = version.status
            old_key = version.objectKey
            new_key = old_key

            if old_status != status and old_key:
                from document_service.models import Document
                from document_service.utils.object_storage import build_object_key, move_object

                document = db.query(Document).filter(
                    Document.id == version.documentId
                ).first()
                if document:
                    candidate_key = build_object_key(
                        str(document.organizationId),
                        str(document.id),
                        str(version.versionId),
                        status.value,
                    )
                    if candidate_key != old_key:
                        try:
                            move_object(old_key, candidate_key)
                            new_key = candidate_key
                        except Exception:
                            # Move failed: keep old key (file still exists there),
                            # commit the status change, and surface the error.
                            logger.exception(
                                f"R2 folder shift FAILED for version {version_id}: "
                                f"{old_key} -> {candidate_key}. Keys kept at old location."
                            )
                else:
                    logger.warning(
                        f"Document {version.documentId} not found; cannot compute new "
                        f"object key for version {version_id}. Status updated without move."
                    )

            version.status = status
            version.objectKey = new_key
            version.storage_path = new_key
            version.modifiedAt = datetime.now(timezone.utc)
            if quarantine_reason:
                version.quarantine_reason = quarantine_reason
            if retry_count is not None:
                version.retry_count = retry_count
            if old_status == DocumentVersionStatus.SECURITY_RUNNING:
                # Leaving the security stage: clear the claim (owner, lease)
                # so terminal states never carry stale fencing data.
                version.security_worker_id = None
                version.security_claimed_at = None
                version.security_lease_expires_at = None
            db.commit()
            return True
    except Exception as e:
        logger.exception(f"Failed to update version {version_id} status: {e}")
        return False


def update_version_status_with_retry(version_id: uuid.UUID, status: DocumentVersionStatus,
                                     retry_count: int, quarantine_reason: str | None = None,
                                     worker_id: str | None = None) -> bool:
    """Update document version status with retry count."""
    return update_version_status(version_id, status, quarantine_reason, retry_count,
                                 worker_id=worker_id)


@contextmanager
def _security_lease_heartbeat(version_id: uuid.UUID, worker_id: str):
    """Renew the security lease while a long scan (ClamAV, VLM) runs —
    mirrors the ingestion lease heartbeat. If the lease is lost (another
    worker took over), renewal fails loudly so the scan result will not be
    accepted (fencing rejects it)."""
    from sqlalchemy import text

    from document_service.database import engine

    stop = threading.Event()
    interval = 60.0

    def renew() -> None:
        while not stop.wait(interval):
            try:
                with engine.begin() as connection:
                    row = connection.execute(text("""
                        UPDATE document_versions
                        SET security_lease_expires_at = :expires,
                            "modifiedAt" = :now
                        WHERE "versionId" = :version_id
                          AND status = 'security_running'::document_version_status
                          AND security_worker_id = :worker_id
                        RETURNING "versionId"
                    """), {
                        "expires": datetime.now(timezone.utc) + timedelta(seconds=900),
                        "now": datetime.now(timezone.utc),
                        "version_id": version_id,
                        "worker_id": worker_id,
                    }).first()
                if row is None:
                    logger.error(
                        f"Security lease LOST for version {version_id} "
                        f"(worker {worker_id}) — a takeover likely occurred"
                    )
                    return
            except Exception:
                logger.exception(f"Security lease renewal failed for version {version_id}")

    thread = threading.Thread(target=renew, name="docusama-security-lease-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2)


def download_file_from_r2(object_key: str, local_path: str) -> bool:
    """Download file from R2 to local path for security checking."""
    try:
        from document_service.utils.object_storage import get_object
        return get_object(object_key, local_path)
    except Exception as e:
        logger.exception(f"Failed to download file {object_key}: {e}")
        return False


def run_security_checks_on_version(version, security_orchestrator: DocumentSecurityOrchestrator) -> dict:
    """Run security checks on a document version.

    Returns:
        dict with keys: 'status' (PASS/FAIL/QUARANTINE), 'reason', 'details', 'temp_path' (if PASS)
    """
    if not version.storage_path:
        return {
            "status": "FAIL",
            "reason": "No storage path available for security check",
            "details": "Document version has no storage path"
        }

    # Extension must reflect THIS VERSION's mediaType, not the document name.
    # A PDF uploaded as a new version of a PNG document must be staged as
    # .pdf - the document name still says .png (it's just a display label),
    # and staging it as .png would fail extension-vs-MIME validation.
    import tempfile
    import os

    shared_temp_dir = settings.security_scan_dir
    os.makedirs(shared_temp_dir, exist_ok=True)

    suffix = MEDIA_TYPE_MAP.get(version.mediaType, ("", ""))[1]

    with tempfile.NamedTemporaryFile(delete=False, dir=shared_temp_dir, suffix=suffix) as tmp:
        temp_path = tmp.name

    try:
        # Download file
        if not download_file_from_r2(version.storage_path, temp_path):
            return {
                "status": "RETRY",  # transient: network/storage hiccup, worth re-trying
                "reason": "Failed to download file for security check",
                "details": f"Could not download {version.storage_path}"
            }

        # MIME type for the security orchestrator - from the shared map,
        # derived from THIS version's mediaType.
        media_entry = MEDIA_TYPE_MAP.get(version.mediaType)
        if not media_entry:
            return {
                "status": "FAIL",
                "reason": "Unsupported media type",
                "details": f"MediaType {version.mediaType.value if version.mediaType else None} has no MIME mapping"
            }
        mime_type = media_entry[0]

        # Get document name for the orchestrator
        document_name = "unknown"
        try:
            with get_db_session() as db:
                from document_service.models import Document
                doc = db.query(Document).filter(Document.id == version.documentId).first()
                if doc:
                    document_name = doc.document_name
        except Exception:
            pass

        # Run security check using orchestrator
        report = security_orchestrator.inspect(temp_path, mime_type=mime_type, filename=document_name)

        # Temp file has served its purpose (validation + ClamAV scan);
        # the source of truth remains in R2, so always clean it up.
        if os.path.exists(temp_path):
            os.unlink(temp_path)

        if report.result == SecurityCheckResult.PASS:
            return {
                "status": "PASS",
                "reason": "Security check passed",
                "details": "File is safe for processing",
                "checks": report.checks,
            }
        else:
            # Always surface the specific reason (quarantine AND fail);
            # failed check names are appended so the UI can show detail.
            reason = report.reason or "Security check failed"
            failed_checks = [k for k, v in (report.checks or {}).items() if not v]
            if failed_checks:
                reason += f" (failed: {', '.join(failed_checks)})"

            # details can be a dict (orchestrator details) - stringify for DB
            details = report.details
            if isinstance(details, dict):
                parts = []
                for k, v in details.items():
                    if k == "format_validation" and isinstance(v, dict):
                        continue  # redundant with reason
                    parts.append(f"{k}: {v}")
                details = "; ".join(parts) if parts else None

            return {
                "status": report.result.value,
                "reason": reason,
                "details": details,
                "checks": report.checks,
            }
    except Exception as e:
        # Clean up temp file on exception
        if 'temp_path' in locals() and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass
        logger.exception(f"Security check failed with exception: {e}")
        return {
            "status": "FAIL",
            "reason": f"Security check error: {str(e)}",
            "details": str(e),
        }


def process_version(version, security_orchestrator: DocumentSecurityOrchestrator,
                    worker_id: str | None = None) -> bool:
    """Process a single document version through security checks.

    The version is already claimed (status=security_running, lease + worker id
    set by fetch_pending_versions); this function must not re-claim. The
    heartbeat renews the lease during long scans; every status transition
    carries the worker id so fencing can reject stale claimants.
    """
    logger.info(f"Processing version {version.versionId} (document: {version.documentId})")

    with _security_lease_heartbeat(version.versionId, worker_id):
        # Run security checks
        result = run_security_checks_on_version(version, security_orchestrator)
        # Normalize: result["status"] is a SecurityCheckResult enum value ("pass"/"fail"/"quarantine")
        result_status = str(result["status"]).lower()

        if result_status == "pass":
            # Security passed - hand off to the ingestion worker. The version only
            # becomes AVAILABLE after ingestion completes (mark_completed in
            # ingestion/state_manager.py sets available + ingested_at).
            success = update_version_status(version.versionId, DocumentVersionStatus.INGESTING,
                                            worker_id=worker_id)
            if success:
                logger.info(f"Version {version.versionId} passed security checks, queued for ingestion (INGESTING)")
            return success

        elif result_status == "quarantine":
            # Security failed critically - mark as SECURITY_FAILED
            reason = result.get("reason", "Security check failed")
            success = update_version_status(
                version.versionId,
                DocumentVersionStatus.SECURITY_FAILED,
                quarantine_reason=reason,
                worker_id=worker_id,
            )
            if success:
                logger.warning(f"Version {version.versionId} security failed: {reason}")
            return success

        elif result_status == "retry":
            # Transient failure (e.g. download hiccup): requeue for another pass.
            # These are the only failures worth retrying; deterministic format/
            # policy violations quarantine immediately instead.
            max_retries = 5
            if version.retry_count >= max_retries:
                reason = result.get("reason") or "Repeated transient failures during security check"
                success = update_version_status(
                    version.versionId,
                    DocumentVersionStatus.SECURITY_FAILED,
                    quarantine_reason=reason,
                    worker_id=worker_id,
                )
                if success:
                    logger.warning(f"Version {version.versionId} failed transiently after max retries: {reason}")
                return success
            logger.warning(f"Version {version.versionId} transient failure (attempt {version.retry_count + 1}/{max_retries}): {result.get('reason')}")
            return update_version_status_with_retry(version.versionId, DocumentVersionStatus.UPLOADED,
                                                    version.retry_count + 1, worker_id=worker_id)

        else:  # FAIL (deterministic policy/format violation)
            # These failures are deterministic: the same bytes will fail the same
            # check every time. Retrying cannot help, so quarantine immediately
            # with the specific reason.
            reason = result.get("reason") or result.get("details") or "Security check failed"
            success = update_version_status(
                version.versionId,
                DocumentVersionStatus.SECURITY_FAILED,
                quarantine_reason=reason,
                worker_id=worker_id,
            )
            if success:
                logger.warning(f"Version {version.versionId} security failed: {reason}")
            return success


def run_worker_loop(security_orchestrator: DocumentSecurityOrchestrator, ingestion_pipeline=None):
    """Main worker loop - security checks first, then ingestion.

    Lifecycle: uploaded -> (security) -> ingesting -> (ingestion pipeline)
    -> available + ingested_at. A version only becomes AVAILABLE after the
    ingestion pipeline has chunked, embedded and indexed it.
    """
    logger.info("Starting document service worker...")
    logger.info(f"Poll interval: {settings.worker_poll_interval}s, Batch size: {settings.worker_batch_size}")
    logger.info(f"Ingestion worker: {'enabled' if ingestion_pipeline else 'disabled'}")

    while True:
        try:
            security_worker_id = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
            # --- Stage 1: security checks ---
            versions = fetch_pending_versions(limit=settings.worker_batch_size,
                                              worker_id=security_worker_id)
            if versions:
                logger.info(f"Found {len(versions)} pending versions to security check")
                for version in versions:
                    try:
                        process_version(version, security_orchestrator,
                                        worker_id=security_worker_id)
                    except Exception as e:
                        logger.exception(f"Error processing version {version.versionId}: {e}")
                        # Mark as UPLOADED for retry (fenced: only the claim
                        # owner can make this transition)
                        update_version_status(version.versionId, DocumentVersionStatus.UPLOADED,
                                              worker_id=security_worker_id)
                continue  # drain the security queue before touching ingestion

            # --- Stage 2: ingestion (parse -> profile -> chunk -> embed -> index) ---
            if ingestion_pipeline is not None:
                ingested = ingestion_pipeline.run_worker_once(
                    worker_id=f"{socket.gethostname()}:{os.getpid()}",
                    batch_size=settings.worker_batch_size,
                )
                if ingested:
                    continue  # more work may be waiting; don't sleep yet

            logger.debug("No pending security or ingestion work, sleeping...")
            time.sleep(settings.worker_poll_interval)

        except KeyboardInterrupt:
            logger.info("Worker interrupted, shutting down...")
            break
        except Exception as e:
            logger.exception(f"Worker loop error: {e}")
            time.sleep(settings.worker_poll_interval)


def build_embedding_provider():
    """Pick the embedding provider: remote (EMBEDDING_PROVIDER) or local.

    Returns (provider, label) or (None, None) when the local provider's deps
    are unavailable (pipeline then can't run - handled by the caller).
    Remote config errors RAISE (fail fast) - see remote_providers.build_remote_embedding_provider.
    """
    from document_service.embeddings.remote_providers import build_remote_embedding_provider

    remote = build_remote_embedding_provider()
    if remote is not None:
        return remote, type(remote).__name__
    from document_service.embeddings.base import SentenceTransformerProvider

    model_name = os.getenv("INGESTION_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    provider = SentenceTransformerProvider(
        model_name=model_name,
        device=os.getenv("INGESTION_EMBEDDING_DEVICE") or None,
    )
    return provider, model_name


def build_ingestion_pipeline():
    """Construct the ingestion pipeline with embeddings + vector store.

    Returns None when embedding deps are unavailable, so the worker can still
    run security checks without ingestion.
    """
    try:
        from document_service.embeddings.embedding_manager import EmbeddingManager
        from document_service.intelligence.routing.extraction_router import ExtractionRouter
        from document_service.intelligence.routing.vision_providers import build_vision_provider
        from document_service.vector_store.repository import VectorRepository
        from document_service.ingestion.pipeline import IngestionPipeline

        # Remote provider (EMBEDDING_PROVIDER set) or local SentenceTransformer.
        # A remote provider failure raises here: the embedding model defines the
        # vector space of everything in pgvector, so silent degradation to a
        # different provider would corrupt retrieval consistency.
        embedding_provider, embedding_label = build_embedding_provider()
        manager = EmbeddingManager(embedding_provider)
        repository = VectorRepository(expected_dimension=manager.dimension)

        # Optional VLM fallback for poorly-extracted pages. build_vision_provider
        # returns None (and logs) when disabled or misconfigured - never raises.
        vision_provider = build_vision_provider()
        router = (
            ExtractionRouter(
                ocr_processor=vision_provider.ocr_processor,
                vision_processor=vision_provider.vision_processor,
            )
            if vision_provider
            else None
        )
        logger.info(
            "Ingestion pipeline ready (embedding provider: %s, dimension: %d, "
            "vision fallback: %s)",
            embedding_label, manager.dimension,
            vision_provider.model if vision_provider else "disabled",
        )
        return IngestionPipeline(
            embedding_manager=manager,
            vector_repository=repository,
            router=router,
        )
    except Exception as e:
        logger.warning(
            "Ingestion pipeline unavailable (%s). Security checks will run, "
            "but versions will stay INGESTING until a worker with embeddings starts.",
            e,
        )
        return None


def main():
    """Main entry point."""
    logger.info("=" * 50)
    logger.info("Document Service Background Task Starting")
    logger.info("=" * 50)

    # Initialize database
    logger.info("Initializing database...")
    init_db()
    logger.info("Database initialized")

    # Initialize security orchestrator
    logger.info("Initializing security orchestrator...")
    logger.info(f"ClamAV: {settings.clamav_host}:{settings.clamav_port}, scan dir: {settings.security_scan_dir}")
    security_config = SecurityConfig()
    clamav_scanner = ClamAVScanner(
        host=settings.clamav_host,
        port=settings.clamav_port,
        timeout=settings.clamav_timeout,
        shared_mount_host=settings.security_scan_dir,
        shared_mount_container=settings.clamav_shared_mount_container,
    )
    security_orchestrator = DocumentSecurityOrchestrator(config=security_config, antivirus_scanner=clamav_scanner)
    logger.info("Security orchestrator initialized")

    # Build the ingestion pipeline (parse -> profile -> chunk -> embed -> index).
    # May be None if embedding deps are missing; security checks still run.
    ingestion_pipeline = build_ingestion_pipeline()

    # Run both stages in one loop: security checks first, then ingestion
    # (a security pass queues the version as INGESTING for the pipeline).
    run_worker_loop(security_orchestrator, ingestion_pipeline)

    logger.info("Document Service Background Task Stopped")


if __name__ == "__main__":
    main()