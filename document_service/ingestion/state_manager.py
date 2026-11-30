"""Atomic ingestion-job claiming, leases, retries and completion."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID

from sqlalchemy import text

from document_service.database import engine


@dataclass(frozen=True, slots=True)
class IngestionJob:
    version_id: UUID
    document_id: UUID
    organization_id: UUID
    workspace_id: UUID | None
    storage_path: str
    object_key: str | None
    media_type: str
    file_size: int | None
    attempt_count: int
    document_name: str | None = None


class IngestionStateManager:
    """Database-backed job state manager using PostgreSQL row locking."""

    def __init__(
        self,
        lease_seconds: int = 900,
        max_attempts: int = 5,
        retry_base_seconds: int = 30,
        retry_max_seconds: int = 1800,
    ) -> None:
        if min(lease_seconds, max_attempts, retry_base_seconds, retry_max_seconds) <= 0:
            raise ValueError("Lease, retry and attempt settings must be positive")
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self.retry_base_seconds = retry_base_seconds
        self.retry_max_seconds = retry_max_seconds

    def claim_batch(self, worker_id: str, batch_size: int = 5) -> list[IngestionJob]:
        if not worker_id.strip():
            raise ValueError("worker_id cannot be empty")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        now = datetime.now(timezone.utc)
        lease_expires = now + timedelta(seconds=self.lease_seconds)

        with engine.begin() as connection:
            # Expired jobs that have exhausted their retry budget are dead-lettered.
            connection.execute(text("""
                UPDATE document_versions
                SET status = 'processing_failed'::document_version_status,
                    ingestion_dead_lettered_at = :now,
                    ingestion_worker_id = NULL,
                    ingestion_claimed_at = NULL,
                    ingestion_lease_expires_at = NULL,
                    ingestion_error = COALESCE(ingestion_error, 'Ingestion lease expired after maximum attempts'),
                    "modifiedAt" = :now
                WHERE status = 'ingesting'
                  AND ingested_at IS NULL
                  AND ingestion_lease_expires_at <= :now
                  AND ingestion_attempt_count >= :max_attempts
            """), {"now": now, "max_attempts": self.max_attempts})

            rows = connection.execute(text("""
                WITH candidates AS (
                    SELECT dv."versionId"
                    FROM document_versions AS dv
                    WHERE dv.ingested_at IS NULL
                      AND dv.ingestion_dead_lettered_at IS NULL
                      AND COALESCE(dv.ingestion_attempt_count, 0) < :max_attempts
                      AND (
                          (
                              dv.status = 'processing_failed'::document_version_status
                              AND (
                                  dv.ingestion_next_retry_at IS NULL
                                  OR dv.ingestion_next_retry_at <= :now
                              )
                          )
                          OR (
                              dv.status = 'ingesting'::document_version_status
                              AND (
                                  dv.ingestion_lease_expires_at IS NULL
                                  OR dv.ingestion_lease_expires_at <= :now
                              )
                          )
                      )
                    ORDER BY dv."createdAt" ASC, dv."versionId" ASC
                    LIMIT :batch_size
                    FOR UPDATE SKIP LOCKED
                )
                UPDATE document_versions AS dv
                SET status = 'ingesting'::document_version_status,
                    ingestion_worker_id = :worker_id,
                    ingestion_claimed_at = :now,
                    ingestion_lease_expires_at = :lease_expires,
                    ingestion_attempt_count = COALESCE(dv.ingestion_attempt_count, 0) + 1,
                    ingestion_next_retry_at = NULL,
                    ingestion_error = NULL,
                    "modifiedAt" = :now
                FROM candidates
                WHERE dv."versionId" = candidates."versionId"
                RETURNING dv."versionId" AS version_id,
                          dv."documentId" AS document_id,
                          dv."workspaceId" AS workspace_id,
                          dv.storage_path,
                          dv."objectKey" AS object_key,
                          dv."mediaType" AS media_type,
                          dv."fileSize" AS file_size,
                          dv.ingestion_attempt_count AS attempt_count
            """), {
                "now": now,
                "lease_expires": lease_expires,
                "worker_id": worker_id,
                "batch_size": batch_size,
                "max_attempts": self.max_attempts,
            }).mappings().all()

            jobs: list[IngestionJob] = []
            for row in rows:
                document = connection.execute(text("""
                    SELECT "organizationId" AS organization_id, document_name
                    FROM documents WHERE id = :document_id
                """), {"document_id": row["document_id"]}).mappings().first()
                if not document:
                    # Don't return an unusable job. Mark it failed outside the row lock.
                    connection.execute(text("""
                        UPDATE document_versions
                        SET status = 'processing_failed'::document_version_status,
                            ingestion_worker_id = NULL,
                            ingestion_claimed_at = NULL,
                            ingestion_lease_expires_at = NULL,
                            ingestion_dead_lettered_at = :now,
                            ingestion_error = 'Parent document record not found',
                            "modifiedAt" = :now
                        WHERE "versionId" = :version_id
                    """), {"now": now, "version_id": row["version_id"]})
                    continue

                key = row["storage_path"] or row["object_key"]
                if not key:
                    connection.execute(text("""
                        UPDATE document_versions
                        SET status = 'processing_failed'::document_version_status,
                            ingestion_worker_id = NULL,
                            ingestion_claimed_at = NULL,
                            ingestion_lease_expires_at = NULL,
                            ingestion_dead_lettered_at = :now,
                            ingestion_error = 'No object storage key available',
                            "modifiedAt" = :now
                        WHERE "versionId" = :version_id
                    """), {"now": now, "version_id": row["version_id"]})
                    continue

                jobs.append(IngestionJob(
                    version_id=row["version_id"],
                    document_id=row["document_id"],
                    organization_id=document["organization_id"],
                    workspace_id=row["workspace_id"],
                    storage_path=key,
                    object_key=row["object_key"],
                    media_type=str(getattr(row["media_type"], "value", row["media_type"])),
                    file_size=row["file_size"],
                    attempt_count=row["attempt_count"],
                    document_name=document["document_name"],
                ))
            return jobs

    def renew_lease(self, version_id: UUID, worker_id: str) -> bool:
        now = datetime.now(timezone.utc)
        with engine.begin() as connection:
            row = connection.execute(text("""
                UPDATE document_versions
                SET ingestion_lease_expires_at = :expires,
                    "modifiedAt" = :now
                WHERE "versionId" = :version_id
                  AND status = 'ingesting'::document_version_status
                  AND ingestion_worker_id = :worker_id
                RETURNING "versionId"
            """), {
                "expires": now + timedelta(seconds=self.lease_seconds),
                "now": now,
                "version_id": version_id,
                "worker_id": worker_id,
            }).first()
        return row is not None

    def mark_completed(
        self,
        version_id: UUID,
        worker_id: str,
        extraction_metrics: dict | None = None,
    ) -> bool:
        now = datetime.now(timezone.utc)
        with engine.begin() as connection:
            row = connection.execute(text("""
                UPDATE document_versions
                SET status = 'available'::document_version_status,
                    ingested_at = :now,
                    ingestion_worker_id = NULL,
                    ingestion_claimed_at = NULL,
                    ingestion_lease_expires_at = NULL,
                    ingestion_next_retry_at = NULL,
                    ingestion_dead_lettered_at = NULL,
                    ingestion_error = NULL,
                    extraction_metrics = CAST(:metrics AS jsonb),
                    "modifiedAt" = :now
                WHERE "versionId" = :version_id
                  AND status = 'ingesting'::document_version_status
                  AND ingestion_worker_id = :worker_id
                RETURNING "versionId"
            """), {
                "now": now,
                "version_id": version_id,
                "worker_id": worker_id,
                # None degrades to SQL NULL cleanly via CAST(NULL AS jsonb).
                "metrics": (
                    json.dumps(extraction_metrics, default=str)
                    if extraction_metrics is not None else None
                ),
            }).first()
        return row is not None

    def mark_failed(
        self,
        version_id: UUID,
        worker_id: str,
        error_message: str,
        retryable: bool = True,
    ) -> bool:
        now = datetime.now(timezone.utc)
        with engine.begin() as connection:
            row = connection.execute(text("""
                SELECT ingestion_attempt_count
                FROM document_versions
                WHERE "versionId" = :version_id
                  AND status = 'ingesting'::document_version_status
                  AND ingestion_worker_id = :worker_id
                FOR UPDATE
            """), {"version_id": version_id, "worker_id": worker_id}).first()
            if row is None:
                return False

            attempts = int(row[0] or 0)
            should_retry = retryable and attempts < self.max_attempts
            retry_at = None
            dead_lettered_at = None
            if should_retry:
                delay = min(
                    self.retry_base_seconds * (2 ** max(attempts - 1, 0)),
                    self.retry_max_seconds,
                )
                retry_at = now + timedelta(seconds=delay)
            else:
                dead_lettered_at = now

            connection.execute(text("""
                UPDATE document_versions
                SET status = 'processing_failed'::document_version_status,
                    ingestion_next_retry_at = :retry_at,
                    ingestion_dead_lettered_at = :dead_lettered_at,
                    ingestion_error = :error_message,
                    ingestion_worker_id = NULL,
                    ingestion_claimed_at = NULL,
                    ingestion_lease_expires_at = NULL,
                    "modifiedAt" = :now
                WHERE "versionId" = :version_id
                  AND ingestion_worker_id = :worker_id
            """), {
                "version_id": version_id,
                "worker_id": worker_id,
                "retry_at": retry_at,
                "dead_lettered_at": dead_lettered_at,
                "error_message": (error_message or "Unknown error")[:8000],
                "now": now,
            })
        return True

    def retry_dead_lettered(self, version_id: UUID) -> bool:
        now = datetime.now(timezone.utc)
        with engine.begin() as connection:
            row = connection.execute(text("""
                UPDATE document_versions
                SET status = 'ingesting'::document_version_status,
                    ingestion_attempt_count = 0,
                    ingestion_next_retry_at = NULL,
                    ingestion_dead_lettered_at = NULL,
                    ingestion_error = NULL,
                    ingestion_worker_id = NULL,
                    ingestion_claimed_at = NULL,
                    ingestion_lease_expires_at = NULL,
                    "modifiedAt" = :now
                WHERE "versionId" = :version_id
                  AND status = 'processing_failed'::document_version_status
                  AND ingestion_dead_lettered_at IS NOT NULL
                  AND ingested_at IS NULL
                RETURNING "versionId"
            """), {"version_id": version_id, "now": now}).first()
        return row is not None
