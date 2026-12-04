"""Version-diff service: snapshot loading, version resolution, result caching.

Snapshots come from R2 (derived/<version_id>/canonical_document.json), written
by the ingestion worker's artifact mirroring. Diffs are computed ONLY on
demand (never during ingestion) and cached in document_version_diffs with a
unique (organization_id, document_id, from_version, to_version) key —
concurrent duplicate requests collapse to one computation via insert-if-absent.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Callable

from sqlalchemy import text
from sqlalchemy.orm import Session

from database.models.document import Document
from database.models.document_version import DocumentVersion, DocumentVersionStatus
from utils.object_storage import get_object_bytes
from utils.exception_handler import NotFoundError, BadRequestError

logger = logging.getLogger("app.services.version_diff")


def resolve_document(db: Session, organization_id: uuid.UUID, document_ref: str) -> Document:
    """Find one org-scoped document by id, exact name, or unique name prefix."""
    ref = (document_ref or "").strip()
    if not ref:
        raise BadRequestError("Document reference is required")
    document = None
    try:
        document = db.query(Document).filter(
            Document.id == uuid.UUID(ref),
            Document.organizationId == organization_id,
        ).first()
    except ValueError:
        pass
    if document is None:
        exact = db.query(Document).filter(
            Document.document_name == ref,
            Document.organizationId == organization_id,
        ).all()
        if len(exact) == 1:
            document = exact[0]
        elif len(exact) > 1:
            raise BadRequestError(f"Multiple documents named {ref!r} — specify the document id")
    if document is None:
        candidates = db.query(Document).filter(
            Document.document_name.ilike(f"%{ref}%"),
            Document.organizationId == organization_id,
        ).limit(5).all()
        if len(candidates) == 1:
            document = candidates[0]
        elif len(candidates) > 1:
            names = ", ".join(c.document_name for c in candidates)
            raise BadRequestError(f"Several documents match {ref!r}: {names} — be more specific")
    if document is None:
        raise NotFoundError(f"Document {document_ref!r} not found in this organization")
    return document


def list_versions(db: Session, document: Document) -> list[dict]:
    """Available versions of a document, newest first."""
    rows = (
        db.query(
            DocumentVersion.versionId,
            DocumentVersion.createdAt,
            DocumentVersion.ingested_at,
        )
        .filter(
            DocumentVersion.documentId == document.id,
            DocumentVersion.status == DocumentVersionStatus.AVAILABLE,
        )
        .order_by(DocumentVersion.createdAt.desc())
        .all()
    )
    return [
        {"version_id": str(r.versionId), "created_at": r.createdAt.isoformat() if r.createdAt else None}
        for r in rows
    ]


def resolve_versions(
    db: Session,
    document: Document,
    from_version: str | None,
    to_version: str | None,
) -> tuple[str, str]:
    """Resolve version references. Accepts version ids, or the keywords
    'latest'/'previous'. Defaults: from = previous available, to = latest.
    Fewer than two available versions → actionable error."""
    versions = list_versions(db, document)
    if len(versions) < 2:
        raise BadRequestError(
            f"Document has {len(versions)} available version(s); at least two are required to compare"
        )

    def _resolve(ref: str | None, default: str) -> str:
        if not ref or ref.lower() == default:
            pass
        elif ref.lower() == "previous":
            return versions[1]["version_id"]
        elif ref.lower() == "latest":
            return versions[0]["version_id"]
        else:
            match = [v["version_id"] for v in versions if v["version_id"] == ref]
            if match:
                return match[0]
            prefix = [v["version_id"] for v in versions if v["version_id"].startswith(ref)]
            if len(prefix) == 1:
                return prefix[0]
            raise NotFoundError(f"Version {ref!r} not found (or not available) for this document")
        if default == "latest":
            return versions[0]["version_id"]
        return versions[1]["version_id"]

    return _resolve(from_version, "previous"), _resolve(to_version, "latest")


def _load_snapshot(version_id: str) -> dict:
    raw = get_object_bytes(f"derived/{version_id}/canonical_document.json")
    if raw is None:
        raise NotFoundError(
            f"No canonical snapshot stored for version {version_id[:8]}… "
            "(versions ingested before snapshot mirroring lack one)"
        )
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise BadRequestError(f"Canonical snapshot for version {version_id[:8]}… is unreadable") from exc


def _cached_diff(db: Session, organization_id, document_id, from_version, to_version) -> dict | None:
    row = db.execute(text("""
        SELECT result FROM document_version_diffs
        WHERE organization_id = :org AND document_id = :doc
          AND from_version = :from_v AND to_version = :to_v
    """), {
        "org": str(organization_id), "doc": str(document_id),
        "from_v": from_version, "to_v": to_version,
    }).first()
    return row[0] if row else None


def _store_diff(db: Session, organization_id, document_id, from_version, to_version, result: dict) -> None:
    """Insert-if-absent; concurrent duplicates collapse to one stored row."""
    db.execute(text("""
        INSERT INTO document_version_diffs
            (id, organization_id, document_id, from_version, to_version, result, "createdAt")
        VALUES (:id, :org, :doc, :from_v, :to_v, CAST(:result AS jsonb), :now)
        ON CONFLICT (organization_id, document_id, from_version, to_version) DO NOTHING
    """), {
        "id": str(uuid.uuid4()), "org": str(organization_id), "doc": str(document_id),
        "from_v": from_version, "to_v": to_version,
        "result": json.dumps(result, ensure_ascii=False, default=str),
        "now": datetime.now(timezone.utc),
    })
    db.commit()


def compare_versions(
    db: Session,
    organization_id: uuid.UUID,
    document_ref: str,
    from_version: str | None = None,
    to_version: str | None = None,
    scope: list[str] | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> dict:
    """One comparison invocation: resolve → load snapshots → diff → cache."""
    document = resolve_document(db, organization_id, document_ref)
    from_v, to_v = resolve_versions(db, document, from_version, to_version)

    cached = _cached_diff(db, organization_id, document.id, from_v, to_v)
    if cached is not None:
        logger.info("Version diff cache hit: %s → %s", from_v[:8], to_v[:8])
        return {**cached, "document": document.document_name, "document_id": str(document.id), "cached": True}

    old_snapshot = _load_snapshot(from_v)
    new_snapshot = _load_snapshot(to_v)

    from services.version_diff.engine import diff_canonical_documents
    diff = diff_canonical_documents(
        old_snapshot, new_snapshot,
        from_version=from_v, to_version=to_v,
        embed_fn=embed_fn, scope=scope,
    )
    result = {**diff.to_dict(), "document": document.document_name, "document_id": str(document.id), "cached": False}
    try:
        _store_diff(db, organization_id, document.id, from_v, to_v, diff.to_dict())
    except Exception as exc:  # cache write must never fail the comparison
        logger.warning("Diff cache write failed: %s", exc)
        db.rollback()
    return result
