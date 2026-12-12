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
import re
import uuid
from datetime import datetime, timezone
from typing import Callable

from sqlalchemy import text
from sqlalchemy.orm import Session
from sqlalchemy import or_

from database.models.document import Document
from database.models.document_version import DocumentVersion, DocumentVersionStatus
from utils.object_storage import get_object_bytes
from core.exception_handler import NotFoundError, BadRequestError

logger = logging.getLogger("app.services.version_diff")


def resolve_document(
    db: Session,
    organization_id: uuid.UUID,
    document_ref: str,
    workspace_id: uuid.UUID | None = None,
    document_ids: list[uuid.UUID] | None = None,
) -> Document:
    """Find one document by id, exact name, or unique name prefix — scoped
    EXACTLY like retrieval (review fix #1): organization always, and the
    conversation's workspace visibility (workspace docs + org-global for
    workspace conversations; org-global only for global ones), plus the
    conversation's selected document filter when present. A document the
    retrieval path cannot see is unreachable here too."""
    ref = (document_ref or "").strip()
    if not ref:
        raise BadRequestError("Document reference is required")

    def _base():
        query = db.query(Document).filter(Document.organizationId == organization_id)
        if workspace_id is not None:
            query = query.filter(
                or_(Document.workspaceId == workspace_id, Document.workspaceId.is_(None))
            )
        else:
            query = query.filter(Document.workspaceId.is_(None))
        if document_ids is not None:
            query = query.filter(Document.id.in_(document_ids))
        return query

    document = None
    try:
        document = _base().filter(Document.id == uuid.UUID(ref)).first()
    except ValueError:
        pass
    if document is None:
        exact = _base().filter(Document.document_name == ref).all()
        if len(exact) == 1:
            document = exact[0]
        elif len(exact) > 1:
            raise BadRequestError(f"Multiple documents named {ref!r} — specify the document id")
    if document is None:
        candidates = _base().filter(Document.document_name.ilike(f"%{ref}%")).limit(5).all()
        if len(candidates) == 1:
            document = candidates[0]
        elif len(candidates) > 1:
            names = ", ".join(c.document_name for c in candidates)
            raise BadRequestError(f"Several documents match {ref!r}: {names} — be more specific")
    if document is None:
        raise NotFoundError(f"Document {document_ref!r} not found in this conversation's scope")
    return document


def list_versions(db: Session, document: Document) -> list[dict]:
    """Available versions of a document, newest first, with user-facing
    version numbers (1 = oldest available, so 'compare v1 and v3' maps to
    chronological order regardless of UUIDs)."""
    rows = (
        db.query(
            DocumentVersion.versionId,
            DocumentVersion.createdAt,
        )
        .filter(
            DocumentVersion.documentId == document.id,
            DocumentVersion.status == DocumentVersionStatus.AVAILABLE,
        )
        .order_by(DocumentVersion.createdAt.asc())
        .all()
    )
    # numbered 1..N chronologically; returned newest-first for display
    numbered = [
        {"version_id": str(r.versionId), "version_number": i + 1,
         "created_at": r.createdAt.isoformat() if r.createdAt else None}
        for i, r in enumerate(rows)
    ]
    return list(reversed(numbered))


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
        elif re.fullmatch(r"v?(\d+)", ref.strip(), re.IGNORECASE):
            # Human-facing version number: v1 = oldest available (chronological).
            number = int(re.fullmatch(r"v?(\d+)", ref.strip(), re.IGNORECASE).group(1))
            match = [v["version_id"] for v in versions if v["version_number"] == number]
            if match:
                return match[0]
            raise NotFoundError(
                f"Version {ref!r} not found — this document has "
                f"{len(versions)} available version(s), numbered v1 (oldest) to v{len(versions)} (newest)"
            )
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
    """Upsert by diff pair; concurrent duplicates collapse to one stored row.

    Replacing (rather than insert-if-absent) is what makes the versioned
    cache correct: a result written by an older algorithm version is
    recomputed and superseded instead of being served forever.
    """
    db.execute(text("""
        INSERT INTO document_version_diffs
            (id, organization_id, document_id, from_version, to_version, result, "createdAt")
        VALUES (:id, :org, :doc, :from_v, :to_v, CAST(:result AS jsonb), :now)
        ON CONFLICT (organization_id, document_id, from_version, to_version)
        DO UPDATE SET result = EXCLUDED.result
    """), {
        "id": str(uuid.uuid4()), "org": str(organization_id), "doc": str(document_id),
        "from_v": from_version, "to_v": to_version,
        "result": json.dumps(result, ensure_ascii=False, default=str),
        "now": datetime.now(timezone.utc),
    })
    db.commit()


def _cache_entry_is_usable(cached: dict, *, semantic_requested: bool) -> bool:
    """A cached diff is only served when it was produced by the CURRENT
    result contract and — when the caller can run the semantic pass — it is
    not a degraded exact-only result."""
    from services.version_diff.engine import (
        DIFF_RESULT_VERSION, SEMANTIC_COMPLETE, SEMANTIC_NOT_REQUESTED,
    )

    if not isinstance(cached, dict):
        return False
    if cached.get("diff_version") != DIFF_RESULT_VERSION:
        return False
    status = cached.get("semantic_status")
    if status == SEMANTIC_COMPLETE:
        return True
    if status == SEMANTIC_NOT_REQUESTED:
        # A no-embedding computation is complete for its own contract; a
        # caller that CAN embed must not be denied the semantic pass.
        return not semantic_requested
    return False


# Change lists are trimmed largest-first; keys are ordered by how much a
# dropped entry costs the reader (matching tables are the densest, then
# per-element modifications, then plain additions/removals/moves).
_TRIMMABLE_KEYS = ("tables", "modified", "added", "removed", "moved")

# The truncation marker/note appended to a trimmed payload; its serialized
# size is reserved INSIDE the caller's budget by the trimming loop.
_TRUNCATION_NOTE = (
    "This diff was trimmed to fit the tool-result budget. Rerun "
    'compare_document_versions with a narrower "scope" to see the '
    "changes relevant to your question."
)
_TRUNCATION_OVERHEAD = len(
    json.dumps({"truncated": True, "truncation_note": _TRUNCATION_NOTE})
) + 2


def bound_diff_result(diff: dict, max_chars: int) -> dict:
    """Trim a diff result so its JSON serialization fits `max_chars` while
    remaining VALID JSON.

    Naive string slicing would cut mid-escape and hand the model broken
    JSON to reason over. Entries are instead dropped from the largest
    change list first (whole objects only), and a `truncated` flag plus a
    note tell the model the payload was bounded — a narrower scope re-run
    shows the full picture. Metadata (summary, versions, document) is
    always preserved; the marker/note itself is reserved inside the
    budget."""
    payload = dict(diff)
    lists = {
        key: list(payload.get(key) or [])
        for key in _TRIMMABLE_KEYS
        if isinstance(payload.get(key), list)
    }
    trimmed_any = False
    while True:
        try:
            serialized = json.dumps(payload, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            break
        allowance = _TRUNCATION_OVERHEAD if trimmed_any else 0
        if len(serialized) + allowance <= max_chars:
            break
        largest_key, largest = None, -1
        for key, entries in lists.items():
            if len(entries) > largest:
                largest_key, largest = key, len(entries)
        if largest_key is None or largest == 0:
            # Nothing left to trim: keep the payload (metadata only) as-is;
            # the caller's byte cap is advisory at this floor.
            break
        removed = lists[largest_key].pop()
        payload[largest_key] = list(lists[largest_key])
        trimmed_any = True
    if trimmed_any:
        payload["truncated"] = True
        payload["truncation_note"] = _TRUNCATION_NOTE
    return payload


def compare_versions(
    db: Session,
    organization_id: uuid.UUID,
    document_ref: str,
    from_version: str | None = None,
    to_version: str | None = None,
    scope: list[str] | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    workspace_id: uuid.UUID | None = None,
    document_ids: list[uuid.UUID] | None = None,
) -> dict:
    """One comparison invocation: resolve (scope-enforced) → load snapshots →
    diff → cache.

    Cache semantics (review fix #2): the FULL diff (no scope) is what gets
    cached; `scope` is applied as a post-filter on the returned copy. A
    scoped query can therefore never poison the cache for a full query, or
    vice versa — both hit the same complete diff and get different views of
    it."""
    document = resolve_document(db, organization_id, document_ref,
                                workspace_id=workspace_id, document_ids=document_ids)
    from_v, to_v = resolve_versions(db, document, from_version, to_version)

    cached = _cached_diff(db, organization_id, document.id, from_v, to_v)
    if cached is not None and _cache_entry_is_usable(
        cached, semantic_requested=embed_fn is not None
    ):
        logger.info("Version diff cache hit: %s → %s", from_v[:8], to_v[:8])
        full = {**cached, "document": document.document_name, "document_id": str(document.id), "cached": True}
    else:
        if cached is not None:
            logger.info(
                "Version diff cache entry unusable (version/status); recomputing %s → %s",
                from_v[:8], to_v[:8],
            )
        old_snapshot = _load_snapshot(from_v)
        new_snapshot = _load_snapshot(to_v)

        from services.version_diff.engine import (
            SEMANTIC_UNAVAILABLE, diff_canonical_documents,
        )
        diff = diff_canonical_documents(
            old_snapshot, new_snapshot,
            from_version=from_v, to_version=to_v,
            embed_fn=embed_fn,
        )
        full = {**diff.to_dict(), "document": document.document_name, "document_id": str(document.id), "cached": False}
        if diff.semantic_status == SEMANTIC_UNAVAILABLE:
            # Never persist an exact-only diff as if it were complete: the
            # semantic pass may succeed on the next invocation.
            logger.warning(
                "Version diff computed with semantic matching unavailable; not cached"
            )
        else:
            try:
                _store_diff(db, organization_id, document.id, from_v, to_v, diff.to_dict())
            except Exception as exc:  # cache write must never fail the comparison
                logger.warning("Diff cache write failed: %s", exc)
                db.rollback()

    if scope:
        from services.version_diff.engine import filter_diff_result
        filtered = filter_diff_result(full, scope)
        filtered["document"] = full["document"]
        filtered["document_id"] = full["document_id"]
        filtered["cached"] = full["cached"]
        filtered["scope"] = scope
        return filtered
    return full
