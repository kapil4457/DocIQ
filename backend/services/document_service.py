import uuid
import logging
from datetime import datetime, timezone

from sqlalchemy import select, func, or_, and_
from sqlalchemy.orm import Session

from database.models.document import Document, Scope as DocumentScope
from database.models.document_version import DocumentVersion, DocumentVersionStatus, MediaType
from database.models.user import User, UserRole
from database.models.workspace import Workspace, WorkspaceMember
from dto.request.create_document import RegisterDocumentRequest, MAX_FILE_SIZE
from dto.request.complete_upload import CompleteUploadRequest
from dto.response.create_document import RegisterDocumentResponse
from dto.response.complete_upload import CompleteUploadResponse
from utils.object_storage import start_upload, finish_upload, abort_upload, delete_object, download_url, resume_part_urls, head_object_etag, move_object, build_object_key, build_object_url
from events import create_event_publisher, DocumentReadyEvent
from core.exception_handler import ObjectStorageError, ForbiddenError, NotFoundError
from services.shared import (
    log_event,
    forbid,
    not_found,
    conflict,
    get_or_404,
    paginate,
    assert_super_admin_cannot_upload,
    assert_can_manage_organization_docs,
)

logger = logging.getLogger("app.services.document")


def _resolve_upload_context(db: Session, request: RegisterDocumentRequest, current_user):
    """Resolve the workspace and organization the upload belongs to, from server-side
    state rather than trusting the client: workspace-scoped uploads derive the org
    from the workspace, global uploads from the uploader's own organization."""
    if request.workspaceId is None:
        forbid(
            request.scope == DocumentScope.WORKSPACE,
            "workspaceId is required for workspace-scoped documents",
        )
        return None, current_user.organizationId

    workspace = db.get(Workspace, request.workspaceId)
    not_found(workspace is None, "Workspace not found", logger, workspaceId=str(request.workspaceId))
    return workspace, workspace.organizationId


def _authorize_upload(db: Session, current_user, scope: str, organization_id: uuid.UUID, workspace) -> None:
    assert_super_admin_cannot_upload(current_user)
    forbid(
        scope == "global" and current_user.role != UserRole.ORG_ADMIN,
        "Only organization admins can upload global documents",
        logger,
        userId=str(current_user.id),
        role=current_user.role.value,
    )
    assert_can_manage_organization_docs(current_user, organization_id)
    if scope == "workspace":
        from sqlalchemy import select

        forbid(workspace is None, "workspaceId is required for workspace-scoped documents")
        is_member = db.scalar(
            select(func.count()).select_from(WorkspaceMember).where(
                WorkspaceMember.workspaceId == workspace.id,
                WorkspaceMember.userId == current_user.id,
            )
        )
        forbid(not is_member, "You are not a member of this workspace", logger, userId=str(current_user.id))


def _get_or_create_document(db: Session, request: RegisterDocumentRequest, organization_id: uuid.UUID, current_user) -> Document:
    if request.documentId is None:
        document = Document(
            workspaceId=request.workspaceId,
            scope=request.scope,
            organizationId=organization_id,
            document_name=request.documentName,
            createdBy=current_user.id,
            modifiedBy=current_user.id,
        )
        db.add(document)
        db.flush()
        log_event(logger, "New document created", documentId=document.id)
        return document

    document = get_or_404(
        db,
        Document,
        request.documentId,
        logger,
        f"No document exists with document_id {request.documentId}",
    )
    if document.workspaceId != request.workspaceId or document.organizationId != organization_id:
        not_found(
            True,
            "Document does not belong to this workspace",
            logger,
            documentId=str(request.documentId),
            workspaceId=str(request.workspaceId),
        )

    # All versions of a document must share one media type: a document trail
    # mixing, say, PDF and PNG versions makes downstream processing (parsing,
    # ingestion, rendering) ambiguous. Reject at registration time.
    existing_type = db.scalar(
        select(DocumentVersion.mediaType)
        .where(DocumentVersion.documentId == document.id)
        .limit(1)
    )
    if existing_type is not None and existing_type != request.mediaType:
        conflict(
            True,
            f"This document's versions are {existing_type.value}; a {request.mediaType.value} "
            f"file cannot be added as a version. Upload it as a new document instead.",
            logger,
            documentId=str(document.id),
            existingType=existing_type.value,
            requestedType=request.mediaType.value,
        )
    return document


def _create_pending_version(db: Session, document: Document, request: RegisterDocumentRequest, current_user, idempotency_key: str | None = None) -> DocumentVersion:
    document_version = DocumentVersion(
        documentId=document.id,
        mediaType=request.mediaType,
        workspaceId=request.workspaceId,
        fileSize=request.fileSize,
        createdBy=current_user.id,
        modifiedBy=current_user.id,
    )
    if idempotency_key:
        document_version.idempotency_key = idempotency_key
    db.add(document_version)
    db.flush()
    document_version.objectKey = build_object_key(
        str(document.organizationId),
        str(document.id),
        str(document_version.versionId),
        DocumentVersionStatus.PENDING.value,
    )
    document_version.storage_path = document_version.objectKey
    log_event(
        logger,
        "Document version created",
        versionId=document_version.versionId,
        documentId=document.id,
    )
    return document_version


def _replay_register(db: Session, request: RegisterDocumentRequest, current_user, idempotency_key: str) -> RegisterDocumentResponse | None:
    existing = db.scalar(
        select(DocumentVersion).where(DocumentVersion.idempotency_key == idempotency_key)
    )
    if existing is None:
        return None

    forbid(
        existing.createdBy != current_user.id,
        "Idempotency key already used by a different uploader",
        logger,
        idempotencyKey=idempotency_key,
    )
    if existing.status != DocumentVersionStatus.PENDING:
        conflict(
            True,
            "Upload with this idempotency key already completed",
            logger,
            idempotencyKey=idempotency_key,
            versionId=str(existing.versionId),
            status=existing.status.value,
        )
    conflict(
        existing.fileSize != request.fileSize,
        "File size differs from the original attempt for this idempotency key",
        logger,
        idempotencyKey=idempotency_key,
        expectedSize=existing.fileSize,
        actualSize=request.fileSize,
    )
    document = get_or_404(db, Document, existing.documentId, logger, "Parent document not found")
    conflict(
        document.workspaceId != request.workspaceId,
        "Workspace differs from the original attempt for this idempotency key",
        logger,
        idempotencyKey=idempotency_key,
        documentId=str(document.id),
    )

    upload_info = resume_part_urls(existing.objectKey, existing.uploadId, existing.fileSize)
    log_event(
        logger,
        "Register replayed for existing idempotency key",
        documentId=document.id,
        versionId=existing.versionId,
        uploadId=existing.uploadId,
    )
    response = RegisterDocumentResponse(
        documentId=document.id,
        versionId=existing.versionId,
        workspaceId=document.workspaceId,
        scope=document.scope,
        organizationId=document.organizationId,
        documentName=document.document_name,
        upload=upload_info,
    )
    response.message = "Document registered successfully"
    return response


def register_document_handler(db: Session, request: RegisterDocumentRequest, current_user, idempotency_key: str | None = None) -> RegisterDocumentResponse:
    workspace, organization_id = _resolve_upload_context(db, request, current_user)
    _authorize_upload(db, current_user, request.scope, organization_id, workspace)

    # Defense-in-depth: enforce 50MB limit even if DTO validation is bypassed
    forbid(
        request.fileSize > MAX_FILE_SIZE,
        f"File size exceeds maximum allowed limit of {MAX_FILE_SIZE // (1024 * 1024)} MB",
        logger,
        fileSize=request.fileSize,
        maxFileSize=MAX_FILE_SIZE,
    )

    if idempotency_key:
        replay = _replay_register(db, request, current_user, idempotency_key)
        if replay is not None:
            return replay

    log_event(
        logger,
        "Registering document",
        documentId=request.documentId,
        organizationId=organization_id,
        workspaceId=request.workspaceId,
        documentName=request.documentName,
        mediaType=request.mediaType.value,
        fileSize=request.fileSize,
        uploadedBy=str(current_user.id),
    )

    try:
        document = _get_or_create_document(db, request, organization_id, current_user)
        document_version = _create_pending_version(db, document, request, current_user, idempotency_key)

        try:
            upload_info = start_upload(document_version.objectKey, request.fileSize)
        except Exception as exc:
            log_event(
                logger,
                "Presigned URL generation failed",
                level=logging.ERROR,
                versionId=document_version.versionId,
                objectKey=document_version.objectKey,
            )
            raise ObjectStorageError("Failed to initialize file upload") from exc

        document_version.uploadId = upload_info["uploadId"]
        db.commit()
        db.refresh(document)
        db.refresh(document_version)
        log_event(
            logger,
            "Document registered successfully",
            documentId=document.id,
            versionId=document_version.versionId,
            uploadId=upload_info["uploadId"],
            totalParts=len(upload_info["partUrls"]),
        )

        response = RegisterDocumentResponse(
            documentId=document.id,
            versionId=document_version.versionId,
            workspaceId=document.workspaceId,
            scope=document.scope,
            organizationId=document.organizationId,
            documentName=request.documentName,
            upload=upload_info,
        )
        response.message = "Document registered successfully"
        return response

    except ObjectStorageError:
        db.rollback()
        raise
    except Exception:
        db.rollback()
        log_event(
            logger,
            "Unexpected error while registering document",
            level=logging.ERROR,
            documentId=request.documentId,
            documentName=request.documentName,
        )
        raise


def _build_complete_response(document, document_version, file_size: int, etag: str, stored_hash: str) -> CompleteUploadResponse:
    response = CompleteUploadResponse(
        documentId=document.id,
        versionId=document_version.versionId,
        status=document_version.status,
        sourceUrl=document_version.source_url,
        fileSize=file_size,
        etag=etag,
        hash=stored_hash,
        workspaceId=document.workspaceId,
        organizationId=document.organizationId,
        documentName=document.document_name,
        mediaType=document_version.mediaType.value,
        createdAt=document_version.createdAt,
    )
    response.message = "Document upload completed successfully"
    return response


def complete_upload_handler(db: Session, version_id: uuid.UUID, request: CompleteUploadRequest, current_user) -> CompleteUploadResponse:
    log_event(
        logger,
        "Completing document upload",
        versionId=version_id,
        uploadId=request.uploadId,
        partCount=len(request.parts),
    )

    document_version = get_or_404(
        db, DocumentVersion, version_id, logger,
        f"No document version exists with version_id {version_id}",
    )
    document = get_or_404(
        db, Document, document_version.documentId, logger, "Parent document not found",
    )
    workspace_obj = None
    if document.scope == DocumentScope.WORKSPACE and document.workspaceId is not None:
        workspace_obj = db.get(Workspace, document.workspaceId)
    _authorize_upload(db, current_user, document.scope.value, document.organizationId, workspace_obj)

    if document_version.status != DocumentVersionStatus.PENDING:
        conflict(
            request.uploadId != document_version.uploadId,
            "uploadId does not match the one issued for this version",
            logger,
            versionId=version_id,
            expectedUploadId=document_version.uploadId,
        )
        conflict(
            document_version.status == DocumentVersionStatus.ABORTED,
            "Upload for this version was aborted and cannot be completed",
            logger,
            versionId=version_id,
            status=document_version.status.value,
        )
        log_event(
            logger,
            "Complete replayed for already uploaded version",
            documentId=document.id,
            versionId=version_id,
            status=document_version.status.value,
        )
        return _build_complete_response(
            document,
            document_version,
            document_version.fileSize,
            head_object_etag(document_version.objectKey) or document_version.hash,
            document_version.hash,
        )

    conflict(
        request.uploadId != document_version.uploadId,
        "uploadId does not match the one issued for this version",
        logger,
        versionId=version_id,
        expectedUploadId=document_version.uploadId,
    )

    uploaded_parts = [{"PartNumber": part.partNumber, "ETag": part.etag} for part in request.parts]

    try:
        result = finish_upload(document_version.objectKey, request.uploadId, uploaded_parts)
    except Exception as exc:
        log_event(
            logger,
            "Failed to complete multipart upload in object storage",
            level=logging.ERROR,
            versionId=version_id,
            objectKey=document_version.objectKey,
        )
        raise ObjectStorageError("Failed to complete file upload") from exc

    if result["fileSize"] != document_version.fileSize:
        abort_upload(document_version.objectKey, request.uploadId)
        delete_object(document_version.objectKey)
        document_version.status = DocumentVersionStatus.ABORTED
        db.commit()
        conflict(
            True,
            f"Uploaded size {result['fileSize']} does not match registered size {document_version.fileSize}",
            logger,
            versionId=version_id,
            expectedSize=document_version.fileSize,
            actualSize=result["fileSize"],
        )

    # Move from pending folder to unprocessed folder (uploaded status)
    old_key = document_version.objectKey
    new_key = build_object_key(
        str(document.organizationId),
        str(document.id),
        str(document_version.versionId),
        DocumentVersionStatus.UPLOADED.value,
    )
    try:
        move_object(old_key, new_key)
    except Exception as exc:
        # Compensation: the multipart upload is already finished remotely,
        # so abort it, delete the pending object, and mark the version
        # ABORTED before surfacing the failure — storage and the row must
        # never disagree about a completed upload.
        logger.error(
            "Failed to move completed upload to the unprocessed folder; compensating",
            extra={"extra_data": {"documentVersionId": str(document_version.versionId)}},
            exc_info=True,
        )
        try:
            abort_upload(old_key, request.uploadId)
        except Exception:  # noqa: BLE001 — compensation is best-effort per step
            logger.warning("Multipart abort during compensation failed", exc_info=True)
        try:
            delete_object(old_key)
        except Exception:  # noqa: BLE001 — compensation is best-effort per step
            logger.warning("Pending-object delete during compensation failed", exc_info=True)
        document_version.status = DocumentVersionStatus.ABORTED
        try:
            db.commit()
        except Exception:  # noqa: BLE001
            db.rollback()
            logger.warning("Abort commit during compensation failed", exc_info=True)
        raise ObjectStorageError("Failed to complete file upload") from exc

    document_version.status = DocumentVersionStatus.UPLOADED
    document_version.objectKey = new_key
    document_version.storage_path = new_key
    # Final URL from the POST-MOVE key: the multipart result's finalUrl
    # names the pre-move pending key — the object no longer lives there
    # after the move, so storing it left every version with a dead source
    # URL.
    document_version.source_url = build_object_url(new_key)
    stored_hash = request.hash if request.hash else result["etag"]
    document_version.hash = stored_hash

    # Transactional outbox: the document-ready event is written in the SAME
    # transaction as the UPLOADED transition, so the announcement can never
    # be lost between commit and publish. The relay delivers at-least-once
    # with retries; consumers key idempotent effects on the version id.
    ready_event = DocumentReadyEvent(
        document_version_id=str(document_version.versionId),
        user_id=str(current_user.id),
        document_id=str(document.id),
        organization_id=str(document.organizationId),
        workspace_id=str(document.workspaceId) if document.workspaceId else None,
        object_key=new_key,
        file_size=document_version.fileSize,
        media_type=document_version.mediaType.value,
        sha256_hash=stored_hash,
        published_at=datetime.now(timezone.utc).isoformat(),
    )
    outbox_row = None
    try:
        from events.outbox import enqueue_document_ready

        outbox_row = enqueue_document_ready(db, ready_event)
    except Exception:  # noqa: BLE001 — poisoned session rolls back explicitly
        try:
            db.rollback()
        except Exception:  # noqa: BLE001
            logger.warning("Outbox enqueue rollback failed", exc_info=True)
        logger.warning(
            "Outbox enqueue failed; falling back to direct publish after commit",
            extra={"extra_data": {"documentVersionId": str(document_version.versionId)}},
            exc_info=True,
        )
        # Re-apply the transition the rollback expired, then commit it.
        document_version.status = DocumentVersionStatus.UPLOADED
        document_version.objectKey = new_key
        document_version.storage_path = new_key
        document_version.source_url = build_object_url(new_key)
        document_version.hash = stored_hash
        outbox_row = None
    db.commit()
    db.refresh(document_version)

    log_event(
        logger,
        "Document upload completed",
        documentId=document.id,
        versionId=version_id,
        fileSize=result["fileSize"],
        hashType="sha256" if request.hash else "etag",
        hash=stored_hash,
    )

    if outbox_row is not None:
        # Best-effort immediate relay; rows that fail stay PENDING for the
        # next relay pass (bounded retries in events/outbox.py).
        try:
            from events.outbox import deliver_pending

            deliver_pending(db, limit=20)
        except Exception:  # noqa: BLE001 — relay failures never fail the upload
            try:
                db.rollback()
            except Exception:  # noqa: BLE001
                logger.warning("Outbox relay rollback failed", exc_info=True)
            logger.warning(
                "Immediate outbox relay failed; row remains pending",
                extra={"extra_data": {"documentVersionId": str(document_version.versionId)}},
                exc_info=True,
            )
    else:
        # Legacy direct publish for sessions without outbox persistence
        # (unit-test stubs). Production sessions always take the outbox path.
        try:
            publisher = create_event_publisher()
            publisher.publish_document_ready(ready_event)
        except Exception:
            logger.warning(
                "Failed to publish document ready event (non-blocking)",
                extra={"extra_data": {"documentVersionId": str(document_version.versionId)}},
                exc_info=True,
            )

    return _build_complete_response(document, document_version, result["fileSize"], result["etag"], stored_hash)


def transition_to_available(db: Session, document_version: DocumentVersion) -> None:
    """Move document version from unprocessed to safe folder when processing succeeds."""
    if document_version.status == DocumentVersionStatus.AVAILABLE:
        return  # Already in safe

    organization_id = _organization_id_for_version(db, document_version)
    old_key = document_version.objectKey
    new_key = build_object_key(
        str(organization_id),
        str(document_version.documentId),
        str(document_version.versionId),
        DocumentVersionStatus.AVAILABLE.value,
    )

    def _apply() -> None:
        document_version.status = DocumentVersionStatus.AVAILABLE
        document_version.objectKey = new_key
        document_version.storage_path = new_key

    _move_storage_with_compensation(db, old_key, new_key, _apply)
    log_event(
        logger,
        "Document version moved to safe storage",
        versionId=document_version.versionId,
        documentId=document_version.documentId,
    )


def transition_to_quarantined(db: Session, document_version: DocumentVersion, reason: str) -> None:
    """Move document version to quarantined folder with reason."""
    if document_version.status == DocumentVersionStatus.QUARANTINED:
        return  # Already quarantined

    organization_id = _organization_id_for_version(db, document_version)
    old_key = document_version.objectKey
    new_key = build_object_key(
        str(organization_id),
        str(document_version.documentId),
        str(document_version.versionId),
        DocumentVersionStatus.QUARANTINED.value,
    )

    def _apply() -> None:
        document_version.status = DocumentVersionStatus.QUARANTINED
        document_version.objectKey = new_key
        document_version.storage_path = new_key
        document_version.quarantine_reason = reason

    _move_storage_with_compensation(db, old_key, new_key, _apply)
    log_event(
        logger,
        "Document version quarantined",
        versionId=document_version.versionId,
        documentId=document_version.documentId,
        reason=reason,
    )


def _organization_id_for_version(db: Session, document_version: DocumentVersion) -> uuid.UUID:
    """Organization of a version's PARENT document, via explicit row lookup.

    DocumentVersion has no ORM relationship to Document (the models are
    deliberately relationship-free), so the previous
    `document_version.document.organizationId` attribute access raised
    AttributeError and 500'd every mark-safe/quarantine. The explicit load
    keeps the tenancy chain intact and fails honestly when the parent row
    is gone."""
    document = db.get(Document, document_version.documentId)
    if document is None:
        raise NotFoundError("Parent document not found")
    return document.organizationId


def _move_storage_with_compensation(db: Session, old_key, new_key, apply_status) -> None:
    """Storage move + DB commit with a compensating move-back on failure.

    Compensation ordering: the object moves FIRST, then the row commits. A
    crash or commit failure between the two would otherwise strand the
    object at the new key while the row still names the old one (and a
    retry would fail: the old key no longer exists). On commit failure the
    move is REVERSED so database and storage agree again; the row is rolled
    back with it and the next attempt converges (server-side copy is
    idempotent). If even the compensation fails, the object is orphaned at
    the new key — logged critical, row unchanged, retry-safe — never a
    silent split state.

    Full design (multipart aborts + document-ready publication): see the
    outbox/compensation notes on complete_upload_handler."""
    if old_key == new_key:
        apply_status()
        db.commit()
        return
    move_object(old_key, new_key)
    try:
        apply_status()
        db.commit()
    except Exception:
        db.rollback()
        try:
            move_object(new_key, old_key)
        except Exception:  # noqa: BLE001 — compensation is best-effort
            logger.critical(
                "Storage move could not be compensated; object ORPHANED at %r "
                "(row unchanged, retry-safe)",
                new_key,
                exc_info=True,
            )
        raise


def move_document_version_storage(db: Session, document_version: DocumentVersion, new_status: DocumentVersionStatus, reason: str | None = None) -> None:
    """Move document version between storage folders based on status."""
    if new_status == DocumentVersionStatus.AVAILABLE:
        transition_to_available(db, document_version)
    elif new_status == DocumentVersionStatus.QUARANTINED:
        if not reason:
            raise ValueError("Quarantine reason is required")
        transition_to_quarantined(db, document_version, reason)
    # For other statuses, no move needed (stay in unprocessed)


def delete_document_handler(db: Session, document_id: uuid.UUID, current_user) -> dict:
    if current_user.role == UserRole.SUPER_ADMIN:
        raise ForbiddenError("Super admins cannot manage documents")

    document = get_or_404(db, Document, document_id, logger, "Document not found")
    forbid(
        current_user.organizationId != document.organizationId,
        "You can only manage documents in your own organization",
        logger,
        userId=str(current_user.id),
        documentId=str(document_id),
    )

    if document.scope == DocumentScope.GLOBAL:
        forbid(
            current_user.role != UserRole.ORG_ADMIN,
            "Only organization admins can delete global documents",
            logger,
            userId=str(current_user.id),
            role=current_user.role.value,
        )
    else:
        from database.models.workspace import Workspace as WorkspaceModel
        from services.workspace_service import assert_workspace_admin as _assert_ws_admin

        workspace = get_or_404(
            db, WorkspaceModel, document.workspaceId, logger, "Parent workspace not found",
        )
        member = db.scalar(
            select(func.count()).select_from(WorkspaceMember).where(
                WorkspaceMember.workspaceId == workspace.id,
                WorkspaceMember.userId == current_user.id,
            )
        )
        forbid(not member, "You are not a member of this workspace", logger, userId=str(current_user.id))
        is_uploader = document.createdBy == current_user.id
        if not is_uploader:
            _assert_ws_admin(db, workspace, current_user)

    versions = db.scalars(
        select(DocumentVersion).where(DocumentVersion.documentId == document.id)
    ).all()
    for version in versions:
        if version.status == DocumentVersionStatus.PENDING and version.uploadId and version.objectKey:
            abort_upload(version.objectKey, version.uploadId)
        if version.objectKey:
            try:
                delete_object(version.objectKey)
            except Exception:
                logger.error(
                    "Failed to delete object from storage, continuing with database removal",
                    extra={"extra_data": {"documentId": document.id, "objectKey": version.objectKey}},
                    exc_info=True,
                )

    document_name = document.document_name
    db.delete(document)
    db.commit()
    log_event(
        logger, "Document deleted",
        documentId=document_id,
        documentName=document_name,
        deletedBy=str(current_user.id),
        versionCount=len(versions),
    )
    return {"message": "Document deleted successfully"}


def get_workspace_documents_handler(
    db: Session,
    workspace_id: uuid.UUID,
    current_user,
    page: int,
    page_size: int,
    include_global: bool = False,
) -> dict:
    """Documents list for a workspace.

    include_global=False (default): the workspace's OWN documents — what the
    workspace management page shows.
    include_global=True: the full SEARCH scope of a workspace-scoped chat
    conversation — the workspace's documents PLUS org-global ones, mirroring
    retrieval.search() exactly (workspace docs + workspace_id IS NULL).
    """
    from database.models.workspace import Workspace as WorkspaceModel

    workspace = get_or_404(db, WorkspaceModel, workspace_id, logger, "Workspace not found")
    forbid(
        current_user.organizationId != workspace.organizationId,
        "You do not have access to this workspace",
        logger,
        userId=str(current_user.id),
    )
    is_member = db.scalar(
        select(func.count()).select_from(WorkspaceMember).where(
            WorkspaceMember.workspaceId == workspace.id,
            WorkspaceMember.userId == current_user.id,
        )
    )
    forbid(not is_member, "You are not a member of this workspace", logger, userId=str(current_user.id))

    if include_global:
        doc_filter = or_(
            Document.workspaceId == workspace.id,
            and_(
                Document.workspaceId.is_(None),
                Document.organizationId == workspace.organizationId,
            ),
        )
    else:
        doc_filter = Document.workspaceId == workspace.id
    doc_scope = select(Document).where(doc_filter)
    doc_count = select(func.count()).select_from(Document).where(doc_filter)
    result = paginate(db, doc_scope.order_by(Document.createdAt.desc()), doc_count, page, page_size)
    documents = result["items"]

    doc_ids = [doc.id for doc in documents]
    versions_by_doc: dict = {}
    if doc_ids:
        version_rows = db.execute(
            select(DocumentVersion, User.name)
            .outerjoin(User, User.id == DocumentVersion.createdBy)
            .where(DocumentVersion.documentId.in_(doc_ids))
            .order_by(DocumentVersion.createdAt.desc())
        ).all()
        for version, uploader_name in version_rows:
            versions_by_doc.setdefault(version.documentId, []).append((version, uploader_name))

    uploader_names = {
        user_id: name
        for user_id, name in db.execute(
            select(User.id, User.name).where(User.id.in_([doc.createdBy for doc in documents] or [None]))
        ).all()
    } if documents else {}

    rows = []
    for doc in documents:
        versions = versions_by_doc.get(doc.id, [])
        active_version_id = next(
            (v.versionId for v, _ in versions if v.status == DocumentVersionStatus.AVAILABLE.value),
            None,
        )
        version_list = [
            {
                "versionId": v.versionId,
                "status": v.status.value if isinstance(v.status, DocumentVersionStatus) else v.status,
                "isActive": v.versionId == active_version_id,
                "uploadedByName": uploader_name,
                "uploadedById": str(v.createdBy) if v.createdBy else None,
                "fileSize": v.fileSize,
                "createdAt": v.createdAt,
                "quarantineReason": v.quarantine_reason,
            }
            for v, uploader_name in versions
        ]
        rows.append({
            "documentId": doc.id,
            "name": doc.document_name,
            "uploadedByName": uploader_names.get(doc.createdBy),
            "createdAt": doc.createdAt,
            "versionCount": len(versions),
            "mediaTypes": sorted({
                (v.mediaType.value if isinstance(v.mediaType, MediaType) else v.mediaType)
                for v, _ in versions
            }),
            "versions": version_list,
        })

    return {
        "documents": rows,
        "total": result["total"],
        "page": result["page"],
        "pageSize": page_size,
    }


def get_organization_documents_handler(
    db: Session, organization_id: uuid.UUID, current_user, page: int, page_size: int
) -> dict:
    """List global documents for an organization.
    org_admin: full version trails + upload (all docs)
    org_super_admin/participant: latest available version only (AVAILABLE docs only, read-only)"""
    forbid(
        current_user.organizationId != organization_id,
        "You can only access documents in your own organization",
        logger,
        userId=str(current_user.id),
    )
    is_admin = current_user.role == UserRole.ORG_ADMIN
    is_viewer = current_user.role in (UserRole.PARTICIPANT, UserRole.ORG_SUPER_ADMIN)
    forbid(
        not (is_admin or is_viewer),
        "Not authorized to view global documents",
        logger,
        userId=str(current_user.id),
        role=current_user.role.value,
    )

    # Viewers (participant, org_super_admin) only see latest available version
    show_full_trail = is_admin

    # For viewers, only show documents that have at least one AVAILABLE version
    if is_viewer and not is_admin:
        doc_scope = select(Document).where(
            Document.organizationId == organization_id,
            Document.scope == DocumentScope.GLOBAL,
            Document.id.in_(
                select(DocumentVersion.documentId).where(
                    DocumentVersion.status == DocumentVersionStatus.AVAILABLE
                )
            ),
        )
        doc_count = select(func.count()).select_from(Document).where(
            Document.organizationId == organization_id,
            Document.scope == DocumentScope.GLOBAL,
            Document.id.in_(
                select(DocumentVersion.documentId).where(
                    DocumentVersion.status == DocumentVersionStatus.AVAILABLE
                )
            ),
        )
    else:
        doc_scope = select(Document).where(
            Document.organizationId == organization_id,
            Document.scope == DocumentScope.GLOBAL,
        )
        doc_count = select(func.count()).select_from(Document).where(
            Document.organizationId == organization_id,
            Document.scope == DocumentScope.GLOBAL,
        )
    result = paginate(db, doc_scope.order_by(Document.createdAt.desc()), doc_count, page, page_size)
    documents = result["items"]

    doc_ids = [doc.id for doc in documents]
    versions_by_doc: dict = {}
    if doc_ids:
        version_rows = db.execute(
            select(DocumentVersion, User.name)
            .outerjoin(User, User.id == DocumentVersion.createdBy)
            .where(DocumentVersion.documentId.in_(doc_ids))
            .order_by(DocumentVersion.createdAt.desc())
        ).all()
        for version, uploader_name in version_rows:
            versions_by_doc.setdefault(version.documentId, []).append((version, uploader_name))

    uploader_names = {
        user_id: name
        for user_id, name in db.execute(
            select(User.id, User.name).where(User.id.in_([doc.createdBy for doc in documents] or [None]))
        ).all()
    } if documents else {}

    rows = []
    for doc in documents:
        versions = versions_by_doc.get(doc.id, [])
        active_version_id = next(
            (v.versionId for v, _ in versions if v.status == DocumentVersionStatus.AVAILABLE.value),
            None,
        )
        if show_full_trail:
            version_list = [
                {
                    "versionId": v.versionId,
                    "status": v.status.value if isinstance(v.status, DocumentVersionStatus) else v.status,
                    "isActive": v.versionId == active_version_id,
                    "uploadedByName": uploader_name,
                    "uploadedById": str(v.createdBy) if v.createdBy else None,
                    "fileSize": v.fileSize,
                    "createdAt": v.createdAt,
                    "quarantineReason": v.quarantine_reason,
                }
                for v, uploader_name in versions
            ]
        else:
            # Only latest available version for viewers (participant, org_super_admin)
            latest_available = next(
                (v for v, _ in versions if v.status == DocumentVersionStatus.AVAILABLE.value),
                None,
            )
            version_list = []
            if latest_available:
                uploader_name = next(
                    (name for v, name in versions if v.versionId == latest_available.versionId),
                    None,
                )
                version_list = [{
                    "versionId": latest_available.versionId,
                    "status": latest_available.status.value if isinstance(latest_available.status, DocumentVersionStatus) else latest_available.status,
                    "isActive": True,
                    "uploadedByName": uploader_name,
                    "fileSize": latest_available.fileSize,
                    "createdAt": latest_available.createdAt,
                }]
        rows.append({
            "documentId": doc.id,
            "name": doc.document_name,
            "uploadedByName": uploader_names.get(doc.createdBy),
            "createdAt": doc.createdAt,
            "versionCount": len(versions),
            "mediaTypes": sorted({
                (v.mediaType.value if isinstance(v.mediaType, MediaType) else v.mediaType)
                for v, _ in versions
            }),
            "versions": version_list,
        })

    return {
        "documents": rows,
        "total": result["total"],
        "page": result["page"],
        "pageSize": page_size,
    }


def delete_document_version_handler(
    db: Session, document_id: uuid.UUID, version_id: uuid.UUID, current_user
) -> dict:
    if current_user.role == UserRole.SUPER_ADMIN:
        raise ForbiddenError("Super admins cannot manage documents")

    document = get_or_404(db, Document, document_id, logger, "Document not found")
    forbid(
        current_user.organizationId != document.organizationId,
        "You can only manage documents in your own organization",
        logger,
        userId=str(current_user.id),
    )

    if document.scope == DocumentScope.WORKSPACE:
        from database.models.workspace import Workspace as WorkspaceModel
        from services.workspace_service import assert_workspace_access as _assert_ws_access

        workspace = get_or_404(
            db, WorkspaceModel, document.workspaceId, logger, "Parent workspace not found",
        )
        _assert_ws_access(db, workspace, current_user)
    else:
        forbid(
            current_user.role != UserRole.ORG_ADMIN,
            "Only organization admins can delete global document versions",
            logger,
            userId=str(current_user.id),
            role=current_user.role.value,
        )

    version = db.get(DocumentVersion, version_id)
    if version is None or version.documentId != document_id:
        raise NotFoundError("Version not found for this document")

    if version.status == DocumentVersionStatus.PENDING and version.uploadId and version.objectKey:
        abort_upload(version.objectKey, version.uploadId)
    if version.objectKey:
        try:
            delete_object(version.objectKey)
        except Exception:
            logger.error(
                "Failed to delete version object from storage, continuing with database removal",
                extra={"extra_data": {"versionId": version_id, "objectKey": version.objectKey}},
                exc_info=True,
            )

    db.delete(version)
    db.flush()

    remaining = db.scalar(
        select(func.count()).select_from(DocumentVersion).where(DocumentVersion.documentId == document_id)
    ) or 0
    if remaining == 0:
        document_name = document.document_name
        db.delete(document)
        db.commit()
        log_event(
            logger, "Document deleted after last version removed",
            documentId=document_id,
            documentName=document_name,
            deletedBy=str(current_user.id),
        )
        return {"message": "Version deleted. It was the last version, so the document was removed too."}

    db.commit()
    log_event(
        logger, "Document version deleted",
        documentId=document_id,
        versionId=version_id,
        deletedBy=str(current_user.id),
    )
    return {"message": "Version deleted successfully"}


def get_document_version_download_handler(
    db: Session, document_id: uuid.UUID, version_id: uuid.UUID, current_user
) -> dict:
    document = get_or_404(db, Document, document_id, logger, "Document not found")
    forbid(
        current_user.organizationId != document.organizationId,
        "You do not have access to this document",
        logger,
        userId=str(current_user.id),
    )

    is_org_admin = current_user.role == UserRole.ORG_ADMIN

    if document.scope == DocumentScope.WORKSPACE:
        from database.models.workspace import Workspace as WorkspaceModel
        from services.workspace_service import assert_workspace_access as _assert_ws_access

        workspace = get_or_404(
            db, WorkspaceModel, document.workspaceId, logger, "Parent workspace not found",
        )
        _assert_ws_access(db, workspace, current_user)

        version = db.get(DocumentVersion, version_id)
        if version is None or version.documentId != document_id:
            raise NotFoundError("Version not found for this document")

        # Workspace download privileges before AVAILABLE:
        #   - an organization admin that is a member of this workspace
        #   - the workspace creator (owner)
        #   - the uploader of this version (document admin/uploader)
        is_org_admin_member = is_org_admin and _is_workspace_member(db, workspace, current_user)
        is_ws_creator = workspace.userId == current_user.id
        is_uploader = version.createdBy == current_user.id
        privileged = is_org_admin_member or is_ws_creator or is_uploader
    else:
        version = db.get(DocumentVersion, version_id)
        if version is None or version.documentId != document_id:
            raise NotFoundError("Version not found for this document")

        # Global download privileges before AVAILABLE: the organization admin.
        # (Only org admins can upload global docs, so the uploader of a global
        # doc is always the org admin anyway.)
        privileged = is_org_admin

    if version is None or version.documentId != document_id:
        raise NotFoundError("Version not found for this document")

    if version.status == DocumentVersionStatus.AVAILABLE:
        # Ready for everyone who can see the document. Role gate for global
        # docs: org admin/super admin/participant may download; super admins
        # and outsiders already blocked above.
        if document.scope == DocumentScope.GLOBAL:
            forbid(
                current_user.role not in (UserRole.ORG_ADMIN, UserRole.ORG_SUPER_ADMIN, UserRole.PARTICIPANT),
                "Not authorized to download this document",
                logger,
                userId=str(current_user.id),
                role=current_user.role.value,
            )
    else:
        # Not yet AVAILABLE (in-flight, failed, quarantined): only privileged
        # users may download. Uploaders of failed versions can grab their own
        # file to inspect what went wrong; org admins can audit any stage.
        forbid(
            not privileged,
            f"This version is {version.status.value} and is not yet available for download",
            logger,
            userId=str(current_user.id),
            role=current_user.role.value,
            status=version.status.value,
        )

    filename = document.document_name
    if document.scope == DocumentScope.WORKSPACE:
        extension = version.mediaType.value
        if not filename.lower().endswith(f".{extension}"):
            filename = f"{filename}.{extension}"

    # Use storage_path for the actual file location
    object_key = version.storage_path or version.objectKey
    url = download_url(object_key, filename)
    log_event(
        logger, "Download URL issued",
        documentId=document_id,
        versionId=version_id,
        userId=str(current_user.id),
        status=version.status.value,
        privileged=privileged,
    )
    return {"url": url, "filename": filename}


def _is_workspace_member(db: Session, workspace, user) -> bool:
    from database.models.workspace import WorkspaceMember

    if workspace.userId == user.id:
        return True
    return bool(db.scalar(
        select(func.count()).select_from(WorkspaceMember).where(
            WorkspaceMember.workspaceId == workspace.id,
            WorkspaceMember.userId == user.id,
        )
    ))
