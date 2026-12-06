import uuid
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from sqlalchemy.orm import Session

from database.db_engine import get_db
from database.models.document import Document
from database.models.document_version import DocumentVersion
from database.models.user import UserRole
from dto.request.create_document import RegisterDocumentRequest
from dto.request.complete_upload import CompleteUploadRequest
from dto.response.create_document import RegisterDocumentResponse
from dto.response.complete_upload import CompleteUploadResponse
from dto.response.get_workspace_documents import GetWorkspaceDocumentsResponse
from dto.response.base_response import BaseResponse
from services.document_service import (
    register_document_handler,
    complete_upload_handler,
    delete_document_handler,
    get_workspace_documents_handler,
    get_organization_documents_handler,
    delete_document_version_handler,
    get_document_version_download_handler,
    transition_to_available,
    transition_to_quarantined,
)
from core.auth_dependencies import CurrentUser
from core.exception_handler import (
    NotFoundError,
    ForbiddenError,
    ConflictError,
    ObjectStorageError,
    BadRequestError,
)
from dto.response.review_actions import (
    ReviewActionsResponse,
    ReviewActionUpdateRequest,
)
from services.review_action_service import (
    list_review_actions_handler,
    update_review_action_handler,
)

logger = logging.getLogger("app.controllers.document")

router = APIRouter(prefix="/document", tags=["Document"])


def _get_admin_document_version(
    db: Session,
    document_id: uuid.UUID,
    version_id: uuid.UUID,
    user: CurrentUser,
) -> DocumentVersion:
    if user.role != UserRole.ORG_ADMIN:
        raise ForbiddenError("Only organization admins can manage document versions")

    document = db.get(Document, document_id)
    if document is None:
        raise NotFoundError("Document not found")
    if str(document.organizationId) != str(user.organizationId):
        raise ForbiddenError("Document is outside your organization")

    version = db.get(DocumentVersion, version_id)
    if version is None or version.documentId != document.id:
        raise NotFoundError("Version not found for this document")
    return version


@router.get("/list", response_model=GetWorkspaceDocumentsResponse)
def get_workspace_documents(
    workspaceId: uuid.UUID,
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
    page: int = Query(1, ge=1),
    pageSize: int = Query(10, ge=1, le=100),
    includeGlobal: bool = Query(False),
):
    try:
        result = get_workspace_documents_handler(
            db, workspaceId, user, page, pageSize, include_global=includeGlobal
        )
        return GetWorkspaceDocumentsResponse(**result, message="Documents fetched successfully")
    except (NotFoundError, ForbiddenError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


@router.get("/global", response_model=GetWorkspaceDocumentsResponse)
def get_organization_documents(
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
    page: int = Query(1, ge=1),
    pageSize: int = Query(10, ge=1, le=100),
):
    try:
        result = get_organization_documents_handler(db, user.organizationId, user, page, pageSize)
        return GetWorkspaceDocumentsResponse(**result, message="Global documents fetched successfully")
    except (NotFoundError, ForbiddenError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


@router.delete("/{document_id}/versions/{version_id}", response_model=BaseResponse)
def delete_document_version(
    document_id: uuid.UUID,
    version_id: uuid.UUID,
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
):
    try:
        return BaseResponse(**delete_document_version_handler(db, document_id, version_id, user))
    except (NotFoundError, ForbiddenError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    except ObjectStorageError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=exc.detail)


@router.get("/{document_id}/versions/{version_id}/download")
def download_document_version(
    document_id: uuid.UUID,
    version_id: uuid.UUID,
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
):
    try:
        return get_document_version_download_handler(db, document_id, version_id, user)
    except (NotFoundError, ForbiddenError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    except ConflictError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


@router.post("/register/init", response_model=RegisterDocumentResponse)
def register_document(
    request: RegisterDocumentRequest,
    db: Annotated[Session, Depends(get_db)],
    user: CurrentUser,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key", max_length=64)] = None,
):
    return register_document_handler(db, request, user, idempotency_key)


@router.delete("/{document_id}", response_model=BaseResponse)
def delete_document(
    document_id: uuid.UUID,
    db: Annotated[Session, Depends(get_db)],
    user: CurrentUser,
):
    try:
        return BaseResponse(**delete_document_handler(db, document_id, user))
    except (NotFoundError, ForbiddenError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    except ObjectStorageError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=exc.detail)


@router.post("/register/{version_id}/complete", response_model=CompleteUploadResponse)
def complete_document_upload(
    version_id: uuid.UUID,
    request: CompleteUploadRequest,
    db: Annotated[Session, Depends(get_db)],
    user: CurrentUser,
):
    try:
        return complete_upload_handler(db, version_id, request, user)
    except (NotFoundError, ConflictError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    except ObjectStorageError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=exc.detail)


@router.post("/{document_id}/versions/{version_id}/quarantine")
def quarantine_document_version(
    document_id: uuid.UUID,
    version_id: uuid.UUID,
    db: Annotated[Session, Depends(get_db)],
    user: CurrentUser,
    reason: str = Query(..., min_length=1, max_length=500),
):
    """Quarantine a document version with a reason.

    Moves the document to the quarantined folder and sets the quarantine reason.
    Only org_admin can quarantine documents.
    """
    try:
        version = _get_admin_document_version(db, document_id, version_id, user)
        transition_to_quarantined(db, version, reason)
        return {"message": "Document version quarantined", "reason": reason}
    except (NotFoundError, ForbiddenError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    except ValueError as exc:
        raise HTTPException(status_code=exc.status_code if hasattr(exc, 'status_code') else 400, detail=str(exc))
    except ObjectStorageError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=exc.detail)


@router.get("/{document_id}/review-actions", response_model=ReviewActionsResponse)
def list_review_actions(
    document_id: uuid.UUID,
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
):
    """Review-queue items for a document (ingestion findings needing human action)."""
    try:
        result = list_review_actions_handler(db, document_id, user)
        return ReviewActionsResponse(**result)
    except (NotFoundError, ForbiddenError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


@router.patch("/{document_id}/review-actions/{action_id}", response_model=BaseResponse)
def update_review_action(
    document_id: uuid.UUID,
    action_id: uuid.UUID,
    request: ReviewActionUpdateRequest,
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
):
    """Resolve or dismiss one review action (org admins only)."""
    try:
        result = update_review_action_handler(db, document_id, action_id, user, request.status)
        return BaseResponse(**result)
    except (NotFoundError, ForbiddenError, BadRequestError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


@router.post("/{document_id}/versions/{version_id}/mark-safe")
def mark_document_version_safe(
    document_id: uuid.UUID,
    version_id: uuid.UUID,
    db: Annotated[Session, Depends(get_db)],
    user: CurrentUser,
):
    """Mark a document version as safe (move to safe storage).

    Moves the document from unprocessed to safe folder.
    Only org_admin can mark documents as safe.
    """
    try:
        version = _get_admin_document_version(db, document_id, version_id, user)
        transition_to_available(db, version)
        return {"message": "Document version marked as safe"}
    except (NotFoundError, ForbiddenError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    except ObjectStorageError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=exc.detail)
