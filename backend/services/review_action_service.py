"""Review-actions queue service: list and resolve ingestion findings."""

import logging
import uuid
from datetime import datetime, timezone

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from database.models.document import Document
from database.models.review_action import DocumentReviewAction, ReviewActionStatus
from database.models.user import UserRole
from database.models.workspace import WorkspaceMember
from utils.exception_handler import NotFoundError, ForbiddenError, BadRequestError

logger = logging.getLogger("app.services.review_action")

_ADMIN_ROLES = (UserRole.ORG_ADMIN, UserRole.ORG_SUPER_ADMIN, UserRole.SUPER_ADMIN)


def _assert_can_view(db: Session, document_id: uuid.UUID, user) -> Document:
    """Workspace visibility, consistent with RAG/comparison/document lists
    (review fix C): organization always; a workspace-scoped document is
    visible to org admins and to workspace MEMBERS — an ordinary member of
    another workspace cannot pull its review findings by id."""
    document = db.get(Document, document_id)
    if document is None:
        raise NotFoundError("Document not found")
    if document.organizationId != user.organizationId:
        raise ForbiddenError("Document is outside your organization")
    if document.workspaceId is not None and user.role not in _ADMIN_ROLES:
        member = db.scalar(
            select(func.count()).select_from(WorkspaceMember).where(
                WorkspaceMember.workspaceId == document.workspaceId,
                WorkspaceMember.userId == user.id,
            )
        )
        if not member:
            raise ForbiddenError("This document belongs to a workspace you are not a member of")
    return document


def list_review_actions_handler(db: Session, document_id: uuid.UUID, user) -> dict:
    """All actions for one document, newest first."""
    _assert_can_view(db, document_id, user)
    rows = (
        db.query(DocumentReviewAction)
        .filter(DocumentReviewAction.document_id == document_id)
        .order_by(DocumentReviewAction.createdAt.desc())
        .limit(200)
        .all()
    )
    actions = [
        {
            "id": r.id,
            "document_id": r.document_id,
            "version_id": r.version_id,
            "action_type": r.action_type,
            "reason": r.reason,
            "page_no": r.page_no,
            "status": r.status.value,
            "details": r.details,
            "created_at": r.createdAt,
            "resolved_at": r.resolved_at,
        }
        for r in rows
    ]
    pending = sum(1 for a in actions if a["status"] == "pending")
    return {"actions": actions, "pending_count": pending, "message": "ok"}


def update_review_action_handler(
    db: Session, document_id: uuid.UUID, action_id: uuid.UUID, user, new_status: str
) -> dict:
    """Resolve/dismiss one review action (org admins and super admins only)."""
    _assert_can_view(db, document_id, user)
    if user.role not in (UserRole.ORG_ADMIN, UserRole.ORG_SUPER_ADMIN, UserRole.SUPER_ADMIN):
        raise ForbiddenError("Only organization admins can resolve review actions")
    if new_status not in ("resolved", "dismissed"):
        raise BadRequestError("status must be 'resolved' or 'dismissed'")

    action = db.get(DocumentReviewAction, action_id)
    if action is None or action.document_id != document_id:
        raise NotFoundError("Review action not found")

    action.status = ReviewActionStatus(new_status)
    action.resolved_at = datetime.now(timezone.utc)
    action.resolved_by = user.id
    db.commit()
    return {"message": f"Review action {new_status}"}
