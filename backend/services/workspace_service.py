import uuid
import logging

from sqlalchemy import select, func, or_, and_
from sqlalchemy.orm import Session

from database.models.user import User, UserRole
from database.models.workspace import Workspace, WorkspaceMember
from database.models.organization import Organization
from dto.request.create_workspace import CreateWorkspaceRequest
from dto.request.update_workspace import UpdateWorkspaceRequest
from utils.exception_handler import ConflictError, ForbiddenError, NotFoundError
from services.shared import log_event, conflict, get_or_404, paginate

logger = logging.getLogger("app.services.workspace")


def get_workspace_or_404(db: Session, workspace_id: uuid.UUID) -> Workspace:
    return get_or_404(db, Workspace, workspace_id, logger, "Workspace not found")


def assert_workspace_access(db: Session, workspace: Workspace, user) -> None:
    """Any org member who is the creator or an explicit member may enter."""
    if user.role == UserRole.SUPER_ADMIN:
        raise ForbiddenError("Super admins do not have access to workspaces")
    if user.organizationId != workspace.organizationId:
        raise ForbiddenError("You do not have access to this workspace")
    if workspace.userId == user.id:
        return
    is_member = db.scalar(
        select(func.count()).select_from(WorkspaceMember).where(
            WorkspaceMember.workspaceId == workspace.id,
            WorkspaceMember.userId == user.id,
        )
    )
    if not is_member:
        raise ForbiddenError("You do not have access to this workspace")


def assert_workspace_admin(db: Session, workspace: Workspace, user) -> None:
    """Creator or org super admin may rename, delete, share."""
    if user.role == UserRole.ORG_SUPER_ADMIN and user.organizationId == workspace.organizationId:
        return
    if workspace.userId == user.id:
        return
    raise ForbiddenError("Only the workspace creator or the organization super admin can manage this workspace")


def create_workspace_handler(db: Session, request: CreateWorkspaceRequest, current_user) -> dict:
    if current_user.role == UserRole.SUPER_ADMIN:
        raise ForbiddenError("Super admins cannot create workspaces")
    if current_user.organizationId is None:
        raise ForbiddenError("You must belong to an organization to create workspaces")

    duplicate = db.scalar(
        select(Workspace).where(
            Workspace.organizationId == current_user.organizationId,
            Workspace.name == request.name,
        )
    )
    conflict(duplicate is not None, f"A workspace named '{request.name}' already exists", logger, name=request.name)

    workspace = Workspace(
        name=request.name,
        userId=current_user.id,
        organizationId=current_user.organizationId,
        createdBy=current_user.id,
        modifiedBy=current_user.id,
    )
    db.add(workspace)
    db.flush()
    db.add(WorkspaceMember(
        workspaceId=workspace.id,
        userId=current_user.id,
        createdBy=current_user.id,
        modifiedBy=current_user.id,
    ))
    db.commit()
    db.refresh(workspace)
    member_count = db.scalar(
        select(func.count()).select_from(WorkspaceMember).where(WorkspaceMember.workspaceId == workspace.id)
    ) or 0
    log_event(
        logger, "Workspace created",
        workspaceId=workspace.id,
        organizationId=workspace.organizationId,
        createdBy=str(current_user.id),
    )
    return {
        "id": workspace.id,
        "name": workspace.name,
        "creatorId": workspace.userId,
        "memberCount": member_count,
    }


def get_workspace_handler(db: Session, workspace_id: uuid.UUID, current_user) -> dict:
    workspace = get_workspace_or_404(db, workspace_id)
    assert_workspace_access(db, workspace, current_user)
    member_count = db.scalar(
        select(func.count()).select_from(WorkspaceMember).where(WorkspaceMember.workspaceId == workspace.id)
    ) or 0
    return {
        "id": workspace.id,
        "name": workspace.name,
        "creatorId": workspace.userId,
        "memberCount": member_count,
    }


def get_all_workspaces_handler(db: Session, current_user, page: int, page_size: int) -> dict:
    if current_user.organizationId is None:
        raise ForbiddenError("You must belong to an organization to have workspaces")

    org_filter = Workspace.organizationId == current_user.organizationId
    access_filter = or_(
        Workspace.userId == current_user.id,
        Workspace.id.in_(
            select(WorkspaceMember.workspaceId).where(WorkspaceMember.userId == current_user.id)
        ),
    )
    base = select(Workspace).where(and_(org_filter, access_filter))
    count_stmt = select(func.count()).select_from(Workspace).where(and_(org_filter, access_filter))
    result = paginate(db, base.order_by(Workspace.createdAt.desc()), count_stmt, page, page_size)

    member_counts = {
        ws_id: count
        for ws_id, count in db.execute(
            select(WorkspaceMember.workspaceId, func.count())
            .where(WorkspaceMember.workspaceId.in_([w.id for w in result["items"]] or [None]))
            .group_by(WorkspaceMember.workspaceId)
        ).all()
    } if result["items"] else {}

    return {
        "workspaces": [
            {
                "id": ws.id,
                "name": ws.name,
                "creatorId": ws.userId,
                "memberCount": member_counts.get(ws.id, 1),
            }
            for ws in result["items"]
        ],
        "total": result["total"],
        "page": result["page"],
        "pageSize": result["pageSize"],
    }


def update_workspace_handler(db: Session, workspace_id: uuid.UUID, request: UpdateWorkspaceRequest, current_user) -> Workspace:
    workspace = get_workspace_or_404(db, workspace_id)
    assert_workspace_access(db, workspace, current_user)
    assert_workspace_admin(db, workspace, current_user)

    if request.name is not None:
        duplicate = db.scalar(
            select(Workspace).where(
                Workspace.organizationId == workspace.organizationId,
                Workspace.name == request.name,
                Workspace.id != workspace.id,
            )
        )
        conflict(duplicate is not None, f"A workspace named '{request.name}' already exists", logger, name=request.name)
        workspace.name = request.name
        workspace.modifiedBy = current_user.id
        db.commit()
        db.refresh(workspace)
        log_event(logger, "Workspace renamed", workspaceId=workspace.id, updatedBy=str(current_user.id))
    return workspace


def delete_workspace_handler(db: Session, workspace_id: uuid.UUID, current_user) -> dict:
    """Delete a workspace and everything that belongs to it.

    Cascade design (the DB FKs only cover part of this — see each step):
      1. Documents in the workspace are deleted EXPLICITLY: the
         documents.workspace_id FK is SET NULL, so a plain workspace delete
         would leave them as org-wide orphans — scope leakage (they would
         become visible to every global conversation). Each version's R2
         object is deleted best-effort first (mirroring
         delete_document_handler), in-flight multipart uploads are aborted,
         and the document row's DB cascades remove versions and vector
         chunks.
      2. Chat conversations of the workspace cascade in the DB
         (chat_conversations.workspace_id → CASCADE), and their messages
         cascade from the conversation (chat_messages.conversation_id →
         CASCADE). Counted here for the audit log only.
      3. Workspace members cascade in the DB (workspace_members → CASCADE).
    """
    workspace = get_workspace_or_404(db, workspace_id)
    assert_workspace_access(db, workspace, current_user)
    assert_workspace_admin(db, workspace, current_user)

    from database.models.document import Document
    from database.models.document_version import DocumentVersion
    from database.models.chat import ChatConversation
    from utils.object_storage import abort_upload, delete_object

    counts = {"documents": 0, "conversations": 0, "storage_objects": 0}
    storage_failures = 0

    documents = db.scalars(
        select(Document).where(Document.workspaceId == workspace.id)
    ).all()
    for document in documents:
        versions = db.scalars(
            select(DocumentVersion).where(DocumentVersion.documentId == document.id)
        ).all()
        for version in versions:
            # Abort in-flight multipart uploads first so storage never
            # accumulates orphaned partial objects.
            if version.uploadId and version.objectKey:
                try:
                    abort_upload(version.objectKey, version.uploadId)
                except Exception:
                    logger.warning(
                        "Failed to abort in-flight upload %s during workspace deletion; continuing",
                        version.versionId,
                    )
            if version.objectKey:
                try:
                    delete_object(version.objectKey)
                    counts["storage_objects"] += 1
                except Exception:
                    storage_failures += 1
                    logger.warning(
                        "Failed to delete storage object %s during workspace deletion; "
                        "continuing with database removal",
                        version.objectKey,
                    )
        # DB cascades: document_versions → document_chunks.
        db.delete(document)
        counts["documents"] += 1

    # Conversations (and, via the DB cascade, their messages) are removed by
    # the FK when the workspace row goes; count them for the audit record.
    counts["conversations"] = db.scalar(
        select(func.count()).select_from(ChatConversation).where(
            ChatConversation.workspace_id == workspace.id
        )
    ) or 0

    # DB cascades: workspace_members, chat_conversations.
    db.delete(workspace)
    db.commit()
    log_event(
        logger,
        "Workspace deleted",
        workspaceId=workspace_id,
        deletedBy=str(current_user.id),
        documents=counts["documents"],
        conversations=counts["conversations"],
        storage_objects=counts["storage_objects"],
        storage_failures=storage_failures,
    )
    message = (
        "Workspace deleted successfully"
        f" ({counts['documents']} document(s), {counts['conversations']} conversation(s))"
    )
    if storage_failures:
        message += f"; {storage_failures} storage object(s) could not be deleted"
    return {"message": message}


def get_workspace_members_handler(db: Session, workspace_id: uuid.UUID, current_user) -> dict:
    workspace = get_workspace_or_404(db, workspace_id)
    assert_workspace_access(db, workspace, current_user)

    member_rows = db.execute(
        select(User, WorkspaceMember)
        .join(WorkspaceMember, WorkspaceMember.userId == User.id)
        .where(WorkspaceMember.workspaceId == workspace.id)
        .order_by(WorkspaceMember.createdAt.asc())
    ).all()

    members = [
        {
            "id": user.id,
            "name": user.name,
            "email": user.email,
            "role": user.role.value,
            "isCreator": user.id == workspace.userId,
        }
        for user, _membership in member_rows
    ]
    return {"members": members, "total": len(members)}


def add_workspace_member_handler(db: Session, workspace_id: uuid.UUID, email: str, current_user) -> dict:
    workspace = get_workspace_or_404(db, workspace_id)
    assert_workspace_access(db, workspace, current_user)
    assert_workspace_admin(db, workspace, current_user)

    target = db.scalar(select(User).where(User.email == email))
    if target is None or target.organizationId != workspace.organizationId:
        raise NotFoundError(f"No user with email {email} in this organization")

    existing = db.scalar(
        select(WorkspaceMember).where(
            WorkspaceMember.workspaceId == workspace.id,
            WorkspaceMember.userId == target.id,
        )
    )
    conflict(existing is not None, f"{target.name} is already a member of this workspace", logger, email=email)

    db.add(WorkspaceMember(
        workspaceId=workspace.id,
        userId=target.id,
        createdBy=current_user.id,
        modifiedBy=current_user.id,
    ))
    db.commit()
    log_event(
        logger, "Workspace member added",
        workspaceId=workspace.id,
        userId=target.id,
        addedBy=str(current_user.id),
    )
    return {"message": f"{target.name} added to workspace", "userId": target.id}


def remove_workspace_member_handler(db: Session, workspace_id: uuid.UUID, member_user_id: uuid.UUID, current_user) -> dict:
    workspace = get_workspace_or_404(db, workspace_id)
    assert_workspace_access(db, workspace, current_user)
    assert_workspace_admin(db, workspace, current_user)

    if member_user_id == workspace.userId:
        raise ForbiddenError("The workspace creator cannot be removed")

    membership = db.scalar(
        select(WorkspaceMember).where(
            WorkspaceMember.workspaceId == workspace.id,
            WorkspaceMember.userId == member_user_id,
        )
    )
    if membership is None:
        raise NotFoundError("User is not a member of this workspace")

    _abort_member_pending_uploads(db, workspace, member_user_id)

    db.delete(membership)
    db.commit()
    log_event(
        logger, "Workspace member removed",
        workspaceId=workspace.id,
        userId=member_user_id,
        removedBy=str(current_user.id),
    )
    return {"message": "Member removed from workspace"}


def _abort_member_pending_uploads(db: Session, workspace: Workspace, member_user_id: uuid.UUID) -> None:
    """Aborting in-flight uploads of a removed member prevents orphaned PENDING
    versions that no remaining member could ever complete."""
    from database.models.document_version import DocumentVersion, DocumentVersionStatus
    from utils.object_storage import abort_upload as abort_object_upload

    pending = db.scalars(
        select(DocumentVersion).where(
            DocumentVersion.workspaceId == workspace.id,
            DocumentVersion.createdBy == member_user_id,
            DocumentVersion.status == DocumentVersionStatus.PENDING,
        )
    ).all()

    for version in pending:
        if version.uploadId and version.objectKey:
            abort_object_upload(version.objectKey, version.uploadId)
        version.status = DocumentVersionStatus.ABORTED
        log_event(
            logger, "Removed member's pending upload aborted",
            versionId=version.versionId,
            workspaceId=workspace.id,
            userId=member_user_id,
        )
