"""ConversationScope — the single server-resolved tenancy contract for chat.

The scope is an IMMUTABLE value resolved by code from server-side rows —
never from model text or client claims — and is enforced at conversation
creation and on every turn.

Explicit NULL-workspace policy (one choice, implemented everywhere):
    workspace_id = NULL  →  ORG-GLOBAL DOCUMENTS ONLY
                             (documents with workspaceId IS NULL)
    workspace_id = W     →  workspace W's documents PLUS org-global documents

This matches the documented contract of `sql_tool` scoped views, version-diff
`resolve_document` and the semantic-cache watermark; `retrieval.search` was
the lone divergent path (a bare TRUE for NULL disabled workspace filtering
entirely) and now implements the same predicate.

Membership revalidation: every turn re-resolves this object, so a removed
workspace member or an org-moved user loses access on their next message —
including cached answers, which are additionally keyed per user.

`sharing_class` records how answers produced under this scope may be shared.
The current policy is conservative: "user" (per-user cache keys only); a
workspace-shared class can arrive with a future cache-key redesign.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from sqlalchemy.orm import Session

from core.exception_handler import ForbiddenError, NotFoundError

logger = logging.getLogger("app.services.conversation_scope")

# Cache sharing policy until an evidence-aware sharing-class redesign.
# "user" = answers may only replay to the user who produced them; see
# services/ai/rag/semantic_cache.py.
SHARING_CLASS_USER = "user"


@dataclass(frozen=True)
class ConversationScope:
    """Immutable tenancy context for one conversation/turn.

    Resolved exclusively by `resolve_conversation_scope` from database state.
    """

    organization_id: uuid.UUID
    user_id: uuid.UUID
    # NULL = org-global documents only (see module docstring).
    workspace_id: uuid.UUID | None
    # frozenset when the turn restricted retrieval to explicit documents,
    # None = "all documents visible to the scope".
    document_ids: frozenset[uuid.UUID] | None
    # Fingerprint of the workspace membership state at resolution time.
    # Changes when members are added/removed so derived state (cache entries,
    # warm caches) can be invalidated without wall-clock guessing.
    membership_revision: str
    # Current policy: always SHARING_CLASS_USER (see module docstring).
    sharing_class: str

    @property
    def is_global(self) -> bool:
        return self.workspace_id is None


def _user_role_value(user) -> str:
    role = getattr(user, "role", None)
    return getattr(role, "value", role) or ""


def resolve_conversation_scope(
    db: Session,
    *,
    user,
    workspace_id: uuid.UUID | None,
    document_ids: list[uuid.UUID] | None = None,
    organization_id: uuid.UUID | None = None,
) -> ConversationScope:
    """Resolve and authorize the conversation scope for one caller.

    Raises:
      * NotFoundError  — workspace missing/soft-deleted, or not in the org.
      * ForbiddenError — caller is not an org member of `organization_id`,
                         not the workspace creator and not an explicit
                         workspace member, or a requested document is not
                         visible under the scope.

    `organization_id` defaults to the caller's current organization. Chat
    turns pass the CONVERSATION's organization so an org-moved user is
    detected (their current org no longer matches the conversation's).
    """
    from database.models.workspace import Workspace, WorkspaceMember
    from database.models.user import UserRole

    effective_org = organization_id if organization_id is not None else user.organizationId

    # Organization membership revalidation (org moves, detached accounts).
    if (
        user.organizationId is None
        or effective_org is None
        or str(user.organizationId) != str(effective_org)
    ):
        raise ForbiddenError("You do not have access to this organization")

    if _user_role_value(user) == UserRole.SUPER_ADMIN.value:
        # assert_workspace_access semantics: platform super admins never get
        # workspace-scoped chat (they are not organization members).
        raise ForbiddenError("Super admins do not have access to workspaces")

    if workspace_id is None:
        scope = ConversationScope(
            organization_id=effective_org,
            user_id=user.id,
            workspace_id=None,
            document_ids=frozenset(document_ids) if document_ids else None,
            membership_revision="global",
            sharing_class=SHARING_CLASS_USER,
        )
        _validate_documents(db, scope, document_ids)
        return scope

    # Workspace existence + org + soft-delete state (deleted 404s like
    # missing, exactly like every other workspace fetch path).
    workspace = db.query(Workspace).filter(
        Workspace.id == workspace_id,
        Workspace.is_deleted == False,  # noqa: E712
    ).first()
    if workspace is None or str(workspace.organizationId) != str(effective_org):
        raise NotFoundError("Workspace not found in your organization")

    # assert_workspace_access semantics: the creator or an explicit member.
    is_creator = workspace.userId is not None and str(workspace.userId) == str(user.id)
    is_member = False
    if not is_creator:
        is_member = db.query(WorkspaceMember).filter(
            WorkspaceMember.workspaceId == workspace_id,
            WorkspaceMember.userId == user.id,
        ).first() is not None
    if not is_creator and not is_member:
        raise ForbiddenError("You do not have access to this workspace")

    revision = _membership_revision(db, workspace_id)
    scope = ConversationScope(
        organization_id=effective_org,
        user_id=user.id,
        workspace_id=workspace_id,
        document_ids=frozenset(document_ids) if document_ids else None,
        membership_revision=revision,
        sharing_class=SHARING_CLASS_USER,
    )
    _validate_documents(db, scope, document_ids)
    return scope


def _membership_revision(db: Session, workspace_id: uuid.UUID) -> str:
    """Deterministic fingerprint of the membership rows (count + newest)."""
    from database.models.workspace import WorkspaceMember

    rows = db.query(WorkspaceMember.createdAt).filter(
        WorkspaceMember.workspaceId == workspace_id
    ).all()
    count = len(rows)
    latest = max(
        (row[0] for row in rows if row[0] is not None),
        default=None,
    )
    stamp = latest.isoformat() if latest is not None else "none"
    return f"members:{count}:latest:{stamp}"


def _validate_documents(
    db: Session, scope: ConversationScope, document_ids: list[uuid.UUID] | None
) -> None:
    """Every explicitly selected document must be visible under the scope.

    The OLD check (chat_service) validated organization only, so a workspace
    conversation could be pointed at any org document — including other
    workspaces' — broadening retrieval scope (tenant scope must never be
    broadened by client-supplied IDs). The predicate here is the SAME
    visibility rule retrieval, version diff and the SQL tool apply:
    workspace docs + org-global for workspace scopes; org-global only for
    global scopes.
    """
    if not document_ids:
        return
    from database.models.document import Document
    from sqlalchemy import or_

    unique_ids = list(dict.fromkeys(document_ids))
    visibility = Document.workspaceId.is_(None)
    if scope.workspace_id is not None:
        visibility = or_(
            Document.workspaceId.is_(None),
            Document.workspaceId == scope.workspace_id,
        )
    rows = db.query(Document.id).filter(
        Document.id.in_(unique_ids),
        Document.organizationId == scope.organization_id,
        visibility,
    ).all()
    visible = {str(row[0]) for row in rows}
    if len(visible) != len({str(d) for d in unique_ids}):
        raise ForbiddenError(
            "One or more documents are outside your conversation's scope"
        )


def turn_scope_from_conversation(db: Session, *, conversation, user,
                                 document_ids: list[uuid.UUID] | None = None,
                                 ) -> ConversationScope:
    """Per-turn revalidation for an existing conversation (chat service).

    The conversation's OWN organization/workspace are the scope; the caller
    must currently be a member of that organization (org moves revoke chat),
    and — for workspace conversations — the workspace must still exist, be
    non-deleted, and the caller must still be a member (revocation is
    revalidated every turn, not just at creation).
    """
    return resolve_conversation_scope(
        db,
        user=user,
        workspace_id=conversation.workspace_id,
        document_ids=document_ids,
        organization_id=conversation.organization_id,
    )
