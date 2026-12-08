"""Workspace scope matrix — real-Postgres authorization tests.

The full cross-tenant matrix this suite pins:
  * two orgs × two workspaces × owner/member/nonmember/global documents —
    no UUID guessing can retrieve data;
  * removed members and org-moved users lose access on the NEXT turn, and
    cached answers cannot restore it (scope revalidation precedes every
    cache probe, and cache rows are additionally per-user);
  * the NULL-workspace retrieval policy is org-global documents ONLY —
    the same visibility rule everywhere.

Runs only when RUN_DB_TESTS=1 (CI runs it against a pgvector Postgres;
local unit runs stay DB-free — see tests/test_conversation_scope.py for
the DB-free half).
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if os.getenv("RUN_DB_TESTS") != "1":
    raise unittest.SkipTest("RUN_DB_TESTS=1 required (Postgres integration mode)")

import uuid  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.exception_handler import ForbiddenError, NotFoundError  # noqa: E402
from database.db_engine import init_db, SessionLocal  # noqa: E402
from database.models.document import Document, Scope  # noqa: E402
from database.models.document_version import (  # noqa: E402
    DocumentVersion, DocumentVersionStatus, MediaType,
)
from database.models.organization import Organization  # noqa: E402
from database.models.user import User  # noqa: E402
from database.models.workspace import Workspace, WorkspaceMember  # noqa: E402
from services.ai.rag import semantic_cache  # noqa: E402
from services.ai.rag.retrieval import RetrievalService  # noqa: E402
from services.chat_service import (  # noqa: E402
    create_conversation_handler,
    send_message_handler,
)
from services.conversation_scope import resolve_conversation_scope  # noqa: E402

init_db()


def _mk_user(db, org_id, name, role="participant") -> uuid.UUID:
    uid = uuid.uuid4()
    db.add(User(id=uid, name=name, email=f"{uid.hex[:10]}@test.local",
                password="x", organizationId=org_id, role=role,
                createdBy=uid, modifiedBy=uid))
    db.flush()
    return uid


def _mk_workspace(db, org_id, owner_id, name) -> uuid.UUID:
    wid = uuid.uuid4()
    db.add(Workspace(id=wid, name=name, organizationId=org_id, userId=owner_id,
                     is_deleted=False, createdBy=owner_id, modifiedBy=owner_id))
    db.flush()
    db.add(WorkspaceMember(workspaceId=wid, userId=owner_id,
                           createdBy=owner_id, modifiedBy=owner_id))
    db.flush()
    return wid


def _add_member(db, ws_id, user_id) -> None:
    db.add(WorkspaceMember(workspaceId=ws_id, userId=user_id,
                           createdBy=user_id, modifiedBy=user_id))
    db.flush()


def _mk_document(db, org_id, ws_id, owner_id, name) -> uuid.UUID:
    did = uuid.uuid4()
    db.add(Document(id=did, document_name=name, organizationId=org_id,
                    workspaceId=ws_id,
                    scope=Scope.GLOBAL if ws_id is None else Scope.WORKSPACE,
                    createdBy=owner_id, modifiedBy=owner_id))
    db.flush()
    db.add(DocumentVersion(versionId=uuid.uuid4(), documentId=did,
                           status=DocumentVersionStatus.AVAILABLE,
                           mediaType=MediaType.TXT, retry_count=0,
                           workspaceId=ws_id,
                           createdBy=owner_id, modifiedBy=owner_id))
    db.flush()
    return did


def _user_row(db, uid) -> User:
    return db.get(User, uid)


class WorkspaceScopeMatrix(unittest.TestCase):
    """Two orgs (A, B) × workspaces (A1, A2 in A; B1 in B), with an owner,
    an explicit member, and a same-org non-member, plus org-global and
    workspace-scoped documents on both sides."""

    def setUp(self):
        self.db = SessionLocal()
        # --- org A (two workspaces) ---
        self.org_a = uuid.uuid4()
        self.org_b = uuid.uuid4()
        for org, label in ((self.org_a, "A"), (self.org_b, "B")):
            row = Organization(id=org, name=f"org-{label}-{org.hex[:6]}",
                               supportEmail="test@local")
            row.createdBy = org
            row.modifiedBy = org
            self.db.add(row)
        self.db.flush()

        self.owner_a = _mk_user(self.db, self.org_a, "Owner A", role="org_admin")
        self.member_a = _mk_user(self.db, self.org_a, "Member A")
        self.outsider_a = _mk_user(self.db, self.org_a, "Outsider A")
        self.owner_b = _mk_user(self.db, self.org_b, "Owner B")

        self.ws_a1 = _mk_workspace(self.db, self.org_a, self.owner_a, "A1")
        self.ws_a2 = _mk_workspace(self.db, self.org_a, self.owner_a, "A2")
        self.ws_b1 = _mk_workspace(self.db, self.org_b, self.owner_b, "B1")
        _add_member(self.db, self.ws_a1, self.member_a)

        self.doc_a1 = _mk_document(self.db, self.org_a, self.ws_a1,
                                    self.owner_a, "a1-doc.txt")
        self.doc_a2 = _mk_document(self.db, self.org_a, self.ws_a2,
                                   self.owner_a, "a2-doc.txt")
        self.doc_a_global = _mk_document(self.db, self.org_a, None,
                                          self.owner_a, "a-global-doc.txt")
        self.doc_b1 = _mk_document(self.db, self.org_b, self.ws_b1,
                                    self.owner_b, "b1-doc.txt")
        self.doc_b_global = _mk_document(self.db, self.org_b, None,
                                          self.owner_b, "b-global-doc.txt")
        self.db.commit()

    def tearDown(self):
        self.db.rollback()
        self.db.close()

    def _resolve(self, user_row, ws_id, document_ids=None):
        return resolve_conversation_scope(
            self.db, user=user_row, workspace_id=ws_id,
            document_ids=document_ids,
        )

    # -- the matrix -------------------------------------------------------------

    def test_creator_and_member_pass(self):
        scope = self._resolve(_user_row(self.db, self.owner_a), self.ws_a1)
        self.assertEqual(scope.workspace_id, self.ws_a1)
        scope = self._resolve(_user_row(self.db, self.member_a), self.ws_a1)
        self.assertEqual(scope.workspace_id, self.ws_a1)

    def test_same_org_non_member_is_refused(self):
        with self.assertRaises(ForbiddenError):
            self._resolve(_user_row(self.db, self.outsider_a), self.ws_a1)

    def test_member_of_one_workspace_is_refused_in_the_other(self):
        with self.assertRaises(ForbiddenError):
            self._resolve(_user_row(self.db, self.member_a), self.ws_a2)

    def test_cross_org_workspace_uuid_cannot_be_targeted(self):
        """No UUID guessing: org A members cannot reach org B's workspace,
        and org B cannot reach org A's — the workspace row's organization is
        checked, not just its existence."""
        for user, ws in (
            (_user_row(self.db, self.member_a), self.ws_b1),
            (_user_row(self.db, self.outsider_a), self.ws_b1),
            (_user_row(self.db, self.owner_b), self.ws_a1),
        ):
            with self.assertRaises(NotFoundError):
                self._resolve(user, ws)

    def test_document_selection_follows_the_same_scope(self):
        member = _user_row(self.db, self.member_a)
        # Own workspace + org-global documents are selectable.
        scope = self._resolve(member, self.ws_a1,
                              [self.doc_a1, self.doc_a_global])
        self.assertEqual(scope.document_ids,
                         frozenset({self.doc_a1, self.doc_a_global}))
        # Another workspace's document is not.
        with self.assertRaises(ForbiddenError):
            self._resolve(member, self.ws_a1, [self.doc_a2])
        # Another ORG's document is not (even its global one).
        with self.assertRaises(ForbiddenError):
            self._resolve(member, self.ws_a1, [self.doc_b_global])
        # A GLOBAL conversation cannot select a workspace document.
        with self.assertRaises(ForbiddenError):
            self._resolve(member, None, [self.doc_a1])

    def test_global_conversation_scope_lists_org_global_documents_only(self):
        """The NULL-workspace policy through the real retrieval SQL (the
        same CTE search/list use): NULL workspace = org-global documents
        ONLY, not 'every workspace in the org'."""
        service = RetrievalService(SessionLocal)
        global_names = {
            d["document_name"]
            for d in service.list_available_documents(
                organization_id=self.org_a, workspace_id=None)
        }
        self.assertEqual(global_names, {"a-global-doc.txt"})

        workspace_names = {
            d["document_name"]
            for d in service.list_available_documents(
                organization_id=self.org_a, workspace_id=self.ws_a1)
        }
        self.assertEqual(workspace_names, {"a1-doc.txt", "a-global-doc.txt"})

    # -- revocation on the next turn --------------------------------------------

    def _conversation_for(self, uid, ws_id):
        payload = SimpleNamespace(workspaceId=ws_id, title="matrix")
        user = _user_row(self.db, uid)
        return create_conversation_handler(self.db, user, payload)

    def test_removed_member_loses_access_on_next_turn(self):
        conversation = self._conversation_for(self.member_a, self.ws_a1)

        # Membership revoked (the production removal path deletes the row).
        self.db.query(WorkspaceMember).filter(
            WorkspaceMember.workspaceId == self.ws_a1,
            WorkspaceMember.userId == self.member_a,
        ).delete()
        self.db.commit()

        user = _user_row(self.db, self.member_a)
        with patch("services.chat_service.RagOrchestrator") as orchestrator:
            with self.assertRaises(ForbiddenError):
                send_message_handler(
                    self.db, conversation.id, user,
                    "what is the notice period?", None,
                )
            # The turn never reaches the orchestrator — so no cache probe,
            # no retrieval: a cached answer cannot restore revoked access.
            orchestrator.assert_not_called()

    def test_org_moved_user_loses_access_on_next_turn(self):
        conversation = self._conversation_for(self.member_a, self.ws_a1)

        moved = _user_row(self.db, self.member_a)
        moved.organizationId = self.org_b
        self.db.commit()

        with patch("services.chat_service.RagOrchestrator") as orchestrator:
            with self.assertRaises(ForbiddenError):
                send_message_handler(
                    self.db, conversation.id, moved,
                    "what is the notice period?", None,
                )
            orchestrator.assert_not_called()

    def test_soft_deleted_workspace_loses_access_on_next_turn(self):
        conversation = self._conversation_for(self.member_a, self.ws_a1)

        workspace = self.db.get(Workspace, self.ws_a1)
        workspace.is_deleted = True
        self.db.commit()

        user = _user_row(self.db, self.member_a)
        with patch("services.chat_service.RagOrchestrator") as orchestrator:
            with self.assertRaises(NotFoundError):
                send_message_handler(
                    self.db, conversation.id, user,
                    "what is the notice period?", None,
                )
            orchestrator.assert_not_called()

    def test_cache_answers_never_cross_users_in_the_same_workspace(self):
        """Cache containment through the real pgvector store: even two
        members of the SAME workspace never replay each other's answers."""
        from database.models.semantic_cache import SEMANTIC_CACHE_DIMENSION

        vector = [0.5] + [0.0] * (SEMANTIC_CACHE_DIMENSION - 1)
        payload = {
            "content": "grounded answer", "citations": [], "sources": [],
            "grounded": True, "status": "complete",
        }
        entry = semantic_cache.store(
            self.db,
            organization_id=self.org_a, workspace_id=self.ws_a1,
            user_id=self.member_a, query="What is the notice period?",
            query_embedding=vector, payload=payload,
        )
        self.assertIsNotNone(entry)

        # The author still hits their own row…
        hit, _ = semantic_cache.lookup(
            self.db, organization_id=self.org_a, workspace_id=self.ws_a1,
            user_id=self.member_a, query="What is the notice period?",
            query_embedding=vector,
        )
        self.assertIsNotNone(hit)
        # …a second member of the same workspace does not.
        other_member = _mk_user(self.db, self.org_a, "Member Two")
        _add_member(self.db, self.ws_a1, other_member)
        self.db.commit()
        hit, _ = semantic_cache.lookup(
            self.db, organization_id=self.org_a, workspace_id=self.ws_a1,
            user_id=other_member, query="What is the notice period?",
            query_embedding=vector,
        )
        self.assertIsNone(hit)


if __name__ == "__main__":
    unittest.main()
