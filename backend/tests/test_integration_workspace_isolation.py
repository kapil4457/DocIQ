"""REAL database-backed workspace isolation test (review ask #3).

Unlike the predicate-construction unit tests, this exercises the actual
Postgres query plan: seeds organizations/workspaces/documents, then proves
that a global conversation cannot resolve (or list versions of) a
workspace-scoped document, while the owning workspace can.

Chat conversation scope membership is covered by the DB-free tests in
tests/test_conversation_scope.py and the real-Postgres revocation matrix in
tests/test_workspace_scope_matrix.py.

Runs only when RUN_DB_TESTS=1 (CI sets it against a pgvector Postgres
service; local unit runs stay DB-free)."""
import os
import unittest

if os.getenv("RUN_DB_TESTS") != "1":
    raise unittest.SkipTest("RUN_DB_TESTS=1 required (Postgres integration mode)")

import uuid  # noqa: E402

from database.db_engine import init_db, SessionLocal  # noqa: E402
from database.models.base_model import Base  # noqa: E402
from database.models.organization import Organization  # noqa: E402
from database.models.user import User  # noqa: E402
from database.models.workspace import Workspace  # noqa: E402
from database.models.document import Document  # noqa: E402
from database.models.document_version import (  # noqa: E402
    DocumentVersion, DocumentVersionStatus, MediaType,
)
from services.version_diff.service import resolve_document, list_versions  # noqa: E402
from services.review_action_service import (  # noqa: E402
    list_review_actions_handler,
    update_review_action_handler,
)
from core.exception_handler import NotFoundError, ForbiddenError  # noqa: E402

init_db()


def _mk_user(db, org_id, role="participant") -> uuid.UUID:
    uid = uuid.uuid4()
    db.add(User(id=uid, name=f"u-{uid.hex[:6]}", email=f"{uid.hex[:10]}@test.local",
                password="x", organizationId=org_id, role=role,
                createdBy=uid, modifiedBy=uid))
    db.flush()  # explicit: no relationship() metadata → flush order matters
    return uid


def _mk_workspace(db, org_id, owner_id) -> uuid.UUID:
    wid = uuid.uuid4()
    db.add(Workspace(id=wid, name=f"ws-{wid.hex[:6]}", organizationId=org_id,
                     userId=owner_id, is_deleted=False, createdBy=owner_id, modifiedBy=owner_id))
    db.flush()
    return wid


def _mk_document(db, org_id, ws_id, owner_id, name) -> uuid.UUID:
    from database.models.document import Scope
    did = uuid.uuid4()
    db.add(Document(id=did, document_name=name, organizationId=org_id,
                    workspaceId=ws_id, scope=Scope.GLOBAL if ws_id is None else Scope.WORKSPACE,
                    createdBy=owner_id, modifiedBy=owner_id))
    db.flush()
    return did


def _mk_version(db, doc_id, status=DocumentVersionStatus.AVAILABLE, owner=None) -> uuid.UUID:
    vid = uuid.uuid4()
    owner = owner or uuid.uuid4()
    db.add(DocumentVersion(versionId=vid, documentId=doc_id, status=status,
                           mediaType=MediaType.TXT, retry_count=0,
                           createdBy=owner, modifiedBy=owner))
    db.flush()
    return vid


class WorkspaceIsolationIntegration(unittest.TestCase):
    def setUp(self):
        self.db = SessionLocal()
        # fresh org per test → no cross-test pollution
        self.org_a = uuid.uuid4()
        self.org_b = uuid.uuid4()
        for org in (self.org_a, self.org_b):
            self.db.add(Organization(id=org, name=f"org-{org.hex[:6]}", supportEmail="test@local",
                                     createdBy=uuid.uuid4(), modifiedBy=uuid.uuid4()))
        self.user_a = _mk_user(self.db, self.org_a)
        self.user_b = _mk_user(self.db, self.org_b)
        self.ws_a = _mk_workspace(self.db, self.org_a, self.user_a)
        # A workspace-scoped document in org A / ws A
        self.doc_a = _mk_document(self.db, self.org_a, self.ws_a, self.user_a,
                                  "ws-only-doc.txt")
        self.ver_a = _mk_version(self.db, self.doc_a, owner=self.user_a)
        # An org-global document in org A
        self.doc_global = _mk_document(self.db, self.org_a, None, self.user_a,
                                       "global-doc.txt")
        self.ver_global = _mk_version(self.db, self.doc_global, owner=self.user_a)
        # An org-global doc in org B (cross-org probe)
        self.doc_b = _mk_document(self.db, self.org_b, None, self.user_b,
                                  "other-org-doc.txt")
        self.ver_b = _mk_version(self.db, self.doc_b, owner=self.user_b)
        # A workspace-scoped doc in org B (cross-org workspace probe)
        self.ws_b = _mk_workspace(self.db, self.org_b, self.user_b)
        self.doc_b_ws = _mk_document(self.db, self.org_b, self.ws_b, self.user_b,
                                     "other-org-ws-doc.txt")
        self.ver_b_ws = _mk_version(self.db, self.doc_b_ws, owner=self.user_b)
        self.db.commit()

    def tearDown(self):
        self.db.rollback()
        self.db.close()

    def test_global_conversation_cannot_resolve_workspace_document(self):
        with self.assertRaises(NotFoundError):
            resolve_document(self.db, self.org_a, "ws-only-doc.txt", workspace_id=None)

    def test_owning_workspace_resolves_it(self):
        doc = resolve_document(self.db, self.org_a, "ws-only-doc.txt",
                               workspace_id=self.ws_a)
        self.assertEqual(doc.id, self.doc_a)
        self.assertEqual(len(list_versions(self.db, doc)), 1)

    def test_other_workspace_in_same_org_cannot_resolve_it(self):
        ws_other = _mk_workspace(self.db, self.org_a, self.user_a)
        self.db.commit()
        with self.assertRaises(NotFoundError):
            resolve_document(self.db, self.org_a, "ws-only-doc.txt",
                             workspace_id=ws_other)

    def test_global_conversation_resolves_org_global_document(self):
        doc = resolve_document(self.db, self.org_a, "global-doc.txt", workspace_id=None)
        self.assertEqual(doc.id, self.doc_global)

    def test_cross_org_is_untouchable(self):
        with self.assertRaises(NotFoundError):
            resolve_document(self.db, self.org_a, "other-org-doc.txt", workspace_id=None)
        with self.assertRaises(NotFoundError):
            resolve_document(self.db, self.org_b, "ws-only-doc.txt", workspace_id=self.ws_a)

    def test_cross_org_workspace_uuid_is_untouchable(self):
        # Knowing the other org's workspace UUID must not broaden scope.
        with self.assertRaises(NotFoundError):
            resolve_document(self.db, self.org_a, "other-org-ws-doc.txt",
                             workspace_id=self.ws_b)

    def test_document_ids_filter_is_enforced_against_real_rows(self):
        with self.assertRaises(NotFoundError):
            resolve_document(self.db, self.org_a, "global-doc.txt",
                             workspace_id=None, document_ids=[uuid.uuid4()])
        doc = resolve_document(self.db, self.org_a, "global-doc.txt",
                               workspace_id=None, document_ids=[self.doc_global])
        self.assertEqual(doc.id, self.doc_global)

    def _mk_review_action(self, doc_id):
        from database.models.review_action import DocumentReviewAction
        rid = uuid.uuid4()
        self.db.add(DocumentReviewAction(
            id=rid, document_id=doc_id, version_id=self.ver_a,
            organization_id=self.org_a, action_type="vision_review",
            reason="test finding", status="pending",
        ))
        self.db.commit()
        return rid

    def _mk_member(self, org_id, ws_id, role="participant"):
        uid = _mk_user(self.db, org_id, role=role)
        from database.models.workspace import WorkspaceMember
        self.db.add(WorkspaceMember(workspaceId=ws_id, userId=uid,
                                    createdBy=uid, modifiedBy=uid))
        self.db.commit()
        return uid

    def _fake_user(self, uid, role, org_id):
        return type("U", (), {"id": uid, "role": role, "organizationId": org_id})()

    def test_review_actions_workspace_isolation(self):
        rid = self._mk_review_action(self.doc_a)  # doc lives in ws A

        # A PARTICIPANT WHO IS A MEMBER of ws A can list.
        member = self._mk_member(self.org_a, self.ws_a)
        res = list_review_actions_handler(
            self.db, self.doc_a, self._fake_user(member, "participant", self.org_a))
        self.assertEqual(res["pending_count"], 1)

        # A participant in ANOTHER workspace (same org) is blocked — the exact
        # leak the review flagged (findings by document id).
        outsider = _mk_user(self.db, self.org_a)
        self.db.commit()
        with self.assertRaises(ForbiddenError):
            list_review_actions_handler(
                self.db, self.doc_a, self._fake_user(outsider, "participant", self.org_a))

        # Org admins always have full org access.
        admin = self._mk_member(self.org_a, self.ws_a, role="org_admin")
        res = list_review_actions_handler(
            self.db, self.doc_a, self._fake_user(admin, "org_admin", self.org_a))
        self.assertEqual(res["pending_count"], 1)

        # Resolve is admin-only even for members.
        with self.assertRaises(ForbiddenError):
            update_review_action_handler(
                self.db, self.doc_a, rid,
                self._fake_user(member, "participant", self.org_a), "resolved")

    def test_sql_tool_transaction_is_actually_read_only(self):
        # Regression (review round 3, empirical): SET LOCAL
        # default_transaction_read_only does NOT flip the current
        # transaction's mode (CREATE TABLE succeeded under it) — only the
        # transaction-scoped GUC `transaction_read_only` does. This pins the
        # enforcement at the database level. The write attempt runs inside a
        # SAVEPOINT so its failure doesn't abort the surrounding transaction
        # (a failed statement poisons the rest of the transaction otherwise).
        from sqlalchemy import text as sql_text

        from database.db_engine import engine  # backend engine (same database)

        with engine.begin() as connection:
            connection.execute(sql_text("CREATE TEMP VIEW _ro_probe AS SELECT 1 AS x"))
            connection.execute(sql_text("SET LOCAL statement_timeout = 5000"))
            connection.execute(sql_text("SET LOCAL transaction_read_only = on"))
            mode = connection.execute(sql_text("SHOW transaction_read_only")).scalar()
            self.assertEqual(mode, "on")

            write_failed = False
            sp = connection.begin_nested()
            try:
                connection.execute(sql_text("CREATE TEMP TABLE _ro_probe_write (a int)"))
                sp.commit()
            except Exception:
                sp.rollback()
                write_failed = True
            self.assertTrue(write_failed, "writes must be rejected in the read-only transaction")

            # reads still work after the rejected write
            row = connection.execute(sql_text("SELECT x FROM _ro_probe")).scalar()
            self.assertEqual(row, 1)


if __name__ == "__main__":
    unittest.main()
