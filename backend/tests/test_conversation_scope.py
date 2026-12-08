"""ConversationScope unit tests.

DB-free: scope resolution semantics against stub sessions. The real-Postgres
cross-workspace / revocation matrix lives in tests/test_workspace_scope_matrix.py
(RUN_DB_TESTS=1).
"""

from __future__ import annotations

import sys
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.exception_handler import ForbiddenError, NotFoundError  # noqa: E402
from services.conversation_scope import (  # noqa: E402
    SHARING_CLASS_USER,
    resolve_conversation_scope,
)

_NOW = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)


class _StubQuery:
    def __init__(self, row, rows=None):
        self._row = row
        self._rows = rows if rows is not None else ([row] if row is not None else [])

    def filter(self, *a, **k):
        return self

    def first(self):
        return self._row

    def all(self):
        return self._rows


def _model_name(target) -> str:
    """Class name for both `db.query(Model)` and `db.query(Model.col)`
    (InstrumentedAttribute → parent mapper → entity)."""
    name = getattr(target, "__name__", None)
    if name:
        return name
    parent = getattr(target, "parent", None)
    entity = getattr(parent, "entity", None)
    return getattr(entity, "__name__", str(target))


class _StubDb:
    """Workspace → WorkspaceMember → Document scripted lookups.

    `is_member` drives both the membership `.first()` check and the
    membership-revision `.all()` rows (the revision query passes the
    createdAt COLUMN, which this stub intentionally cannot dispatch — the
    default branch returns empty rows, so revisions read "members:0").
    """

    def __init__(self, workspace=None, is_member=False, document_rows=None):
        self.workspace = workspace
        self.is_member = is_member
        self.document_rows = document_rows or []
        self.document_filter_seen = None

    def query(self, model, *a, **k):
        name = _model_name(model)
        if name == "Workspace":
            return _StubQuery(self.workspace)
        if name == "WorkspaceMember":
            member_row = SimpleNamespace(id=uuid.uuid4()) if self.is_member else None
            # `.first()` (membership check) sees the member row; `.all()`
            # (revision rows) sees a (createdAt,) tuple.
            return _StubQuery(member_row, rows=[(_NOW,)] if self.is_member else [])
        if name == "Document":
            db = self

            class _DocQuery:
                def filter(self, *args, **kwargs):
                    db.document_filter_seen = (args, kwargs)
                    return self

                def all(self):
                    return db.document_rows

            return _DocQuery()
        return _StubQuery(None)


def _user(org_id, role="participant", uid=None):
    return SimpleNamespace(
        id=uid or uuid.uuid4(), organizationId=org_id, role=role,
    )


def _workspace(org_id, creator_id, deleted=False):
    return SimpleNamespace(
        id=uuid.uuid4(), organizationId=org_id, userId=creator_id,
        is_deleted=deleted,
    )


class TestResolveConversationScope(unittest.TestCase):
    def setUp(self):
        self.org = uuid.uuid4()
        self.creator = _user(self.org, uid=uuid.uuid4())
        self.ws = _workspace(self.org, self.creator.id)

    def test_creator_gets_scope_with_membership_revision(self):
        db = _StubDb(workspace=self.ws)
        scope = resolve_conversation_scope(db, user=self.creator, workspace_id=self.ws.id)
        self.assertEqual(scope.organization_id, self.org)
        self.assertEqual(scope.user_id, self.creator.id)
        self.assertEqual(scope.workspace_id, self.ws.id)
        self.assertIsNone(scope.document_ids)
        self.assertEqual(scope.sharing_class, SHARING_CLASS_USER)
        self.assertFalse(scope.is_global)
        self.assertTrue(scope.membership_revision.startswith("members:"))

    def test_explicit_member_gets_scope(self):
        member = _user(self.org)
        db = _StubDb(workspace=self.ws, is_member=True)
        scope = resolve_conversation_scope(db, user=member, workspace_id=self.ws.id)
        self.assertEqual(scope.workspace_id, self.ws.id)

    def test_non_member_is_refused(self):
        outsider = _user(self.org)
        db = _StubDb(workspace=self.ws, is_member=False)
        with self.assertRaises(ForbiddenError):
            resolve_conversation_scope(db, user=outsider, workspace_id=self.ws.id)

    def test_other_org_workspace_uuid_is_not_found(self):
        # Knowing another org's workspace UUID must not broaden scope —
        # the workspace row's org is checked against the caller's org.
        caller = _user(uuid.uuid4())
        foreign_ws = _workspace(self.org, self.creator.id)
        db = _StubDb(workspace=foreign_ws)
        with self.assertRaises(NotFoundError):
            resolve_conversation_scope(db, user=caller, workspace_id=foreign_ws.id)

    def test_soft_deleted_workspace_is_not_found(self):
        # The SQL filter (is_deleted = FALSE) hides the row — the stub
        # represents that by returning no workspace at all.
        db = _StubDb(workspace=None)
        with self.assertRaises(NotFoundError):
            resolve_conversation_scope(
                db, user=self.creator, workspace_id=self.ws.id)

    def test_missing_workspace_is_not_found(self):
        db = _StubDb(workspace=None)
        with self.assertRaises(NotFoundError):
            resolve_conversation_scope(db, user=self.creator, workspace_id=uuid.uuid4())

    def test_org_moved_user_is_refused_even_while_member(self):
        """The revocation gate: a user moved to another organization loses
        workspace chat even if their membership row still exists."""
        db = _StubDb(workspace=self.ws, is_member=True)
        moved = _user(uuid.uuid4())
        with self.assertRaises(ForbiddenError):
            resolve_conversation_scope(
                db, user=moved, workspace_id=self.ws.id,
                organization_id=self.org,
            )

    def test_detached_user_is_refused(self):
        detached = _user(None)
        db = _StubDb(workspace=self.ws)
        with self.assertRaises(ForbiddenError):
            resolve_conversation_scope(db, user=detached, workspace_id=self.ws.id)

    def test_super_admin_is_refused_workspace_scope(self):
        admin = _user(self.org, role="super_admin")
        db = _StubDb(workspace=self.ws)
        with self.assertRaises(ForbiddenError):
            resolve_conversation_scope(db, user=admin, workspace_id=self.ws.id)

    def test_global_scope_resolves_without_workspace(self):
        user = _user(self.org)
        db = _StubDb(workspace=None)
        scope = resolve_conversation_scope(db, user=user, workspace_id=None)
        self.assertIsNone(scope.workspace_id)
        self.assertTrue(scope.is_global)
        self.assertEqual(scope.membership_revision, "global")


class TestDocumentVisibilityValidation(unittest.TestCase):
    """Explicit document selections are validated against the SAME scope
    retrieval uses — organization alone is not enough (the old check)."""

    def setUp(self):
        self.org = uuid.uuid4()
        self.other_org = uuid.uuid4()
        self.creator = _user(self.org, uid=uuid.uuid4())
        self.ws = _workspace(self.org, self.creator.id)

    def _db(self, document_ids):
        rows = [(doc_id,) for doc_id in document_ids]
        return _StubDb(workspace=self.ws, document_rows=rows)

    def test_workspace_scope_accepts_own_and_global_documents(self):
        own, glob = uuid.uuid4(), uuid.uuid4()
        db = self._db([own, glob])
        scope = resolve_conversation_scope(
            db, user=self.creator, workspace_id=self.ws.id,
            document_ids=[own, glob],
        )
        self.assertEqual(scope.document_ids, frozenset({own, glob}))

    def test_workspace_scope_rejects_other_workspace_document(self):
        own, other_ws_doc = uuid.uuid4(), uuid.uuid4()
        db = self._db([own])  # only `own` passes the visibility predicate
        with self.assertRaises(ForbiddenError):
            resolve_conversation_scope(
                db, user=self.creator, workspace_id=self.ws.id,
                document_ids=[own, other_ws_doc],
            )

    def test_workspace_scope_rejects_other_org_document(self):
        own, foreign = uuid.uuid4(), uuid.uuid4()
        db = self._db([own])
        with self.assertRaises(ForbiddenError):
            resolve_conversation_scope(
                db, user=self.creator, workspace_id=self.ws.id,
                document_ids=[own, foreign],
            )

    def test_global_scope_rejects_workspace_document(self):
        glob, ws_doc = uuid.uuid4(), uuid.uuid4()
        db = _StubDb(workspace=None, document_rows=[(glob,)])
        with self.assertRaises(ForbiddenError):
            resolve_conversation_scope(
                db, user=self.creator, workspace_id=None,
                document_ids=[glob, ws_doc],
            )

    def test_global_scope_accepts_org_global_document(self):
        glob = uuid.uuid4()
        db = _StubDb(workspace=None, document_rows=[(glob,)])
        scope = resolve_conversation_scope(
            db, user=self.creator, workspace_id=None, document_ids=[glob],
        )
        self.assertEqual(scope.document_ids, frozenset({glob}))

    def test_duplicate_document_ids_are_validated_once(self):
        own = uuid.uuid4()
        db = self._db([own])
        scope = resolve_conversation_scope(
            db, user=self.creator, workspace_id=self.ws.id,
            document_ids=[own, own],
        )
        self.assertEqual(scope.document_ids, frozenset({own}))


if __name__ == "__main__":
    unittest.main()
