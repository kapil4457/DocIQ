"""Service-layer tests for the version-diff tool (review fixes #1 and #4).

DB-free: a fake query records the filter clauses so the WORKSPACE VISIBILITY
predicates can be asserted exactly. These assertions cover predicate
CONSTRUCTION, not SQL evaluation — real-row semantics are proven by
tests/test_integration_workspace_isolation.py.

Global conversations are org-global-only here, matching version_diff's
documented contract. retrieval.py's NULL-workspace behavior is the F2
divergence, not the contract this service mirrors.
"""
import unittest
from types import SimpleNamespace

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.version_diff.service import resolve_document, resolve_versions
from core.exception_handler import NotFoundError

ORG = "org-1"
WS = "ws-1"


class FakeQuery:
    """Chained fake query: records filter clauses into a shared sink; returns
    the seeded docs regardless (predicate CORRECTNESS is asserted on the
    clause strings, not on evaluation)."""

    def __init__(self, docs, sink):
        self._docs = docs
        self._sink = sink

    def filter(self, *clauses):
        self._sink.extend(clauses)
        return self

    def first(self):
        return self._docs[0] if self._docs else None

    def all(self):
        return self._docs

    def limit(self, n):
        return self


class FakeDB:
    def __init__(self, docs=None):
        self._docs = docs or []
        self.clauses: list = []

    def query(self, model):
        return FakeQuery(self._docs, self.clauses)


class TestWorkspaceVisibility(unittest.TestCase):
    def test_global_conversation_sees_org_global_only(self):
        db = FakeDB([SimpleNamespace(id="d-1", documentName="Agreement", workspaceId=WS)])
        doc = resolve_document(db, ORG, "Agreement", workspace_id=None)
        self.assertEqual(doc.id, "d-1")
        workspace_clauses = {str(c) for c in db.clauses if "workspaceId" in str(c)}
        # resolve_document may probe by id before by name — every workspace
        # predicate it builds must be the global (IS NULL-only) form.
        for clause in workspace_clauses:
            self.assertIn("IS NULL", clause)

    def test_workspace_conversation_sees_workspace_plus_global(self):
        db = FakeDB([SimpleNamespace(id="d-1", documentName="Agreement", workspaceId=WS)])
        doc = resolve_document(db, ORG, "Agreement", workspace_id=WS)
        self.assertEqual(doc.id, "d-1")
        workspace_clauses = {str(c) for c in db.clauses if "workspaceId" in str(c)}
        self.assertTrue(workspace_clauses, "a workspace predicate must be applied")
        for clause in workspace_clauses:
            self.assertIn("OR", clause)
            self.assertIn("IS NULL", clause)

    def test_document_ids_filter_applied_when_present(self):
        import uuid as _uuid
        doc_id = _uuid.uuid4()
        db = FakeDB([SimpleNamespace(id=str(doc_id), documentName="Agreement", workspaceId=WS)])
        doc = resolve_document(
            db, ORG, str(doc_id),
            workspace_id=WS, document_ids=[doc_id],
        )
        self.assertEqual(doc.id, str(doc_id))
        clauses = [str(c) for c in db.clauses]
        self.assertTrue(any("IN " in c for c in clauses), "document_ids restriction must be applied")


class TestVersionNumbers(unittest.TestCase):
    def _lv(self, n=3):
        # newest first; numbers 1..N chronologically (1 = oldest)
        return [
            {"version_id": f"v-uuid-{n - 1 - i}", "version_number": n - i, "created_at": None}
            for i in range(n)
        ]

    def _patch(self, lv):
        import services.version_diff.service as svc
        orig = svc.list_versions
        svc.list_versions = lambda db, doc: lv
        return orig

    def test_v_numbers_resolve_chronologically(self):
        import services.version_diff.service as svc
        orig = self._patch(self._lv(3))
        try:
            doc = SimpleNamespace(id="d-1")
            from_v, to_v = resolve_versions(FakeDB(), doc, "v1", "v3")
            self.assertEqual(from_v, "v-uuid-0")  # oldest = v1
            self.assertEqual(to_v, "v-uuid-2")    # newest = v3
            # bare numbers work too
            from_v2, to_v2 = resolve_versions(FakeDB(), doc, "1", "3")
            self.assertEqual((from_v2, to_v2), (from_v, to_v))
        finally:
            svc.list_versions = orig

    def test_out_of_range_version_number_errors_helpfully(self):
        import services.version_diff.service as svc
        orig = self._patch(self._lv(2))
        try:
            doc = SimpleNamespace(id="d-1")
            with self.assertRaises(NotFoundError) as ctx:
                resolve_versions(FakeDB(), doc, "v7", None)
            self.assertIn("2 available version", str(ctx.exception))
            self.assertIn("v1", str(ctx.exception))
            self.assertIn("v2", str(ctx.exception))
        finally:
            svc.list_versions = orig

    def test_default_from_is_previous(self):
        import services.version_diff.service as svc
        orig = self._patch(self._lv(3))
        try:
            doc = SimpleNamespace(id="d-1")
            from_v, to_v = resolve_versions(FakeDB(), doc, None, None)
            self.assertEqual(from_v, "v-uuid-1")  # second-newest
            self.assertEqual(to_v, "v-uuid-2")    # newest
        finally:
            svc.list_versions = orig


class TestDiffCacheVersioning(unittest.TestCase):
    """Cached rows are served only when they match the CURRENT contract and
    are not a degraded exact-only result."""

    def _cached(self, *, version, status):
        from services.version_diff.engine import DIFF_RESULT_VERSION

        return {
            "diff_version": DIFF_RESULT_VERSION if version else None,
            "semantic_status": status,
        }

    def test_current_complete_result_is_usable(self):
        from services.version_diff.service import _cache_entry_is_usable

        self.assertTrue(_cache_entry_is_usable(
            self._cached(version=True, status="complete"),
            semantic_requested=True,
        ))

    def test_legacy_unversioned_row_is_recomputed(self):
        from services.version_diff.service import _cache_entry_is_usable

        self.assertFalse(_cache_entry_is_usable(
            self._cached(version=False, status="complete"),
            semantic_requested=True,
        ))

    def test_degraded_row_is_never_served_to_an_embedding_caller(self):
        from services.version_diff.service import _cache_entry_is_usable

        self.assertFalse(_cache_entry_is_usable(
            self._cached(version=True, status="unavailable"),
            semantic_requested=True,
        ))

    def test_exact_only_result_is_complete_for_a_non_embedding_caller(self):
        from services.version_diff.service import _cache_entry_is_usable

        cached = self._cached(version=True, status="not_requested")
        self.assertTrue(_cache_entry_is_usable(cached, semantic_requested=False))
        self.assertFalse(_cache_entry_is_usable(cached, semantic_requested=True))


if __name__ == "__main__":
    unittest.main()
