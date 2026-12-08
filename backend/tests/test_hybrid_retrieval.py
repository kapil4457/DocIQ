"""Unit tests for the hybrid retrieval fusion (RRF) semantics."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai.rag.retrieval import RetrievalService, _RRF_K


def _row(chunk_id, content="text", extra=None):
    row = {
        "chunk_id": chunk_id, "document_id": "d1", "version_id": "v1",
        "content": content, "metadata_json": {"source_pages": [1]},
        "source_engine": "docling", "document_name": "Doc",
        "distance": 0.05, "text_score": 0.04,
    }
    if extra:
        row.update(extra)
    return row


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def mappings(self):
        return self

    def all(self):
        return self._rows


class FakeSession:
    """Scripted session: each execute() pops one (kind, rows) entry."""

    def __init__(self, script):
        self._script = script
        self.statements = []
        self.params = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, statement, params):
        self.statements.append(str(statement))
        self.params.append(params)
        if self._script:
            _, rows = self._script.pop(0)
            return FakeResult(rows)
        return FakeResult([])


def _squash(sql: str) -> str:
    """Collapse all whitespace so predicate assertions are layout-proof."""
    return " ".join(sql.split())


class TestHybridFusion(unittest.TestCase):
    def _service(self, vector_rows, keyword_rows):
        script = [
            ("vector", vector_rows),
            ("keyword", keyword_rows),
        ]
        session = FakeSession(script)
        def factory():
            return session
        return RetrievalService(factory), session

    def test_rrf_interleaves_both_rankings(self):
        # vector ranking: v1 > v2 ; keyword ranking: k1 > v1
        svc, _ = self._service(
            vector_rows=[_row("v1"), _row("v2")],
            keyword_rows=[_row("k1"), _row("v1")],
        )
        result = svc.search(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id=None,
            top_k=10, max_per_doc=2, max_distance=1.0,
            keyword_query="anything",
        )
        ids = [c.chunk_id for c in result.chunks]
        # v1 should rank above k1 (v1 has two contributions), and all three present
        self.assertEqual(set(ids), {"v1", "v2", "k1"})
        self.assertEqual(ids[0], "v1")

    def test_keyword_only_match_gets_neutral_distance_and_score(self):
        svc, _ = self._service(vector_rows=[], keyword_rows=[_row("k1")])
        result = svc.search(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id=None,
            top_k=10, max_per_doc=2, max_distance=0.5,
            keyword_query="anything",
        )
        self.assertEqual(len(result.chunks), 1)
        chunk = result.chunks[0]
        # A keyword-only hit must survive the vector max_distance gate.
        self.assertEqual(chunk.distance, 1.0)
        self.assertGreater(chunk.text_score, 0.0)

    def test_vector_max_distance_does_not_drop_keyword_hits(self):
        # keyword hit present while ALL vector rows exceed max_distance
        svc, _ = self._service(vector_rows=[], keyword_rows=[_row("k1"), _row("k2")])
        result = svc.search(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id=None,
            top_k=5, max_per_doc=2, max_distance=0.1,
            keyword_query="anything",
        )
        self.assertEqual({c.chunk_id for c in result.chunks}, {"k1", "k2"})

    def test_no_keyword_query_is_vector_only(self):
        svc, _ = self._service(vector_rows=[_row("v1")], keyword_rows=[])
        result = svc.search(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id=None,
            top_k=5, max_per_doc=2, max_distance=1.0,
        )
        self.assertEqual([c.chunk_id for c in result.chunks], ["v1"])
        self.assertIsNone(result.chunks[0].text_score)

    def test_rrf_constant_is_standard(self):
        self.assertEqual(_RRF_K, 60)

    def test_equal_fusion_scores_use_chunk_id_as_tiebreaker(self):
        svc, _ = self._service(
            vector_rows=[_row("z"), _row("a")],
            keyword_rows=[_row("a"), _row("z")],
        )

        result = svc.search(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id=None,
            top_k=10, max_per_doc=2, max_distance=1.0,
            keyword_query="anything",
        )

        self.assertEqual([chunk.chunk_id for chunk in result.chunks], ["a", "z"])

    def test_search_applies_org_scope_and_latest_version_sql(self):
        svc, session = self._service(vector_rows=[], keyword_rows=[])

        svc.search(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id=None,
            top_k=5, max_per_doc=2, max_distance=1.0,
        )

        query = session.statements[0]
        self.assertIn("latest_versions AS", query)
        self.assertIn("dv.status = 'available'", query)
        self.assertIn('d."organizationId" = :org_id', query)
        self.assertIn("ORDER BY distance ASC, chunk_id ASC", query)
        self.assertEqual(session.params[0]["org_id"], "o")

    def test_search_applies_workspace_scope_plus_org_global(self):
        svc, session = self._service(vector_rows=[], keyword_rows=[])

        svc.search(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id="ws-1",
            top_k=5, max_per_doc=2, max_distance=1.0,
        )

        query = session.statements[0]
        # Workspace conversations see that workspace plus org-global rows —
        # and a NULL workspace can never widen the predicate.
        squashed = _squash(query)
        self.assertIn(
            "c.workspace_id IS NULL OR (CAST(:ws_id AS uuid) IS NOT NULL AND c.workspace_id = :ws_id)",
            squashed,
        )
        self.assertNotIn(":ws_id::uuid IS NULL OR", squashed)
        self.assertEqual(session.params[0]["org_id"], "o")
        self.assertEqual(session.params[0]["ws_id"], "ws-1")

    def test_global_scope_searches_org_global_documents_only(self):
        """A NULL workspace is an EXPLICIT org-global scope, not "disable
        workspace filtering". The old `(:ws_id::uuid IS NULL OR …)` shortcut
        let global conversations retrieve every workspace's documents; now
        NULL restricts to org-global rows — the same policy sql_tool,
        version-diff and the cache watermark already implemented."""
        svc, session = self._service(vector_rows=[], keyword_rows=[])

        svc.search(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id=None,
            top_k=5, max_per_doc=2, max_distance=1.0,
            keyword_query="anything",
        )

        # Both the vector query and the keyword query implement the policy.
        for query in (session.statements[0], session.statements[1]):
            squashed = _squash(query)
            self.assertIn(
                "c.workspace_id IS NULL OR (CAST(:ws_id AS uuid) IS NOT NULL AND c.workspace_id = :ws_id)",
                squashed,
            )
            # The old disable-filter shortcut must be gone from every shape.
            self.assertNotIn(":ws_id::uuid IS NULL OR", squashed)

    def test_latest_versions_cte_applies_global_policy_to_documents(self):
        svc, session = self._service(vector_rows=[], keyword_rows=[])

        svc.search(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id=None,
            top_k=5, max_per_doc=2, max_distance=1.0,
        )

        squashed = _squash(session.statements[0])
        self.assertIn(
            'd."workspaceId" IS NULL OR (CAST(:ws_id AS uuid) IS NOT NULL AND d."workspaceId" = :ws_id)',
            squashed,
        )


if __name__ == "__main__":
    unittest.main()
