"""Unit tests for the hybrid retrieval fusion (RRF) semantics."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai.rag.retrieval import (
    MAX_INVENTORY_PAGE_SIZE,
    RetrievalFilters,
    RetrievalService,
    RetrievedChunk,
    ScorePolicy,
    _RRF_K,
    lexical_overlap,
    ndcg_at_k,
    recall_at_k,
    relevance_improved,
    rerank_chunks,
)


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

    def scalar(self):
        if not self._rows:
            return 0
        value = self._rows[0]
        return value[0] if isinstance(value, (tuple, list)) else value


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

    def test_keyword_only_match_has_no_fabricated_distance(self):
        svc, _ = self._service(vector_rows=[], keyword_rows=[_row("k1")])
        result = svc.search(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id=None,
            top_k=10, max_per_doc=2, max_distance=0.5,
            keyword_query="anything",
        )
        self.assertEqual(len(result.chunks), 1)
        chunk = result.chunks[0]
        # A keyword-only hit must survive the vector max_distance gate, but
        # its distance is honestly absent — never a fabricated 1.0.
        self.assertIsNone(chunk.distance)
        self.assertIsNone(chunk.vector_distance)
        self.assertGreater(chunk.text_score, 0.0)
        self.assertGreater(chunk.rrf_score, 0.0)
        evidence = chunk.to_evidence()
        self.assertIsNone(evidence.vector_distance)
        self.assertGreater(evidence.text_score, 0.0)

    def test_vector_hit_carries_real_distance_and_rrf_score(self):
        svc, _ = self._service(
            vector_rows=[_row("v1", extra={"distance": 0.12})],
            keyword_rows=[],
        )
        result = svc.search(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id=None,
            top_k=5, max_per_doc=2, max_distance=1.0,
        )
        chunk = result.chunks[0]
        self.assertAlmostEqual(chunk.distance, 0.12)
        self.assertGreater(chunk.rrf_score, 0.0)
        self.assertIsNone(chunk.text_score)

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


class TestRetrievalContract(unittest.TestCase):
    def _service(self, vector_rows=None, keyword_rows=None):
        session = FakeSession([
            ("vector", vector_rows or []),
            ("keyword", keyword_rows or []),
        ])
        return RetrievalService(lambda: session), session

    def test_search_delegates_to_shared_request_contract(self):
        """Every path builds the same request shape; search() is a thin
        adapter over retrieve(), so pipeline/compound/agent cannot drift."""
        svc, _ = self._service()
        request = svc.build_request(
            query_embedding=[0.1, 0.2],
            organization_id="o",
            workspace_id="ws-1",
            top_k=7,
            max_per_doc=3,
            max_distance=0.42,
            document_ids=["d-1"],
            min_chunk_chars=120,
            keyword_query="  notice period  ",
        )
        self.assertEqual(request.query, "notice period")
        self.assertEqual(request.scope.organization_id, "o")
        self.assertEqual(request.scope.workspace_id, "ws-1")
        self.assertEqual(request.scope.document_ids, ("d-1",))
        self.assertEqual(request.top_k, 7)
        self.assertEqual(request.per_doc, 3)
        self.assertEqual(request.max_distance, 0.42)
        self.assertEqual(request.filters.min_chunk_chars, 120)

    def test_retrieve_and_search_produce_the_same_evidence(self):
        rows = [_row("v1"), _row("v2")]
        keyword = [_row("k1"), _row("v1")]
        left_svc, _ = self._service(list(rows), list(keyword))
        right_svc, _ = self._service(list(rows), list(keyword))

        via_search = left_svc.search(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id=None,
            top_k=10, max_per_doc=2, max_distance=1.0,
            keyword_query="anything",
        )
        request = right_svc.build_request(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id=None,
            top_k=10, max_per_doc=2, max_distance=1.0,
            keyword_query="anything",
        )
        via_request = right_svc.retrieve(request)

        self.assertEqual(
            [(c.chunk_id, c.distance, c.text_score) for c in via_search.chunks],
            [(c.chunk_id, c.distance, c.text_score) for c in via_request.chunks],
        )

    def test_metadata_filters_are_applied_inside_retrieval_sql(self):
        svc, session = self._service()
        svc.search(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id="ws-1",
            top_k=5, max_per_doc=2, max_distance=1.0,
            keyword_query="anything",
            filters=RetrievalFilters(
                media_types=("pdf",), source_engines=("docling",),
                chunk_types=("text",),
            ),
        )
        for statement, params in zip(session.statements, session.params):
            squashed = _squash(statement)
            self.assertIn("dv.\"mediaType\"::text = ANY(CAST(:media_types AS text[]))", squashed)
            self.assertEqual(params["media_types"], ["pdf"])
        self.assertIn("c.source_engine = ANY(CAST(:source_engines AS text[]))",
                      _squash(session.statements[0]))
        self.assertIn("c.chunk_type = ANY(CAST(:chunk_types AS text[]))",
                      _squash(session.statements[0]))
        self.assertEqual(session.params[0]["source_engines"], ["docling"])
        self.assertEqual(session.params[0]["chunk_types"], ["text"])

    def test_rerank_disabled_by_default(self):
        self.assertFalse(ScorePolicy().rerank)
        svc, _ = self._service(
            vector_rows=[_row("v1", content="totally unrelated prose")],
            keyword_rows=[],
        )
        result = svc.search(
            query_embedding=[0.1, 0.2], organization_id="o", workspace_id=None,
            top_k=5, max_per_doc=2, max_distance=1.0,
            keyword_query="notice period",
        )
        self.assertEqual([chunk.chunk_id for chunk in result.chunks], ["v1"])


class TestRerankGate(unittest.TestCase):
    def test_lexical_overlap_is_deterministic(self):
        self.assertGreater(
            lexical_overlap("notice period", "The notice period is 30 days."), 0.0,
        )
        self.assertEqual(
            lexical_overlap("notice period", "The notice period is 30 days."),
            lexical_overlap("notice period", "The notice period is 30 days."),
        )
        self.assertEqual(lexical_overlap("", "anything"), 0.0)

    def test_reranker_is_bounded_and_stable(self):
        chunks = [
            RetrievedChunk(
                chunk_id=f"c{i}", document_id="d1", version_id="v1",
                document_name="Doc", content=content, distance=None, pages=[],
                rrf_score=score,
            )
            for i, (content, score) in enumerate([
                ("alpha", 5.0), ("beta", 4.0), ("gamma", 3.0),
                ("notice period", 0.2), ("delta", 0.1),
            ])
        ]
        ranked = rerank_chunks(
            chunks, query="notice period", top_n=2, weight=1.0,
        )
        # Only the top_n head may reorder; the tail keeps fused order.
        self.assertEqual([chunk.chunk_id for chunk in ranked[2:]], ["c2", "c3", "c4"])

    def test_reranker_gate_requires_measured_ndcg_gain(self):
        relevance = {"a": 1.0, "b": 1.0}
        baseline = ["c", "a", "b"]
        better = ["a", "b", "c"]
        self.assertTrue(relevance_improved(baseline, better, relevance, k=3))
        self.assertFalse(relevance_improved(baseline, baseline, relevance, k=3))
        self.assertEqual(recall_at_k(better, {"a", "b"}, 2), 1.0)
        self.assertEqual(recall_at_k(better, {"a", "b"}, 1), 0.5)
        self.assertEqual(ndcg_at_k([], {}, 3), 1.0)


class TestInventoryPagination(unittest.TestCase):
    def _row(self, document_id="d1", total=1):
        from datetime import datetime, timezone

        return {
            "document_id": document_id,
            "document_name": f"Doc {document_id}",
            "media_type": "pdf",
            "version_created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "chunk_count": 3,
            "total_count": total,
            "first_chunk": "Some content",
        }

    def test_page_pushes_limit_offset_into_sql(self):
        session = FakeSession([("page", [self._row(total=42)])])
        svc = RetrievalService(lambda: session)

        page = svc.list_available_documents_page(
            organization_id="o", workspace_id="ws-1",
            limit=10, offset=20,
        )

        squashed = _squash(session.statements[0])
        self.assertIn("LIMIT :limit OFFSET :offset", squashed)
        self.assertEqual(session.params[0]["limit"], 10)
        self.assertEqual(session.params[0]["offset"], 20)
        self.assertEqual(page["total"], 42)
        self.assertEqual(page["offset"], 20)
        self.assertEqual(page["limit"], 10)
        self.assertTrue(page["has_more"])
        self.assertEqual(len(page["documents"]), 1)
        self.assertEqual(page["documents"][0]["document_id"], "d1")

    def test_page_size_is_hard_clamped(self):
        session = FakeSession([("page", [self._row(total=1)])])
        svc = RetrievalService(lambda: session)

        page = svc.list_available_documents_page(
            organization_id="o", workspace_id=None, limit=10_000,
        )

        self.assertEqual(page["limit"], MAX_INVENTORY_PAGE_SIZE)
        self.assertEqual(session.params[0]["limit"], MAX_INVENTORY_PAGE_SIZE)

    def test_empty_page_beyond_end_still_reports_total(self):
        session = FakeSession([("page", [])])
        svc = RetrievalService(lambda: session)

        page = svc.list_available_documents_page(
            organization_id="o", workspace_id=None, limit=5, offset=100,
        )

        self.assertEqual(page["documents"], [])
        self.assertEqual(page["total"], 0)
        self.assertFalse(page["has_more"])


if __name__ == "__main__":
    unittest.main()
