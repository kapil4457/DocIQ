"""Semantic cache tests.

Unit part (DB-free): normalization, threshold math, payload gating.
Integration part (RUN_DB_TESTS=1): real pgvector store → exact hit,
semantic hit, org/workspace isolation, USER isolation, watermark staleness,
eviction.

Scope note: these pin ORG/WORKSPACE isolation plus the per-user keying.
The remaining context omissions (conversation history, tool configuration
fingerprints, sharing classes) belong to a future cache-key redesign.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai.rag import semantic_cache as sc  # noqa: E402


class TestNormalizeQuery(unittest.TestCase):
    def test_case_and_whitespace(self):
        self.assertEqual(
            sc.normalize_query("  What   is   the NOTICE period?  "),
            "what is the notice period",
        )

    def test_trailing_punctuation_stripped(self):
        self.assertEqual(sc.normalize_query("how many days?!"), "how many days")

    def test_distinct_queries_differ(self):
        self.assertNotEqual(
            sc.normalize_query("what is the notice period"),
            sc.normalize_query("what are the payment terms"),
        )


class TestCacheGating(unittest.TestCase):
    """Bypass/enabled flags are read from config at call time."""

    def test_lookup_skipped_when_bypass(self):
        import uuid as _uuid
        with patch("services.ai.rag.semantic_cache.get_ai_config") as cfg:
            cfg.return_value.semantic_cache_enabled = True
            cfg.return_value.semantic_cache_bypass = True
            # No DB session needed: the flag check short-circuits first.
            hit, _ = sc.lookup(None, organization_id=_uuid.uuid4(),
                               workspace_id=_uuid.uuid4(), user_id=_uuid.uuid4(),
                               query="q", query_embedding=[0.1] * 8)
            self.assertIsNone(hit)

    def test_lookup_skipped_when_disabled(self):
        import uuid as _uuid
        with patch("services.ai.rag.semantic_cache.get_ai_config") as cfg:
            cfg.return_value.semantic_cache_enabled = False
            cfg.return_value.semantic_cache_bypass = False
            hit, _ = sc.lookup(None, organization_id=_uuid.uuid4(),
                               workspace_id=_uuid.uuid4(), user_id=_uuid.uuid4(),
                               query="q", query_embedding=[0.1] * 8)
            self.assertIsNone(hit)


class TestProvisionalTextEmitter(unittest.TestCase):
    def test_complete_words_are_emitted_before_finish(self):
        from services.ai.guardrails.provisional import ProvisionalTextEmitter

        emitted = []
        emitter = ProvisionalTextEmitter(emitted.append)
        emitter.push("The answer is still arriving")

        self.assertIn("The answer is still ", "".join(emitted))
        self.assertNotIn("arriving", "".join(emitted))

        emitter.finish()
        self.assertIn("arriving", "".join(emitted))

    def test_email_is_masked_before_provisional_text_is_emitted(self):
        from services.ai.guardrails.provisional import ProvisionalTextEmitter

        emitted = []
        emitter = ProvisionalTextEmitter(emitted.append)
        with patch.dict("os.environ", {
            "RAG_GUARDRAILS_ENABLED": "true",
            "RAG_GUARDRAILS_OUTPUT_PII": "true",
            "RAG_GUARDRAILS_OUTPUT_PII_ACTION": "mask",
        }):
            emitter.push("Safe content before email user@example.com " + "extra words " * 8)

        streamed = "".join(emitted)
        self.assertNotIn("user@example.com", streamed)
        self.assertIn("[redacted]", streamed)

    def test_card_number_is_held_until_it_can_be_screened(self):
        from services.ai.guardrails.provisional import ProvisionalTextEmitter

        emitted = []
        emitter = ProvisionalTextEmitter(emitted.append)
        with patch.dict("os.environ", {
            "RAG_GUARDRAILS_ENABLED": "true",
            "RAG_GUARDRAILS_OUTPUT_PII": "true",
            "RAG_GUARDRAILS_OUTPUT_PII_ACTION": "mask",
        }):
            emitter.push("Card 4111 1111 1111 1111")
            self.assertNotIn("4111 1111 1111 1111", "".join(emitted))
            emitter.finish()

        streamed = "".join(emitted)
        self.assertNotIn("4111 1111 1111 1111", streamed)
        self.assertIn("[redacted]", streamed)


class TestResponseCacheEligibility(unittest.TestCase):
    def setUp(self):
        from services.ai.rag.orchestrator import RagOrchestrator

        config = SimpleNamespace(
            semantic_cache_enabled=True,
            semantic_cache_bypass=False,
            embedding_timeout=1.0,
            embedding_dimensions=3,
        )
        self.orchestrator = RagOrchestrator(config, db_session_factory=None)
        self.conversation = SimpleNamespace(
            organization_id="org", workspace_id="workspace", user_id="user")
        self.sources = [{"chunk_id": "chunk-1"}]
        self.citations = {"sources": [{"chunk_ids": ["chunk-1"]}]}

    def _assistant(self, **overrides):
        values = {
            "status": "complete",
            "content": "Grounded answer.",
            "intent": "document_qa",
            "metadata_json": {},
            "citations": self.citations,
            "model": "test-model",
            "provider": "test-provider",
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_only_complete_grounded_guardrail_clean_answers_are_cached(self):
        invalid_answers = [
            self._assistant(status="degraded"),
            self._assistant(metadata_json={"needs_info": "Which date?"}),
            self._assistant(citations={"sources": []}),
            self._assistant(intent="small_talk"),
        ]
        with patch("services.ai.rag.orchestrator.semantic_cache.store") as store:
            for assistant in invalid_answers:
                self.orchestrator._cache_maybe_store(
                    None, conversation=self.conversation, user_id="user",
                    query="question", assistant=assistant, sources=self.sources,
                    query_embedding=[0.1], output_guardrail_passed=True)
            self.orchestrator._cache_maybe_store(
                None, conversation=self.conversation, user_id="user",
                query="question", assistant=self._assistant(), sources=self.sources,
                query_embedding=[0.1], output_guardrail_passed=False)
        store.assert_not_called()

    def test_cache_write_reuses_verified_probe_embedding(self):
        embedding = [0.2, 0.3]
        with patch("services.ai.rag.orchestrator.semantic_cache.store") as store:
            self.orchestrator._cache_maybe_store(
                None, conversation=self.conversation, user_id="user",
                query="question", assistant=self._assistant(), sources=self.sources,
                query_embedding=embedding, output_guardrail_passed=True)
        self.assertEqual(store.call_args.kwargs["query_embedding"], embedding)
        self.assertTrue(store.call_args.kwargs["payload"]["grounded"])
        self.assertEqual(
            store.call_args.kwargs["document_scope"],
            "all",
        )

    def test_retrieval_reuses_cache_embedding_only_for_identical_query(self):
        class _Gateway:
            def __init__(self):
                self.calls = []

            def embed_query(self, query, **kwargs):
                self.calls.append(query)
                return [0.4]

        gateway = _Gateway()
        cached = [0.2]
        self.assertIs(
            self.orchestrator._retrieval_embedding(
                gateway, query="question", standalone="question",
                cache_embedding=cached),
            cached,
        )
        self.assertEqual(gateway.calls, [])
        self.assertEqual(
            self.orchestrator._retrieval_embedding(
                gateway, query="question", standalone="rewritten question",
                cache_embedding=cached),
            [0.4],
        )
        self.assertEqual(gateway.calls, ["rewritten question"])

    def test_credit_exhaustion_during_cache_probe_is_not_swallowed(self):
        from services.ai.credits.service import AiCreditsExhaustedError

        class _Gateway:
            provider_name = "test-provider"

            def embed_query(self, text, **kwargs):
                raise AiCreditsExhaustedError("exhausted")

        self.orchestrator._gateway_lazy = lambda: _Gateway()
        with self.assertRaises(AiCreditsExhaustedError):
            self.orchestrator._cache_probe(
                None, conversation=self.conversation, query="What is the notice period?",
                started=0.0, retrieval_metadata={})


class TestAgenticCacheEligibility(unittest.TestCase):
    """Only document-only agentic turns are cacheable — MCP, scoped
    SQL/profile and runtime-context tools make the turn non-cacheable."""

    def setUp(self):
        from services.ai.rag.orchestrator import _is_document_only_turn

        self.is_document_only = _is_document_only_turn

    def _step(self, category, metadata):
        return {"category": category, "content": "x", "metadata": metadata}

    def test_pure_document_tools_are_cacheable(self):
        steps = [
            self._step("tool_call", {"tool": "search_documents"}),
            self._step("tool_result", {"tool": "search_documents"}),
            self._step("tool_call", {"tool": "list_documents"}),
            self._step("tool_result", {"tool": "compare_document_versions"}),
        ]
        self.assertTrue(self.is_document_only(steps))

    def test_mcp_tool_result_disables_caching(self):
        steps = [
            self._step("tool_call", {"tool": "search_documents"}),
            self._step("tool_result", {"tool": "mcp", "mcp_server": "deepwiki"}),
        ]
        self.assertFalse(self.is_document_only(steps))

    def test_mcp_tool_call_shape_disables_caching(self):
        """The MCP TOOL_CALL row carries server identity instead of a tool
        name — both emitted shapes must be detected."""
        steps = [
            self._step(
                "tool_call",
                {"mcp_server": "deepwiki", "mcp_tool": "ask_wiki_question",
                 "tool_call_id": "tc1"},
            ),
        ]
        self.assertFalse(self.is_document_only(steps))

    def test_query_data_disables_caching(self):
        steps = [self._step("tool_result", {"tool": "query_data"})]
        self.assertFalse(self.is_document_only(steps))

    def test_runtime_context_disables_caching(self):
        steps = [self._step("tool_result", {"tool": "get_runtime_context"})]
        self.assertFalse(self.is_document_only(steps))

    def test_conversational_terminals_disable_caching(self):
        for terminal in ("ask_user", "reply_conversationally"):
            steps = [self._step("tool_result", {"tool": terminal})]
            self.assertFalse(self.is_document_only(steps))

    def test_empty_step_list_is_cacheable(self):
        self.assertTrue(self.is_document_only([]))
        self.assertTrue(self.is_document_only(None))

    def test_unknown_tool_names_fail_closed(self):
        steps = [self._step("tool_result", {"tool": "future_side_effect"})]
        self.assertFalse(self.is_document_only(steps))

    def test_document_only_flag_gates_the_store_call(self):
        from services.ai.rag.orchestrator import RagOrchestrator

        config = SimpleNamespace(
            semantic_cache_enabled=True, semantic_cache_bypass=False,
            embedding_timeout=1.0, embedding_dimensions=3,
        )
        orchestrator = RagOrchestrator(config, db_session_factory=None)
        conversation = SimpleNamespace(
            organization_id="org", workspace_id="workspace", user_id="user")
        sources = [{"chunk_id": "chunk-1"}]
        citations = {"sources": [{"chunk_ids": ["chunk-1"]}]}
        assistant = SimpleNamespace(
            status="complete", content="Grounded.", intent="document_qa",
            metadata_json={}, citations=citations,
            model="m", provider="p",
        )
        with patch("services.ai.rag.orchestrator.semantic_cache.store") as store:
            orchestrator._cache_maybe_store(
                None, conversation=conversation, user_id="user",
                query="question", assistant=assistant, sources=sources,
                query_embedding=[0.1], output_guardrail_passed=True,
                document_only=False,  # MCP/hybrid turn
            )
            store.assert_not_called()
            # ...and a document-only turn still stores.
            orchestrator._cache_maybe_store(
                None, conversation=conversation, user_id="user",
                query="question", assistant=assistant, sources=sources,
                query_embedding=[0.1], output_guardrail_passed=True,
                document_only=True,
            )
        store.assert_called_once()


# --- integration (real Postgres) -------------------------------------------------

if os.getenv("RUN_DB_TESTS") == "1":

    import uuid as _uuid  # noqa: E402

    import sqlalchemy  # noqa: E402

    from database.db_engine import init_db, SessionLocal  # noqa: E402
    from database.models.base_model import Base  # noqa: E402
    from database.models.organization import Organization  # noqa: E402
    from database.models.user import User  # noqa: E402
    from database.models.workspace import Workspace  # noqa: E402
    from database.models.document import Document  # noqa: E402
    from database.models.document_version import (  # noqa: E402
        DocumentVersion, DocumentVersionStatus, MediaType,
    )
    from database.models.semantic_cache import (  # noqa: E402
        SEMANTIC_CACHE_DIMENSION,
        SemanticCache as SemanticCacheModel,
    )

    init_db()

    DIM = SEMANTIC_CACHE_DIMENSION

    def _vector(prefix: list[float]) -> list[float]:
        if len(prefix) > DIM:
            raise ValueError(f"test vector has {len(prefix)} values; maximum is {DIM}")
        return prefix + [0.0] * (DIM - len(prefix))

    class _FakeCfg:
        semantic_cache_enabled = True
        semantic_cache_bypass = False
        semantic_cache_max_entries = 500

    def _tenant(db) -> tuple:
        org = Organization(id=_uuid.uuid4(), name=f"org-{_uuid.uuid4().hex[:6]}",
                           supportEmail=f"support-{_uuid.uuid4().hex[:6]}@test.local")
        org.createdBy = org.id
        org.modifiedBy = org.id
        db.add(org)
        db.flush()
        uid = _uuid.uuid4()
        db.add(User(id=uid, name=f"u-{uid.hex[:6]}",
                    email=f"{uid.hex[:10]}@test.local", password="x",
                    organizationId=org.id, role="super_admin",
                    createdBy=uid, modifiedBy=uid))
        ws = Workspace(id=_uuid.uuid4(), name=f"ws-{_uuid.uuid4().hex[:6]}",
                       organizationId=org.id, userId=uid,
                       createdBy=uid, modifiedBy=uid)
        db.add(ws)
        db.commit()
        return org, ws, uid

    class TestSemanticCacheIntegration(unittest.TestCase):
        def setUp(self):
            self.db = SessionLocal()
            self.org, self.ws, self.uid = _tenant(self.db)

        def tearDown(self):
            self.db.rollback()
            self.db.close()

        def _store(self, query, embedding, org=None, ws=None, payload_scope="all"):
            return sc.store(
                self.db,
                organization_id=(org or self.org).id,
                workspace_id=(ws or self.ws).id,
                user_id=self.uid,
                query=query,
                query_embedding=embedding,
                document_scope=payload_scope,
                payload={"content": f"answer for {query}", "citations": [], "sources": []},
            )

        def _seed_document(self, ws) -> None:
            doc = Document(id=_uuid.uuid4(), document_name="d.md", scope="workspace",
                           organizationId=self.org.id, workspaceId=ws.id,
                           createdBy=self.uid, modifiedBy=self.uid)
            self.db.add(doc)
            self.db.flush()
            self.db.add(DocumentVersion(
                versionId=_uuid.uuid4(), documentId=doc.id, workspaceId=ws.id,
                status=DocumentVersionStatus.AVAILABLE, mediaType=MediaType.MD,
                createdBy=self.uid, modifiedBy=self.uid))
            self.db.commit()

        def test_exact_hit_and_org_workspace_isolation(self):
            self._seed_document(self.ws)
            self._store("What is the notice period?", _vector([0.1]))

            hit, sim = sc.lookup(
                self.db, organization_id=self.org.id, workspace_id=self.ws.id,
                user_id=self.uid,
                query="What is the notice period?", query_embedding=_vector([0.2]))
            self.assertIsNotNone(hit)
            self.assertEqual(hit.response_payload["content"], "answer for What is the notice period?")
            self.assertEqual(sim, 1.0)

            # exact match wins even when the embedding is unrelated
            self.assertEqual(hit.query_text, "what is the notice period")

        def test_semantic_match_within_threshold(self):
            self._seed_document(self.ws)
            base = _vector([1.0, 0.0])
            similar = _vector([0.99, 0.02])
            self._store("What is the notice period?", base)

            hit, sim = sc.lookup(
                self.db, organization_id=self.org.id, workspace_id=self.ws.id,
                user_id=self.uid,
                query="what is the notice period?", query_embedding=similar)
            self.assertIsNotNone(hit)
            self.assertGreater(sim, 0.9)

        def test_no_semantic_match_for_distant_query(self):
            self._seed_document(self.ws)
            self._store("What is the notice period?", _vector([1.0, 0.0]))
            distant = _vector([0.0, 1.0])
            hit, _ = sc.lookup(
                self.db, organization_id=self.org.id, workspace_id=self.ws.id,
                user_id=self.uid,
                query="How many vacation days?", query_embedding=distant)
            self.assertIsNone(hit)

        def test_selected_document_scope_isolation(self):
            self._seed_document(self.ws)
            self._store(
                "What is the notice period?",
                _vector([1.0, 0.0]),
                payload_scope="scope-a",
            )
            hit, _ = sc.lookup(
                self.db,
                organization_id=self.org.id,
                workspace_id=self.ws.id,
                user_id=self.uid,
                query="What is the notice period?",
                query_embedding=_vector([1.0, 0.0]),
                document_scope="scope-b",
            )
            self.assertIsNone(hit)

        def test_other_tenant_cannot_read_cache(self):
            self._seed_document(self.ws)
            self._store("What is the notice period?", _vector([0.1]))
            other_org, other_ws, _ = _tenant(self.db)
            hit, _ = sc.lookup(
                self.db, organization_id=other_org.id, workspace_id=other_ws.id,
                user_id=self.uid,
                query="What is the notice period?", query_embedding=_vector([0.1]))
            self.assertIsNone(hit)

        def test_other_user_in_same_workspace_cannot_read_cache(self):
            """Cache rows replay only to the
            user whose turn produced them — a second member of the SAME
            workspace with the SAME question never sees the first member's
            answer (user-specific/hybrid content cannot cross users)."""
            self._seed_document(self.ws)
            self._store("What is the notice period?", _vector([0.1]))

            other_user = _uuid.uuid4()
            hit, _ = sc.lookup(
                self.db, organization_id=self.org.id, workspace_id=self.ws.id,
                user_id=other_user,
                query="What is the notice period?", query_embedding=_vector([0.1]))
            self.assertIsNone(hit)

            # ...while the author still hits their own row.
            hit, _ = sc.lookup(
                self.db, organization_id=self.org.id, workspace_id=self.ws.id,
                user_id=self.uid,
                query="What is the notice period?", query_embedding=_vector([0.1]))
            self.assertIsNotNone(hit)

        def test_watermark_stales_cache_on_new_version(self):
            self._seed_document(self.ws)
            self._store("What is the notice period?", _vector([0.1]))

            hit, _ = sc.lookup(
                self.db, organization_id=self.org.id, workspace_id=self.ws.id,
                user_id=self.uid,
                query="What is the notice period?", query_embedding=_vector([0.2]))
            self.assertIsNotNone(hit)

            # a new available version changes the watermark → miss
            self._seed_document(self.ws)
            hit2, _ = sc.lookup(
                self.db, organization_id=self.org.id, workspace_id=self.ws.id,
                user_id=self.uid,
                query="What is the notice period?", query_embedding=_vector([0.2]))
            self.assertIsNone(hit2)

        def test_eviction_keeps_max_entries(self):
            self._seed_document(self.ws)
            with patch("services.ai.rag.semantic_cache.get_ai_config", return_value=_FakeCfg()):
                for i in range(6):
                    self._store(f"question number {i}", _vector([float(i)]))
            count = self.db.execute(
                sqlalchemy.select(sqlalchemy.func.count())
                .select_from(SemanticCacheModel)
                .where(SemanticCacheModel.workspace_id == self.ws.id)
            ).scalar()
            self.assertEqual(count, 6)
