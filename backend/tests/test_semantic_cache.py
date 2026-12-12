"""Semantic cache tests.

Unit part (DB-free): normalization, cache-key context fingerprints, replay
re-screening/validation, write gating and exact-hit-without-embedding.
Integration part (RUN_DB_TESTS=1): real pgvector store → exact hit,
semantic hit, org/workspace isolation, USER isolation, watermark staleness,
eviction.

Scope note: these pin ORG/WORKSPACE/USER isolation, the full context key
(history, tools, prompt/guardrail/model versions) and the per-user sharing
class.
"""

from __future__ import annotations

import os
import sys
import unittest
import uuid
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


class TestCacheKeyV2(unittest.TestCase):
    def _key(self, **overrides):
        values = {
            "organization_id": uuid.uuid4(),
            "workspace_id": uuid.uuid4(),
            "user_id": uuid.uuid4(),
            "query": "What is the notice period?",
            "document_watermark": "4:2026-01-01T00:00:00+00:00",
        }
        values.update(overrides)
        return sc.build_cache_key(**values)

    def test_fingerprint_is_stable_and_query_is_normalized(self):
        org = uuid.uuid4()
        ws = uuid.uuid4()
        user = uuid.uuid4()
        left = sc.build_cache_key(
            organization_id=org, workspace_id=ws, user_id=user,
            query="  What   is the NOTICE period? ",
            document_watermark="4:none",
        )
        right = sc.build_cache_key(
            organization_id=org, workspace_id=ws, user_id=user,
            query="what is the notice period",
            document_watermark="4:none",
        )
        self.assertEqual(left.fingerprint(), right.fingerprint())
        self.assertEqual(len(left.fingerprint()), 64)

    def test_every_context_change_changes_the_key(self):
        base = self._key()
        variants = [
            self._key(query="What is the payment term?"),
            self._key(document_watermark="5:none"),
            self._key(document_scope="scope-a"),
            self._key(history_fingerprint="history-a"),
            self._key(tool_config_fingerprint="tools-a"),
            self._key(prompt_version="prompt-b"),
            self._key(guardrail_version="guardrail-b"),
            self._key(model_version="model-b"),
            self._key(sharing_class="workspace"),
        ]
        fingerprints = {base.fingerprint()} | {item.fingerprint() for item in variants}
        self.assertEqual(len(fingerprints), len(variants) + 1)

    def test_sharing_class_defaults_to_user(self):
        self.assertEqual(self._key().sharing_class, sc.SHARING_USER)

    def test_history_fingerprint_tracks_recent_turns_and_summary(self):
        history_a = SimpleNamespace(
            recent_turns=[{"role": "user", "content": "first question"}],
            older_summary="",
        )
        history_b = SimpleNamespace(
            recent_turns=[{"role": "user", "content": "different question"}],
            older_summary="",
        )
        self.assertEqual(sc.history_fingerprint_for(None), "none")
        self.assertNotEqual(
            sc.history_fingerprint_for(history_a),
            sc.history_fingerprint_for(history_b),
        )
        self.assertEqual(
            sc.history_fingerprint_for(history_a),
            sc.history_fingerprint_for(history_a),
        )

    def test_tool_fingerprint_tracks_server_names_not_secret_headers(self):
        from services.mcp_service import McpConfig, McpServerSpec

        base = McpConfig(servers=[
            McpServerSpec(
                name="alpha", url="https://alpha.example",
                headers={"Authorization": "Bearer one"},
            ),
        ])
        rotated_secret = McpConfig(servers=[
            McpServerSpec(
                name="alpha", url="https://alpha.example",
                headers={"Authorization": "Bearer two"},
            ),
        ])
        renamed = McpConfig(servers=[
            McpServerSpec(name="beta", url="https://beta.example"),
        ])
        fingerprint = sc.tool_config_fingerprint_for(
            base, tool_calling_enabled=True,
        )
        self.assertEqual(
            fingerprint,
            sc.tool_config_fingerprint_for(rotated_secret, tool_calling_enabled=True),
        )
        self.assertNotEqual(
            fingerprint,
            sc.tool_config_fingerprint_for(renamed, tool_calling_enabled=True),
        )
        self.assertNotEqual(
            fingerprint,
            sc.tool_config_fingerprint_for(base, tool_calling_enabled=False),
        )


class _FakeDb:
    def __init__(self):
        self.messages: list = []
        self.commits = 0
        self.rollbacks = 0

    def add(self, message):
        self.messages.append(message)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _cache_entry(payload, *, entry_id=None):
    return SimpleNamespace(
        id=entry_id or uuid.uuid4(),
        response_payload=payload,
        hit_count=0,
    )


def _cache_payload(**overrides):
    sources = [
        {
            "source_no": 1, "chunk_id": "c1", "document_id": "d1",
            "version_id": "v1", "distance": 0.1, "pages": [1],
        },
    ]
    citations = [{
        "source_no": 1, "chunk_id": "c1", "chunk_ids": ["c1"],
        "document_id": "d1", "version_id": "v1", "pages": [1],
    }]
    payload = {
        "content": "The notice period is 30 days.",
        "citations": citations,
        "sources": sources,
        "model": "test-model",
        "provider": "test-provider",
        "status": "complete",
        "grounded": True,
        "blocks": [{
            "markdown": "The notice period is 30 days.",
            "document_chunk_ids": ["c1"],
        }],
        "grounding": {"citation_precision": 1.0},
    }
    payload.update(overrides)
    return payload


class TestCacheReplay(unittest.TestCase):
    """Cached output is never trusted: it is re-screened and re-validated."""

    def setUp(self):
        from services.ai.rag.orchestrator import RagOrchestrator

        config = SimpleNamespace(
            semantic_cache_enabled=True,
            semantic_cache_bypass=False,
            embedding_timeout=1.0,
            embedding_dimensions=3,
            top_k=5,
        )
        self.orchestrator = RagOrchestrator(config, db_session_factory=None)
        self.orchestrator._gateway = SimpleNamespace(provider_name="fake")
        self.conversation = SimpleNamespace(
            id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            workspace_id=uuid.uuid4(),
            user_id=uuid.uuid4(),
        )
        self.db = _FakeDb()

    def _replay(self, entry):
        return self.orchestrator._replay_cache_entry(
            self.db,
            entry=entry,
            conversation=self.conversation,
            started=0.0,
            retrieval_metadata={},
            turn_id=uuid.uuid4(),
            similarity=1.0,
        )

    def test_grounded_cached_answer_replays_with_grounding_metadata(self):
        entry = _cache_entry(_cache_payload())
        message = self._replay(entry)
        self.assertIsNotNone(message)
        self.assertEqual(message.content, "The notice period is 30 days.")
        self.assertTrue(message.metadata_json["cache_hit"])
        self.assertEqual(message.metadata_json["grounding"]["citation_precision"], 1.0)
        self.assertEqual(entry.hit_count, 1)

    def test_cached_citation_outside_the_source_set_is_a_miss(self):
        payload = _cache_payload()
        payload["citations"][0]["chunk_ids"] = ["invented"]
        self.assertIsNone(self._replay(_cache_entry(payload)))

    def test_cached_block_outside_the_source_set_is_a_miss(self):
        payload = _cache_payload()
        payload["blocks"][0]["document_chunk_ids"] = ["invented"]
        self.assertIsNone(self._replay(_cache_entry(payload)))

    def test_degraded_or_clarifying_rows_never_replay(self):
        self.assertIsNone(self._replay(_cache_entry(_cache_payload(status="degraded"))))
        self.assertIsNone(
            self._replay(_cache_entry(_cache_payload(needs_info="Which year?")))
        )
        self.assertIsNone(self._replay(_cache_entry(_cache_payload(grounded=False))))

    def test_replay_re_screens_output_under_current_policy(self):
        with patch(
            "services.ai.rag.orchestrator.guardrails.screen_output",
            return_value=SimpleNamespace(violations=["blocked"], text=None),
        ):
            self.assertIsNone(self._replay(_cache_entry(_cache_payload())))

    def test_exact_hit_returns_without_any_embedding_call(self):
        class _Gateway:
            provider_name = "fake"

            def embed_query(self, *a, **k):
                raise AssertionError("exact cache hits must not embed")

        self.orchestrator._gateway = _Gateway()
        self.orchestrator._cache_model_version = lambda organization_id: "model-v1"
        entry = _cache_entry(_cache_payload())

        with patch.object(sc, "current_watermark", return_value="1:none"), \
                patch.object(sc, "lookup_exact", return_value=entry):
            hit, embedding = self.orchestrator._cache_probe(
                self.db,
                conversation=self.conversation,
                query="What is the notice period?",
                started=0.0,
                retrieval_metadata={},
            )

        self.assertIsNotNone(hit)
        self.assertIsNone(embedding)


class TestCacheWriteGating(unittest.TestCase):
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
            organization_id=uuid.uuid4(),
            workspace_id=uuid.uuid4(),
            user_id=uuid.uuid4(),
        )
        self.sources = [{"chunk_id": "c1"}]
        self.assistant = SimpleNamespace(
            status="complete",
            content="The notice period is 30 days.",
            intent="document_qa",
            metadata_json={},
            citations={"sources": [{"chunk_ids": ["c1"]}]},
            model="m",
            provider="p",
        )

    def test_blocks_without_document_references_are_not_cached(self):
        with patch("services.ai.rag.orchestrator.semantic_cache.store") as store:
            self.orchestrator._cache_maybe_store(
                None,
                conversation=self.conversation,
                user_id=self.conversation.user_id,
                query="question",
                assistant=self.assistant,
                sources=self.sources,
                query_embedding=[0.1],
                output_guardrail_passed=True,
                blocks=[{
                    "markdown": "Inventory answer.",
                    "document_chunk_ids": [],
                    "evidence_call_ids": ["call-1"],
                }],
            )
        store.assert_not_called()

    def test_document_grounded_blocks_are_cached_with_grounding(self):
        with patch("services.ai.rag.orchestrator.semantic_cache.store") as store:
            self.orchestrator._cache_maybe_store(
                None,
                conversation=self.conversation,
                user_id=self.conversation.user_id,
                query="question",
                assistant=self.assistant,
                sources=self.sources,
                query_embedding=[0.1],
                output_guardrail_passed=True,
                blocks=[{
                    "markdown": "The notice period is 30 days.",
                    "document_chunk_ids": ["c1"],
                }],
                grounding={"citation_precision": 1.0},
            )
        payload = store.call_args.kwargs["payload"]
        self.assertEqual(payload["blocks"][0]["document_chunk_ids"], ["c1"])
        self.assertEqual(payload["grounding"]["citation_precision"], 1.0)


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
