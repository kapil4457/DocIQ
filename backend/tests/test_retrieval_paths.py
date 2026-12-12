"""One retrieval contract across pipeline, compound and agent call paths."""

from __future__ import annotations

import os
import sys
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("JWT_SECRET_KEY", "unit-test-secret")

from services.ai.config import AIConfig  # noqa: E402
from services.ai.contracts import SubQueryPlan  # noqa: E402
from services.ai.rag.orchestrator import RagOrchestrator  # noqa: E402
from services.ai.rag.retrieval import (  # noqa: E402
    RetrievalResult,
    RetrievedChunk,
    ScorePolicy,
)
from services.ai.tokens import PromptBudget  # noqa: E402


def _chunk(no: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"c{no}",
        document_id=f"d{no}",
        version_id=f"v{no}",
        document_name=f"Doc {no}",
        content="The notice period is 30 days.",
        distance=0.1,
        pages=[1],
        text_score=0.02,
        rrf_score=0.03,
    )


class _Gateway:
    provider_name = "fake"

    def __init__(self):
        self.embed_calls: list[str] = []
        self.embed_batches: list[list[str]] = []
        self.completions = 0

    def embed_query(self, text, **kwargs):
        self.embed_calls.append(text)
        return [0.1, 0.2]

    def embed_batch(self, texts, **kwargs):
        self.embed_batches.append(list(texts))
        return [[0.1, 0.2] for _ in texts]

    def complete(self, **kwargs):
        from services.ai.gateways.base import GenerationResult
        self.completions += 1
        return GenerationResult(
            text="The notice period is 30 days.",
            model="m",
            provider="fake",
            prompt_tokens=10,
            completion_tokens=5,
            structured={
                "status": "answered",
                "blocks": [{
                    "markdown": "The notice period is 30 days.",
                    "document_chunk_ids": ["c1"],
                    "quotes": [],
                }],
            },
        )


class _Retrieval:
    def __init__(self):
        self.calls: list[dict] = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        return RetrievalResult(chunks=[_chunk()])

    def list_available_documents(self, **kwargs):
        return []


class _Answer:
    def generate(self, **kwargs):
        return SimpleNamespace(
            answer="The notice period is 30 days.",
            citations=[{
                "source_no": 1, "document_id": "d1", "document_name": "Doc 1",
                "version_id": "v1", "pages": [1], "chunk_ids": ["c1"],
            }],
            prompt_tokens=10,
            completion_tokens=5,
            model="m",
            provider="p",
            citations_complete=True,
            needs_info=None,
            grounding={"citation_precision": 1.0},
            blocks=[{
                "markdown": "The notice period is 30 days.",
                "document_chunk_ids": ["c1"],
            }],
        )


class _Db:
    def __init__(self):
        self.added: list = []
        self.commits = 0

    def add(self, item):
        self.added.append(item)

    def commit(self):
        self.commits += 1


class TestCompoundRetrievalParity(unittest.TestCase):
    def test_compound_subquery_uses_keyword_query_and_score_policy(self):
        retrieval = _Retrieval()
        config = AIConfig()
        orchestrator = RagOrchestrator(config, db_session_factory=None)
        orchestrator.retrieval = retrieval
        orchestrator.answer = _Answer()
        gateway = _Gateway()
        orchestrator._gateway = gateway
        db = _Db()
        conversation = SimpleNamespace(
            id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            workspace_id=uuid.uuid4(),
        )

        with patch(
            "services.ai.rag.orchestrator.guardrails.screen_output",
            return_value=SimpleNamespace(violations=[], text=None),
        ):
            message = orchestrator._answer_compound(
                db,
                conversation=conversation,
                original_query="notice period and payment terms",
                standalone="notice period and payment terms",
                subqueries=[
                    SubQueryPlan(
                        question="What is the notice period?",
                        intent="document_qa",
                    ),
                ],
                recent_turns=[],
                history_context=SimpleNamespace(
                    recent_turns=[], older_summary="",
                ),
                retrieval_metadata={},
                budget=PromptBudget.resolve(config),
                started=0.0,
                document_ids=None,
            )

        self.assertEqual(len(retrieval.calls), 1)
        call = retrieval.calls[0]
        self.assertEqual(call["keyword_query"], "What is the notice period?")
        self.assertIsInstance(call["score_policy"], ScorePolicy)
        self.assertFalse(call["score_policy"].rerank)
        # One embedding batch for the subquestions, never one call per part.
        self.assertEqual(gateway.embed_batches, [["What is the notice period?"]])
        self.assertEqual(gateway.embed_calls, [])
        # One synthesis for the whole compound turn.
        self.assertEqual(gateway.completions, 1)
        self.assertEqual(message.metadata_json["grounding"]["citation_precision"], 1.0)
        self.assertEqual(
            message.metadata_json["blocks"][0]["document_chunk_ids"], ["c1"],
        )

    def test_compound_batches_embeddings_and_synthesizes_once(self):
        retrieval = _Retrieval()
        config = AIConfig()
        orchestrator = RagOrchestrator(config, db_session_factory=None)
        orchestrator.retrieval = retrieval
        orchestrator._gateway = gateway = _Gateway()
        db = _Db()
        conversation = SimpleNamespace(
            id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            workspace_id=uuid.uuid4(),
        )

        with patch(
            "services.ai.rag.orchestrator.guardrails.screen_output",
            return_value=SimpleNamespace(violations=[], text=None),
        ):
            orchestrator._answer_compound(
                db,
                conversation=conversation,
                original_query="notice period and payment terms",
                standalone="notice period and payment terms",
                subqueries=[
                    SubQueryPlan(question="notice period?", intent="document_qa"),
                    SubQueryPlan(question="payment terms?", intent="document_qa"),
                ],
                recent_turns=[],
                history_context=SimpleNamespace(
                    recent_turns=[], older_summary="",
                ),
                retrieval_metadata={},
                budget=PromptBudget.resolve(config),
                started=0.0,
                document_ids=None,
            )

        self.assertEqual(len(retrieval.calls), 2)
        self.assertEqual(
            gateway.embed_batches,
            [["notice period?", "payment terms?"]],
        )
        self.assertEqual(gateway.embed_calls, [])
        self.assertEqual(gateway.completions, 1)

    def test_compound_retrieval_runs_parts_concurrently_in_order(self):
        import threading

        barrier = threading.Barrier(2, timeout=5)

        class _BarrierRetrieval(_Retrieval):
            def search(self, **kwargs):
                self.calls.append(kwargs)
                barrier.wait(timeout=5)
                return RetrievalResult(chunks=[_chunk()])

        retrieval = _BarrierRetrieval()
        config = AIConfig()
        orchestrator = RagOrchestrator(config, db_session_factory=None)
        orchestrator.retrieval = retrieval
        orchestrator._gateway = _Gateway()
        db = _Db()
        conversation = SimpleNamespace(
            id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            workspace_id=uuid.uuid4(),
        )
        with patch(
            "services.ai.rag.orchestrator.guardrails.screen_output",
            return_value=SimpleNamespace(violations=[], text=None),
        ):
            orchestrator._answer_compound(
                db,
                conversation=conversation,
                original_query="notice period and payment terms",
                standalone="notice period and payment terms",
                subqueries=[
                    SubQueryPlan(question="notice period?", intent="document_qa"),
                    SubQueryPlan(question="payment terms?", intent="document_qa"),
                ],
                recent_turns=[],
                history_context=SimpleNamespace(
                    recent_turns=[], older_summary="",
                ),
                retrieval_metadata={},
                budget=PromptBudget.resolve(config),
                started=0.0,
                document_ids=None,
            )

        # Sequentially executed searches would break the barrier. Order is
        # still the provider's, never completion order.
        self.assertEqual(
            [call["keyword_query"] for call in retrieval.calls],
            ["notice period?", "payment terms?"],
        )

    def test_compound_all_not_found_keeps_every_part_without_a_synthesis_call(self):
        class _EmptyRetrieval(_Retrieval):
            def search(self, **kwargs):
                self.calls.append(kwargs)
                return RetrievalResult(chunks=[])

        retrieval = _EmptyRetrieval()
        config = AIConfig()
        orchestrator = RagOrchestrator(config, db_session_factory=None)
        orchestrator.retrieval = retrieval
        orchestrator._gateway = gateway = _Gateway()
        db = _Db()
        conversation = SimpleNamespace(
            id=uuid.uuid4(),
            organization_id=uuid.uuid4(),
            workspace_id=uuid.uuid4(),
        )
        with patch(
            "services.ai.rag.orchestrator.guardrails.screen_output",
            return_value=SimpleNamespace(violations=[], text=None),
        ):
            message = orchestrator._answer_compound(
                db,
                conversation=conversation,
                original_query="notice period and payment terms",
                standalone="notice period and payment terms",
                subqueries=[
                    SubQueryPlan(question="notice period?", intent="document_qa"),
                    SubQueryPlan(question="payment terms?", intent="document_qa"),
                ],
                recent_turns=[],
                history_context=SimpleNamespace(
                    recent_turns=[], older_summary="",
                ),
                retrieval_metadata={},
                budget=PromptBudget.resolve(config),
                started=0.0,
                document_ids=None,
            )

        # No evidence to synthesize: deterministic not-found, no provider call.
        self.assertEqual(gateway.completions, 0)
        self.assertEqual(message.citations, {"sources": []})
        outcomes = message.metadata_json["subqueries"]["sub_queries"]
        self.assertEqual(len(outcomes), 2)
        self.assertTrue(all(not o["answered_from_documents"] for o in outcomes))


if __name__ == "__main__":
    unittest.main()
