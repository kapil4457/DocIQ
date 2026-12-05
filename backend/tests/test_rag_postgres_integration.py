"""Postgres-backed retrieval and citation-generation integration test."""

from __future__ import annotations

import os
import unittest
import uuid
from types import SimpleNamespace

if os.getenv("RUN_DB_TESTS") != "1":
    raise unittest.SkipTest("RUN_DB_TESTS=1 required (Postgres integration mode)")

from database.db_engine import SessionLocal, init_db  # noqa: E402
from database.models.document import Document, Scope  # noqa: E402
from database.models.document_chunk import DocumentChunk, VECTOR_DIMENSION  # noqa: E402
from database.models.document_version import (  # noqa: E402
    DocumentVersion, DocumentVersionStatus, MediaType,
)
from database.models.organization import Organization  # noqa: E402
from database.models.user import User  # noqa: E402
from database.models.workspace import Workspace  # noqa: E402
from services.ai.gateways.base import GenerationResult  # noqa: E402
from services.ai.rag.answer import AnswerService  # noqa: E402
from services.ai.rag.retrieval import RetrievalService  # noqa: E402
from services.ai.tokens import PromptBudget  # noqa: E402
from sqlalchemy import delete  # noqa: E402

init_db()


class _AnswerGateway:
    def complete(self, **kwargs):
        return GenerationResult(
            text="The notice period is 30 days. [1]",
            model="integration-test-model",
            prompt_tokens=20,
            completion_tokens=8,
            provider="integration-test",
        )


class RagPostgresIntegration(unittest.TestCase):
    def setUp(self):
        self.db = SessionLocal()
        self.org_id = uuid.uuid4()
        self.user_id = uuid.uuid4()
        self.workspace_id = uuid.uuid4()
        self.document_id = uuid.uuid4()
        self.version_id = uuid.uuid4()
        self.chunk_id = f"rag-{uuid.uuid4().hex}"
        self.db.add(Organization(
            id=self.org_id,
            name=f"rag-{self.org_id.hex[:8]}",
            supportEmail=f"{self.org_id.hex[:8]}@test.local",
            createdBy=self.user_id,
            modifiedBy=self.user_id,
        ))
        self.db.flush()
        self.db.add(User(
            id=self.user_id,
            name="RAG Integration User",
            email=f"{self.user_id.hex}@test.local",
            password="x",
            organizationId=self.org_id,
            role="participant",
            createdBy=self.user_id,
            modifiedBy=self.user_id,
        ))
        self.db.flush()
        self.db.add(Workspace(
            id=self.workspace_id,
            name=f"rag-{self.workspace_id.hex[:8]}",
            organizationId=self.org_id,
            userId=self.user_id,
            createdBy=self.user_id,
            modifiedBy=self.user_id,
        ))
        self.db.flush()
        self.db.add(Document(
            id=self.document_id,
            document_name="notice.txt",
            organizationId=self.org_id,
            workspaceId=self.workspace_id,
            scope=Scope.WORKSPACE,
            createdBy=self.user_id,
            modifiedBy=self.user_id,
        ))
        self.db.flush()
        self.db.add(DocumentVersion(
            versionId=self.version_id,
            documentId=self.document_id,
            workspaceId=self.workspace_id,
            status=DocumentVersionStatus.AVAILABLE,
            mediaType=MediaType.TXT,
            createdBy=self.user_id,
            modifiedBy=self.user_id,
        ))
        self.db.flush()
        self.db.add(DocumentChunk(
            chunk_id=self.chunk_id,
            document_id=self.document_id,
            version_id=self.version_id,
            organization_id=self.org_id,
            workspace_id=self.workspace_id,
            chunk_index=0,
            chunk_type="text",
            content="The notice period is 30 days after written notice.",
            metadata_json={"source_pages": [1]},
            source_engine="integration-test",
            embedding=[1.0] + [0.0] * (VECTOR_DIMENSION - 1),
            createdBy=self.user_id,
            modifiedBy=self.user_id,
        ))
        self.db.commit()

    def tearDown(self):
        self.db.execute(delete(DocumentChunk).where(
            DocumentChunk.document_id == self.document_id))
        self.db.execute(delete(DocumentVersion).where(
            DocumentVersion.versionId == self.version_id))
        self.db.execute(delete(Document).where(Document.id == self.document_id))
        self.db.execute(delete(Workspace).where(Workspace.id == self.workspace_id))
        self.db.execute(delete(User).where(User.id == self.user_id))
        self.db.execute(delete(Organization).where(Organization.id == self.org_id))
        self.db.commit()
        self.db.close()

    def test_available_indexed_document_is_retrieved_and_cited(self):
        retrieval_service = RetrievalService(SessionLocal)
        retrieval = retrieval_service.search(
            query_embedding=[1.0] + [0.0] * (VECTOR_DIMENSION - 1),
            organization_id=self.org_id,
            workspace_id=self.workspace_id,
            top_k=5,
            max_per_doc=3,
            max_distance=0.1,
            min_chunk_chars=0,
        )
        self.assertEqual(len(retrieval.chunks), 1)
        self.assertEqual(retrieval.chunks[0].chunk_id, self.chunk_id)

        answer = AnswerService(
            _AnswerGateway(),
            SimpleNamespace(
                max_output_tokens=100,
                temperature=0.0,
                response_model="integration-test-model",
            ),
        ).generate(
            query="What is the notice period?",
            history=[],
            older_summary="",
            retrieval=retrieval,
            budget=PromptBudget(
                total=1200, overhead=0, output_reserve=100,
                history_budget=100, sources_budget=1000,
            ),
            timeout=1,
        )
        self.assertEqual(answer.answer, "The notice period is 30 days.")
        self.assertTrue(answer.citations_complete)
        self.assertEqual(answer.citations[0]["chunk_ids"], [self.chunk_id])
