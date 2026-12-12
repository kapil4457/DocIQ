"""Retrieval/index metadata guarantees and bounded inventory pagination."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("JWT_SECRET_KEY", "unit-test-secret")

from database.db_engine import ONE_TIME_MIGRATIONS  # noqa: E402
from database.models.document_chunk import DocumentChunk  # noqa: E402
from database.models.document_version import DocumentVersion  # noqa: E402
from database.models.semantic_cache import SemanticCache  # noqa: E402


def _indexes(model) -> dict[str, tuple[str, ...]]:
    return {
        index.name: tuple(column.name for column in index.columns)
        for index in model.__table__.indexes
    }


class TestRetrievalIndexes(unittest.TestCase):
    def test_document_chunk_has_scope_and_ordering_composites(self):
        indexes = _indexes(DocumentChunk)
        self.assertEqual(
            indexes["ix_document_chunks_scope_version"],
            ("organization_id", "workspace_id", "version_id"),
        )
        self.assertEqual(
            indexes["ix_document_chunks_version_order"],
            ("version_id", "chunk_index", "chunk_id"),
        )

    def test_document_version_has_latest_available_composites(self):
        indexes = _indexes(DocumentVersion)
        self.assertEqual(
            indexes["ix_document_versions_latest_available"],
            ("documentId", "status", "createdAt"),
        )
        self.assertEqual(
            indexes["ix_document_versions_status_created"],
            ("status", "createdAt"),
        )

    def test_semantic_cache_has_exact_and_context_composites(self):
        indexes = _indexes(SemanticCache)
        self.assertEqual(
            indexes["ix_semantic_cache_exact"],
            ("organization_id", "workspace_id", "createdBy", "cache_key"),
        )
        self.assertEqual(
            indexes["ix_semantic_cache_context"],
            (
                "organization_id", "workspace_id", "createdBy",
                "watermark", "document_scope", "sharing_class",
            ),
        )

    def test_contextless_cache_cleanup_runs_once(self):
        names = [name for name, _ in ONE_TIME_MIGRATIONS]
        self.assertIn("clear_contextless_semantic_cache", names)
        self.assertEqual(len(names), len(set(names)))

    def test_cache_context_columns_are_present(self):
        columns = {column.name for column in SemanticCache.__table__.columns}
        self.assertTrue({
            "cache_key", "sharing_class", "document_scope",
            "history_fingerprint", "tool_config_fingerprint",
            "prompt_version", "guardrail_version", "model_version",
        } <= columns)


if __name__ == "__main__":
    unittest.main()
