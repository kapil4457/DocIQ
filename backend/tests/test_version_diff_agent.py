"""Agent-loop integration test for the compare_document_versions tool."""

import unittest
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai.config import AIConfig
from services.ai.rag.agent import AgenticRagService
from services.ai.tokens import PromptBudget

# Shared fixtures: robust to both discovery modes (package vs top-level).
try:
    from tests.test_rag_guardrails import _result, _submit_args, _tool_call, _chunk
    from tests.test_mcp_gateway import _FakeRecordingGateway, _RecordingRetrieval
except ImportError:  # top-level discovery
    from test_rag_guardrails import _result, _submit_args, _tool_call, _chunk  # type: ignore
    from test_mcp_gateway import _FakeRecordingGateway, _RecordingRetrieval  # type: ignore


class _FakeSession:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TestCompareVersionsTool(unittest.TestCase):
    def test_tool_flows_through_loop(self):
        import services.version_diff.service as svc

        captured = {}

        def fake_compare(db, organization_id, document_ref, from_version=None,
                         to_version=None, scope=None, embed_fn=None,
                         workspace_id=None, document_ids=None):
            captured.update({
                "document_ref": document_ref, "from": from_version,
                "to": to_version, "scope": scope,
            })
            return {
                "document": "Supplier Agreement",
                "summary": {"added": 1, "removed": 0, "modified": 1, "moved": 0, "tables_changed": 0},
                "added": [{"text_excerpt": "New arbitration clause", "version": "v2"}],
                "modified": [{"old_text": "30 days", "new_text": "45 days"}],
            }

        orig = svc.compare_versions
        svc.compare_versions = fake_compare
        try:
            gateway = _FakeRecordingGateway([
                _result(tool_calls=[_tool_call("compare_document_versions", {
                    "document_ref": "Supplier Agreement",
                    "from_version": "previous",
                    "to_version": "latest",
                    "scope": ["termination"],
                })]),
                _result(tool_calls=[_tool_call("submit_answer", _submit_args(
                    "The termination notice changed from 30 to 45 days and "
                    "an arbitration clause was added.",
                    evidence_call_ids=["tc_1"],
                ))]),
            ])
            retrieval = _RecordingRetrieval()
            retrieval.db_session_factory = lambda: _FakeSession()
            config = AIConfig()
            result = AgenticRagService(
                config=config, gateway=gateway, retrieval=retrieval, history=SimpleNamespace(),
            ).run_turn(
                conversation=SimpleNamespace(organization_id="o", workspace_id=None, user_id="u"),
                recent_turns=[], older_summary="",
                standalone="What changed between versions of the supplier agreement?",
                budget=PromptBudget.resolve(config), document_ids=None,
                query="What changed between versions of the supplier agreement?",
            )
        finally:
            svc.compare_versions = orig

        self.assertEqual(result.answer.startswith("The termination notice changed"), True)
        # tool audit rows persisted
        audit = [s for s in result.steps if s["metadata"].get("tool") == "compare_document_versions"]
        self.assertEqual(len(audit), 2)  # TOOL_CALL + TOOL_RESULT
        self.assertEqual(captured["document_ref"], "Supplier Agreement")
        self.assertEqual(captured["scope"], ["termination"])
        # the model saw the structured diff data (final mutated message list)
        sent_messages = gateway.complete_calls[0]["messages"]
        self.assertTrue(
            any("DIFF DATA BEGIN" in (m.get("content") or "") for m in sent_messages),
            "the diff data must be delivered to the model",
        )
        self.assertTrue(any("New arbitration clause" in (m.get("content") or "") for m in sent_messages))
        # the tool schema is registered
        names = {t["function"]["name"] for t in gateway.complete_calls[0]["tools"]}
        self.assertIn("compare_document_versions", names)

    def test_error_is_recoverable_not_fatal(self):
        import services.version_diff.service as svc
        from core.exception_handler import NotFoundError

        orig = svc.compare_versions
        svc.compare_versions = lambda *a, **k: (_ for _ in ()).throw(NotFoundError("Document 'X' not found"))
        try:
            gateway = _FakeRecordingGateway([
                _result(tool_calls=[_tool_call("compare_document_versions", {"document_ref": "X"})]),
                _result(tool_calls=[_tool_call("ask_user", {
                    "question": "Which document do you mean?",
                    "reason": "missing_target",
                    "partial_answer": "",
                })]),
            ])
            retrieval = _RecordingRetrieval()
            retrieval.db_session_factory = lambda: _FakeSession()
            config = AIConfig()
            result = AgenticRagService(
                config=config, gateway=gateway, retrieval=retrieval, history=SimpleNamespace(),
            ).run_turn(
                conversation=SimpleNamespace(organization_id="o", workspace_id=None, user_id="u"),
                recent_turns=[], older_summary="", standalone="what changed?",
                budget=PromptBudget.resolve(config), document_ids=None,
                query="what changed?",
            )
        finally:
            svc.compare_versions = orig

        self.assertEqual(result.needs_info, "Which document do you mean?")


if __name__ == "__main__":
    unittest.main()
