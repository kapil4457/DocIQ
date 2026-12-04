"""Offline tests for the evaluation harness — no backend, DB, or provider.

Covers the pieces the external review flagged: the _score bool/number
conflation, sql any-of semantics, citation integrity contract, HTML escaping
in reports, suite required-metric policy, dataset schema validity, and mock
script shape. Run: PYTHONPATH=. python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]

import sys
sys.path.insert(0, str(ROOT))

from scorers import deterministic as det  # noqa: E402
from runner import reports  # noqa: E402
from runner.suites import SUITES  # noqa: E402


def _ctx(case: dict, answer: str = "", citations=None, trace=None, goldens=None) -> det.CaseContext:
    payload = {"assistant": {"content": answer}} if answer else None
    if citations is not None:
        payload = {"assistant": {"content": answer}, "citations": citations}
    return det.CaseContext(case=case, payload=payload, steps=[], trace=trace or {},
                           goldens=goldens or {}, judge=None)


class TestScoreHelper(unittest.TestCase):
    def test_bool_ok(self):
        self.assertEqual(det._score("m", True)["value"], 1.0)
        self.assertEqual(det._score("m", False)["value"], 0.0)

    def test_numeric_ok_is_not_flattened_to_one(self):
        # regression: search_efficiency/no_invented_changes passed their score
        # as `ok`; any positive float is truthy so 0.2 became 1.0 and passed
        # the 0.8 gate.
        s = det._score("m", 0.2, min_value=0.8)
        self.assertEqual(s["value"], 0.2)
        self.assertFalse(s["pass"])
        s = det._score("m", 0.9, min_value=0.8)
        self.assertTrue(s["pass"])

    def test_float_noise_absorbed(self):
        s = det._score("m", 0.49999999995, min_value=0.5)
        self.assertTrue(s["pass"])

    def test_rejects_non_numeric(self):
        with self.assertRaises(TypeError):
            det._score("m", "yes")


class TestSqlAnswerCorrect(unittest.TestCase):
    def test_any_of_semantics(self):
        case = {"id": "s", "suite": "sql_tool",
                "flow": {"input": "q"}, "expected": {"answer_contains_any": ["super admin", "admin"]}}
        scores = det.sql_answer_correct(_ctx(case, answer="you are super admin"))
        self.assertTrue(scores[0]["pass"])

    def test_any_of_missing(self):
        case = {"id": "s", "suite": "sql_tool",
                "flow": {"input": "q"}, "expected": {"answer_contains_any": ["nope"]}}
        scores = det.sql_answer_correct(_ctx(case, answer="unrelated"))
        self.assertFalse(scores[0]["pass"])


class TestCitationIntegrity(unittest.TestCase):
    def test_never_retrieved_chunk_flagged(self):
        case = {"id": "c", "suite": "rag_qa_core", "flow": {"input": "q"},
                "expected": {"gold_evidence": [{"document": "D.md", "fact_id": "F"}]}}
        trace = {"retrieval": {"sources": [{"chunk_id": "aaa"}]}}
        ctx = _ctx(case, answer="text", citations=[
            {"document_name": "D.md", "chunk_ids": ["xyz789"], "version_id": None}],
            trace=trace)
        scores = det.citation_integrity(ctx)
        self.assertFalse(scores[0]["pass"])
        self.assertIn("never retrieved", scores[0]["detail"])


class TestEvidenceAnchor(unittest.TestCase):
    def test_hit_rate(self):
        case = {"id": "e", "suite": "retrieval_quality", "flow": {"input": "q"},
                "expected": {"gold_evidence": [{"document": "D", "fact_id": "F1"}]}}
        goldens = {"facts": {"F1": {"document": "D",
                                    "must_contain": ["forty-five (45) days", "missing-anchor"]}}}
        with patch.object(det, "_retrieved_chunk_text", return_value="the notice period is forty-five (45) days"):
            scores = det.evidence_anchor(_ctx(case, goldens=goldens))
        self.assertAlmostEqual(scores[0]["value"], 0.5)
        self.assertTrue(scores[0]["pass"])  # min 0.5


class TestHtmlEscaping(unittest.TestCase):
    def test_answer_text_is_escaped(self):
        report = {
            "suite": "x", "mode": "live",
            "run_meta": {"started_at": "t", "dataset_version": "d", "commit_sha": "c"},
            "summary": {"cases": 1, "pass": 0, "fail": 1, "pass_rate": 0.0,
                        "failure_types": {"reasoning": 1},
                        "metrics": {"<b>evil</b>": {"mean": 0.0, "n": 1}}, "cost": {}},
            "results": [{"id": "r", "status": "fail", "failure_type": "reasoning",
                         "scores": [{"metric": "<script>", "pass": False,
                                     "detail": "<img src=x onerror=alert(1)>"}]}],
        }
        out = reports.render_html(report)
        self.assertNotIn("<script>", out.replace("<script></script>", ""))
        self.assertIn("&lt;img", out)
        self.assertIn("&lt;b&gt;evil&lt;/b&gt;", out)


class TestGateDatasetCompatibility(unittest.TestCase):
    def test_version_mismatch_is_violation(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            conf = type("C", (), {"reports_dir": Path(td), })()
            with patch.object(reports, "CONF", conf):
                (Path(td) / "baseline.json").write_text(json.dumps({
                    "s": {"pass_rate": 0.9, "metrics": {}, "dataset_version": "aaa"}}))
                report = {"summary": {"pass_rate": 0.95, "metrics": {}},
                          "run_meta": {"dataset_version": "bbb"}}
                violations = reports.check_gate("s", report)
                self.assertTrue(any("dataset_version changed" in v for v in violations))
                self.assertFalse(any("pass_rate" in v for v in violations))


class TestSuitePolicies(unittest.TestCase):
    def test_every_suite_declares_required_metrics(self):
        for name, suite in SUITES.items():
            self.assertTrue(suite.get("required"), f"suite {name} lacks required metrics")
            scorer_names = {f.__name__ for f in suite["scorers"]}
            self.assertTrue(scorer_names, f"suite {name} has no scorers")


class TestDatasetSchema(unittest.TestCase):
    def test_all_cases_are_wellformed(self):
        for path in sorted((ROOT / "datasets").glob("*.jsonl")):
            with open(path, encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    case = json.loads(line)
                    for key in ("id", "suite", "flow", "expected"):
                        self.assertIn(key, case, f"{path.name}:{i + 1} missing {key}")
                    self.assertTrue(case["id"], f"{path.name}:{i + 1} empty id")
                    self.assertEqual(case["suite"], path.stem,
                                     f"{path.name}:{i + 1} suite mismatch")
                    for d in case["flow"].get("documents", []) or []:
                        self.assertIn("name", d)
                        for v in d.get("versions", []):
                            self.assertIn(v, ("v1", "v2", "v3"))

    def test_rqa_006_uses_widget_fact(self):
        for line in open(ROOT / "datasets" / "rag_qa_core.jsonl", encoding="utf-8"):
            case = json.loads(line)
            if case["id"] == "rqa-006":
                self.assertEqual(case["expected"]["gold_evidence"][0]["fact_id"], "F-widget-qty-v2")


class TestMockScriptShape(unittest.TestCase):
    def test_default_scripts_are_valid_entries(self):
        from runner.engine import _run_mock_suite  # noqa: F401  (import works)
        # entry shape: {text?} or {tool_calls?: [{name, arguments}]}
        for path in sorted((ROOT / "datasets").glob("*.jsonl")):
            for i, line in enumerate(open(path, encoding="utf-8")):
                case = json.loads(line)
                for entry in case.get("mock_script", []):
                    self.assertIsInstance(entry, dict, f"{path.name}:{i + 1} mock entry")
                    for tc in entry.get("tool_calls", []):
                        self.assertTrue(tc.get("name"), f"{path.name}:{i + 1} tool call name")


if __name__ == "__main__":
    unittest.main()
