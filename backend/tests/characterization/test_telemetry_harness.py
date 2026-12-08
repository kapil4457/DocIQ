"""Telemetry harness self-tests.

Prove the harness measures what the characterization baselines require
before any evidence is trusted from it: provider attempts (completions
and embeddings), token sums, statuses (success/error/cancelled), DB session
and MCP client counters, per-stage wall time, thread safety, and the
save/load/compare baseline round-trip.

DB-free, provider-free.
"""

from __future__ import annotations

import json
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from services.ai.gateways.base import (  # noqa: E402
    GatewayCancelled,
    GatewayError,
    GenerationResult,
)
from tests.characterization.telemetry import (  # noqa: E402
    EmbeddingRecorder,
    ProviderAttempt,
    RecordingGateway,
    ScriptedGateway,
    TurnTelemetry,
    attempt_dict,
    compare_traces,
    load_baseline,
    save_baseline,
)


def _result(text="ok", *, prompt=100, completion=50, tool_calls=None):
    return GenerationResult(text=text, model="m", provider="scripted",
                             prompt_tokens=prompt, completion_tokens=completion,
                             tool_calls=tool_calls)


def _kwargs(task="generation"):
    return {
        "system": "s", "messages": [{"role": "user", "content": "q"}],
        "max_tokens": 64, "temperature": 0.0, "timeout": 5.0,
        "model": None, "task": task,
    }


class TestStagesAndCounters(unittest.TestCase):
    def test_stage_records_latency_and_order(self):
        tel = TurnTelemetry("s")
        with tel.stage("router"):
            pass
        with tel.stage("answer.generate"):
            pass
        trace = tel.snapshot()
        self.assertEqual([s.name for s in trace.stages], ["router", "answer.generate"])
        for stage in trace.stages:
            self.assertGreaterEqual(stage.latency_ms, 0.0)

    def test_attempts_attach_to_their_stage(self):
        tel = TurnTelemetry("s")
        with tel.stage("agent.iteration.1"):
            RecordingGateway(ScriptedGateway([_result()]), tel).complete(**_kwargs())
        with tel.stage("embed.cache_probe"):
            EmbeddingRecorder(lambda texts: [[0.1]], tel)("q")
        trace = tel.snapshot()
        by_name = {s.name: s for s in trace.stages}
        self.assertEqual(by_name["agent.iteration.1"].attempts[0].kind, "completion")
        self.assertEqual(by_name["embed.cache_probe"].attempts[0].kind, "embedding")

    def test_db_and_mcp_counters(self):
        tel = TurnTelemetry("s")
        with tel.stage("persist.query"):
            tel.record_db_session_opened()
        with tel.stage("mcp.discovery"):
            tel.record_mcp_client_opened()
            tel.record_mcp_client_closed()
        totals = tel.snapshot().totals
        self.assertEqual(totals["db_sessions_opened"], 1)
        self.assertEqual(totals["mcp_clients_opened"], 1)
        self.assertEqual(totals["mcp_clients_closed"], 1)

    def test_unscoped_records_are_kept_visible(self):
        tel = TurnTelemetry("s")
        tel.record_attempt(ProviderAttempt(stage="(unscoped)", kind="completion"))
        trace = tel.snapshot()
        self.assertEqual(trace.totals["provider_attempts"], 1)
        self.assertEqual(trace.stages[0].name, "(unscoped)")


class TestRecordingGateway(unittest.TestCase):
    def test_success_records_tokens_tools_and_latency(self):
        tel = TurnTelemetry("s")
        with tel.stage("agent.iteration.1"):
            RecordingGateway(
                ScriptedGateway([_result(prompt=340, completion=90,
                                          tool_calls=[{"id": 1}, {"id": 2}])]),
                tel,
            ).complete(**_kwargs(), tools=[{"type": "function"}])
        attempt = tel.snapshot().stages[0].attempts[0]
        self.assertEqual(attempt.status, "success")
        self.assertEqual(attempt.prompt_tokens, 340)
        self.assertEqual(attempt.completion_tokens, 90)
        self.assertEqual(attempt.tools_offered, 1)
        self.assertEqual(attempt.tool_calls, 2)
        self.assertGreaterEqual(attempt.latency_ms, 0.0)

    def test_provider_error_recorded_and_reraised(self):
        tel = TurnTelemetry("s")
        inner = ScriptedGateway([GatewayError("boom")])
        with self.assertRaises(GatewayError):
            RecordingGateway(inner, tel).complete(**_kwargs())
        attempt = tel.snapshot().stages[0].attempts[0]
        self.assertEqual(attempt.status, "error:GatewayError")
        self.assertEqual(tel.snapshot().totals["failed_attempts"], 1)

    def test_cancellation_recorded_and_reraised(self):
        tel = TurnTelemetry("s")
        with self.assertRaises(GatewayCancelled):
            RecordingGateway(
                ScriptedGateway([GatewayCancelled("stop")]), tel
            ).complete(**_kwargs())
        self.assertEqual(tel.snapshot().totals["cancelled_attempts"], 1)


class TestEmbeddingRecorder(unittest.TestCase):
    def test_single_text_and_batch_shapes(self):
        tel = TurnTelemetry("s")
        embed = EmbeddingRecorder(lambda texts: [[0.1]], tel)
        with tel.stage("a"):
            embed("one text")
        with tel.stage("b"):
            embed(["t1", "t2", "t3"])
        trace = tel.snapshot()
        self.assertEqual(trace.totals["embedding_calls"], 2)
        self.assertEqual(trace.totals["embedding_texts"], 4)

    def test_failure_recorded_and_reraised(self):
        tel = TurnTelemetry("s")
        def broken(_texts):
            raise RuntimeError("embed down")
        with self.assertRaises(RuntimeError):
            EmbeddingRecorder(broken, tel)(["t"])
        self.assertEqual(tel.snapshot().totals["failed_attempts"], 1)


class TestThreadSafety(unittest.TestCase):
    def test_concurrent_recording_keeps_exact_counts(self):
        tel = TurnTelemetry("s")

        def worker():
            for _ in range(50):
                tel.record_attempt(
                    ProviderAttempt(stage="concurrent", kind="completion")
                )

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(tel.snapshot().totals["provider_attempts"], 400)


class TestBaselinePersistence(unittest.TestCase):
    def test_roundtrip_save_load(self):
        tel = TurnTelemetry("roundtrip")
        with tel.stage("router"):
            RecordingGateway(ScriptedGateway([_result(prompt=10, completion=5)]), tel).complete(
                **_kwargs()
            )
        trace = tel.snapshot()
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.json"
            save_baseline(trace, str(path))
            loaded = load_baseline(str(path))
        self.assertEqual(loaded["schema"], "characterization.turntrace/1")
        self.assertEqual(loaded["scenario"], "roundtrip")
        self.assertEqual(loaded["totals"]["completions"], 1)
        self.assertEqual(
            loaded["stages"][0]["attempts"][0],
            attempt_dict(trace.stages[0].attempts[0]),
        )
        # to_dict is JSON-serializable end to end.
        json.dumps(trace.to_dict())

    def test_compare_traces_reproducible_ignoring_latency(self):
        tel = TurnTelemetry("s")
        with tel.stage("router"):
            RecordingGateway(ScriptedGateway([_result()]), tel).complete(**_kwargs())
        a = tel.snapshot().to_dict()
        b = tel.snapshot().to_dict()
        self.assertEqual(compare_traces(a, b), [])

    def test_compare_traces_flags_real_divergence(self):
        a = {"stages": [{"name": "router", "attempts": [{"status": "success"}]}]}
        b = {"stages": [{"name": "router", "attempts": [{"status": "error:GatewayError"}]}]}
        diffs = compare_traces(a, b)
        self.assertEqual(len(diffs), 1)
        self.assertIn("status", diffs[0])

    def test_latency_fields_do_not_mask_call_count_divergence(self):
        a = {"stages": [{"name": "s", "latency_ms": 1.0, "attempts": [{"latency_ms": 5.0}]}]}
        b = {"stages": [{"name": "s", "latency_ms": 9.0, "attempts": []}]}
        diffs = compare_traces(a, b)
        self.assertTrue(any("attempts" in d for d in diffs))


if __name__ == "__main__":
    unittest.main()
