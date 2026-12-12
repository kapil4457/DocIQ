"""Baseline scenarios: the reproducible characterization corpus.

Every recorded turn shape (document-only, follow-up, compound, MCP, hybrid,
version diff, cache hit, cancellation, provider failure) is replayed twice
through the telemetry harness (scripted, DB-free) and the two traces must be
identical modulo latency fields. The per-scenario call-shape assertions pin
the CURRENT optimized amplification:

  - compound:            2 completions (router + one synthesis) and one
    embedding batch for all subquestions (plus the cache probe).
  - version_diff:        ONE batched embedding call for the whole semantic
    pass (at most two bounded round-trips by contract).
  - cache_hit:           an exact hit needs ZERO embedding calls.
  - provider_failure:   the REAL resilience engine produces 9 provider
    attempts for a non-light completion (3 candidates x (1+2 retries)) and
    3 for a light one (recorded provider-attempt amplification).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.characterization import scenarios  # noqa: E402
from tests.characterization.telemetry import compare_traces, load_baseline, save_baseline  # noqa: E402


@pytest.fixture(autouse=True)
def _zero_retry_backoff(monkeypatch):
    """Scripted failure baselines must not actually sleep between retries."""
    monkeypatch.setenv("RAG_GATEWAY_RETRY_BASE_S", "0")


ALL_SCENARIO_NAMES = [
    "document_only",
    "follow_up",
    "compound",
    "mcp",
    "hybrid",
    "version_diff",
    "cache_hit",
    "cancellation",
    "provider_failure",
]


@pytest.mark.parametrize("name", ALL_SCENARIO_NAMES)
def test_scenario_is_reproducible(name):
    first = scenarios.SCENARIOS[name]()
    second = scenarios.SCENARIOS[name]()
    assert compare_traces(first.to_dict(), second.to_dict()) == [], (
        f"scenario {name!r} is not reproducible"
    )


def test_scenario_catalog_matches_recorded_turn_list():
    assert sorted(scenarios.SCENARIOS) == sorted(ALL_SCENARIO_NAMES)


def test_document_only_shape():
    totals = scenarios.document_only().totals
    assert totals["completions"] == 2          # router + answer
    assert totals["embedding_calls"] == 1      # cache probe
    assert totals["db_sessions_opened"] == 1   # QUERY persistence


def test_follow_up_shape():
    totals = scenarios.follow_up().totals
    assert totals["completions"] == 2
    assert totals["embedding_calls"] == 1


def test_compound_shape():
    totals = scenarios.compound().totals
    # Router + ONE synthesis; all subquestions embed in ONE batch (plus the
    # cache probe). No per-subquery draft completions.
    assert totals["completions"] == 2
    assert totals["embedding_calls"] == 2
    assert totals["embedding_texts"] == 4


def test_mcp_shape():
    trace = scenarios.mcp()
    totals = trace.totals
    assert totals["mcp_clients_opened"] == 1
    assert totals["mcp_clients_closed"] == 1   # the real path leaks clients; the scripted shape closes
    assert totals["completions"] == 2
    assert totals["tool_calls"] == 1


def test_hybrid_shape():
    totals = scenarios.hybrid().totals
    assert totals["completions"] == 2
    assert totals["tool_calls"] == 2           # one document search + one MCP tool
    assert totals["embedding_calls"] == 1      # search embedding


def test_version_diff_uses_one_batched_embedding_call():
    totals = scenarios.version_diff().totals
    # 8 unique texts → ONE batched provider call, never one call per text.
    assert totals["embedding_calls"] == 1
    assert totals["embedding_texts"] == 8
    assert totals["completions"] == 1
    assert totals["completions"] == 1


def test_cache_hit_pays_no_probe_embedding():
    totals = scenarios.cache_hit().totals
    # The exact-context lookup runs before any embedding.
    assert totals["completions"] == 0
    assert totals["embedding_calls"] == 0
    assert totals["db_sessions_opened"] == 1


def test_cancellation_shape():
    trace = scenarios.cancellation()
    totals = trace.totals
    assert totals["completions"] == 1
    assert totals["cancelled_attempts"] == 1
    assert totals["provider_attempts"] == 2


def test_provider_failure_amplification_generation():
    totals = scenarios.provider_failure("generation").totals
    # 3 candidates x (1 + 2 retries) = 9 attempts before failing.
    assert totals["provider_attempts"] == 9
    assert totals["completions"] == 0
    assert totals["failed_attempts"] == 9


def test_provider_failure_amplification_light():
    totals = scenarios.provider_failure("light").totals
    # Light tasks retry nothing: 1 attempt per candidate = 3.
    assert totals["provider_attempts"] == 3


def test_provider_failure_amplification_routing():
    totals = scenarios.provider_failure("routing").totals
    # Routing tasks retry nothing either (fail-open beats same-model
    # retries): 1 attempt per candidate = 3.
    assert totals["provider_attempts"] == 3
    assert totals["failed_attempts"] == 3


def test_baseline_artifact_roundtrip(tmp_path):
    trace = scenarios.document_only()
    path = tmp_path / "document_only.json"
    save_baseline(trace, str(path))
    loaded = load_baseline(str(path))
    assert loaded["schema"] == "characterization.turntrace/1"
    assert loaded["scenario"] == "document_only"
    assert loaded["totals"]["completions"] == 2
