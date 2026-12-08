# Characterization & known-defect regression tests

These tests were introduced by the audit program's characterization baseline
(`backend/AUDIT_AND_PLAN.md` §6, "Phase 0") and are fully additive — no
production flow is modified by anything in this package. The only file
touched outside `backend/tests/` is `backend/pyproject.toml` (+`uv.lock`),
which gained pytest as a *dev* dependency so the suite runs from `backend/`.

## What is a real application test vs. reference tooling

| File | What it is |
|---|---|
| `test_routing_and_citation_regexes.py` | Real unit tests of the deterministic routing/citation regexes in production modules (`guards`, `classifiers/base`, `agent`, `answer`, `mcp_gateway`) — frozen behavior, including labeled frozen defects. |
| `test_validation_regex_bounds.py` | Real bounds/false-positive tests for the 21 validation/PII/security regexes (§3C) and 3 Pydantic validators (§3D). |
| `test_known_defect_regressions.py` | Real regression tests against production code (`_validate_scope`, `McpServerClient._post`, `semantic_cache.lookup`, `global_exception_handler`, ...) asserting the DESIRED behavior for confirmed defects; `xfail(strict=True)` today. |
| `telemetry.py`, `scenarios.py`, `test_telemetry_harness.py`, `test_baseline_scenarios.py` | Reference/characterization tooling for the audit program: a turn telemetry recorder and scripted replays of the audited call shapes. Their tests mostly verify the instrumentation itself — except `provider_failure`, which drives the real `complete_with_resilience` retry engine. They exist so later migration work can prove call-count improvements against a reproducible baseline. |

## Existing test suite: audit outcome

The 19 pre-existing files under `backend/tests/` are **kept** (232 passing +
2 DB-gated skips before this package existed). They are real application
tests and are not superseded by the fixtures here. The baseline review did
correct these accuracy issues:

- `test_tool_args.py`: repair-helper tests are now labeled as legacy helper
  mechanics, not an execution contract — F7 requires truncated calls to be
  rejected, which stays an xfail here.
- `test_rag_guardrails.py`: the uncited-answer test asserts only the
  degraded flag, not the §5B all-sources citation list; two test names no
  longer claim provisional streaming where the assertion is silence.
- `test_semantic_cache.py`: the isolation test is named for org/workspace
  scope, and its docstring points at the F5 user/context xfail.
- `test_sql_tool.py`, `test_version_diff_service.py`: docstrings no longer
  claim to mirror retrieval's NULL-workspace behavior (that divergence is
  the F2 defect).
- `test_hybrid_retrieval.py`: added an explicit workspace-scope + parameter
  assertion alongside the org/latest-version SQL check.
- `test_integration_workspace_isolation.py`: fixed the org-B fixture label
  and added a cross-org workspace-UUID probe.
- `test_document_controller_guards.py`: added mark-safe/quarantine success
  paths and a cross-org admin check (the audit noted only guard-path tests).

Scenario tests that freeze heuristics slated for replacement are marked
`MIGRATION-RETIRE (AUDIT S1...)` in place: `test_mcp_gateway.py::
TestToolSchemaFiltering`, and in `test_rag_guardrails.py` the substantive/
greeting gate, capability gate, unified router, pipeline MCP routing and
agentic conversational-routing classes. They must be deleted or rewritten
when typed planning lands — never treated as permanent routing requirements.

## Contents

| File | Purpose |
|---|---|
| `telemetry.py` | Turn telemetry harness: provider attempts (completions + embeddings, with task/model/status/tokens/latency), DB-session and MCP-client counters, per-stage wall time, JSON baselines with reproducibility comparison. |
| `scenarios.py` | The nine audited turn shapes (document-only, follow-up, compound, MCP, hybrid, version diff, cache hit, cancellation, provider failure) as reproducible scripted traces. |
| `test_telemetry_harness.py` | Harness self-tests (counts, statuses, thread safety, baseline round-trip). |
| `test_baseline_scenarios.py` | Reproducibility gate: every scenario runs twice and must be identical modulo latency; pins the audited call shapes (compound N+3 completions, per-item diff embeddings, exact-hit probe embedding, 9/3 provider attempts). |
| `test_routing_and_citation_regexes.py` | Frozen fixtures for the 26 structured-output regex operations (§3A) — the shadow-comparison corpus for a future structured-output migration. Frozen defects are labeled in place. |
| `test_validation_regex_bounds.py` | Bounds/false-positive fixtures for the kept deterministic patterns (§3C/§3D). |
| `test_known_defect_regressions.py` | Intentionally failing regression tests for confirmed, DB-free-provable defects; each reason cites the audit failure ID. |

## Running

```powershell
cd backend
.venv\Scripts\python.exe -m pytest -q                        # full suite (green gate)
.venv\Scripts\python.exe -m pytest -q tests\characterization # this package only
```

The defect file intentionally reports `xfailed` tests — they encode desired
behavior that the current code does not have yet. When a fix lands,
`strict=True` turns the first green run into an XPASS failure; remove the
marker (and, where noted, the paired frozen fixture) in that same commit.

## Live baselines (RUN_DB_TESTS=1, operator-run, read-only)

The scripted scenarios replay the audited *shapes*. To capture live traces,
wrap the real seams with the same recorder (no production edits needed):

```python
from tests.characterization.telemetry import TurnTelemetry, RecordingGateway

tel = TurnTelemetry("live.document_only")
gateway = RecordingGateway(real_policy_gateway, tel)   # PolicyGateway seam
with tel.stage("agent.iteration.1"):
    gateway.complete(system=..., messages=..., max_tokens=..., ...)
tel.snapshot()  # -> TurnTrace; save_baseline(...) to commit a baseline artifact
```

## Audit plan mapping (reference)

Which migration phase owns each defect class and its rollout switch — the
plan's own tracking table, kept here so the xfail markers above can stay
free of plan jargon:

| Switch | Owning phase | Owner area | Gate |
|---|---|---|---|
| `scope_v2` | Phase 1 | Tenancy/isolation: chat scope, retrieval, SQL/diff/cache predicates, MCP redirect policy, safe error mapping, credit/upload integrity | Real-Postgres cross-workspace + revocation matrix |
| `turn_context_v2` | Phase 2 | AI runtime lifecycle: turn identity, per-conversation serialization, bounded executor, bridge ownership, absolute deadlines | Concurrency + cancellation + leak-count suite |
| `tools_v2` | Phase 3 | Tool execution boundary: strict typed args, quotas, idempotency, MCP protocol hardening | Fuzz + quota + replay suite |
| `structured_outputs_v2` | Phase 4 | Model I/O contracts: `TurnDecision`/`AnswerDraft`, regex migration shadow-parity against the frozen corpus | Schema/invalid-output matrix, no-invented-evidence |
| `cache_v2` | Phase 5 | Retrieval/cache/grounding: `CacheKeyV2`, one retrieval path, claim-level grounding | Scope matrix, cache isolation/freshness, recall/nDCG |
| `batched_execution_v2` | Phase 6 | Cost/latency: batched embeddings, merged compound planning, whole-turn budgets, resilience taxonomy | Call-count + p95 gates vs the baselines above |

## Deferred defect tests (DB / orchestration bound)

Not provable DB-free; each belongs to its fixing phase's `RUN_DB_TESTS=1`
suite and is listed here so the coverage claim is honest:

- **F1 (DB half)** removed-member/next-turn revocation matrix; **F2** NULL-workspace
  retrieval semantics vs `sql_tool`/version-diff/cache org-global behavior.
- **F4** direct-agentic bridge cleanup + cache-hit-before-join (leak counts).
- **F8** whole-turn deadline/cancellation of trickling SSE; **F9** unexpected
  exception bypasses failed-answer persistence; **F10** poisoned-session
  rollback in cache/history handlers.
- **F11** compound/diff sequential amplification (superseded by the call-count gates).
- **F14** credit migration cost loss, settlement double-subtract race,
  deleted-user aggregates; mark-safe/quarantine relationship; upload
  compensation; document-ready at-most-once publication.
- **F16** prewarm request-`db` capture (refactoring hazard); **F18** swallowed
  embedding failures/degraded diff caching; **F19** zero-token settlement and
  `unknown` model pricing; **F20** compound exactly-one-non-empty shortcut.

## Operator inventory (read-only, before any migration work)

The audit requires inventorying existing data that may already be affected.
Run against a snapshot/replica, never assume — recovery comes from
backups/ledger evidence only:

```sql
-- 1) Semantic-cache rows that may contain MCP/user-specific content.
--    The authorization phase will invalidate ambiguous rows; count them first.
SELECT count(*) FROM semantic_cache
WHERE response_payload::text ILIKE '%mcp%' OR response_payload::text ILIKE '%tool%';

-- 2) Legacy credit rows affected by the migration that drops cost_cents
--    (db_engine.py:58-61) — verify conversion against the ledger source
--    BEFORE any further migration runs.
SELECT count(*) FROM ai_credit_usage WHERE cost_cents IS NULL;
```
