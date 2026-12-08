# Characterization & known-defect regression tests

These tests pin current system behavior and encode known defects as
intentionally-failing regressions. They are fully additive — no production
flow is modified by anything in this package. The only file touched outside
`backend/tests/` is `backend/pyproject.toml` (+`uv.lock`), which gained
pytest as a *dev* dependency so the suite runs from `backend/`.

## What is a real application test vs reference tooling

| File | What it is |
|---|---|
| `test_routing_and_citation_regexes.py` | Real unit tests of the deterministic routing/citation regexes in production modules (`guards`, `classifiers/base`, `agent`, `answer`, `mcp_gateway`) — frozen behavior, including labeled frozen defects. |
| `test_validation_regex_bounds.py` | Real bounds/false-positive tests for the deterministic validation/PII/security regexes and the Pydantic validators. |
| `test_known_defect_regressions.py` | Real regression tests against production code (`_validate_scope`, `McpServerClient._post`, `semantic_cache.lookup`, `global_exception_handler`, ...) asserting the DESIRED behavior for confirmed defects; `xfail(strict=True)` while the defect exists. The chat-scope membership, MCP redirect, per-user cache keying and safe-error fixes have landed and their markers are gone. |
| `telemetry.py`, `scenarios.py`, `test_telemetry_harness.py`, `test_baseline_scenarios.py` | Reference/characterization tooling: a turn telemetry recorder and scripted replays of the representative call shapes. Their tests mostly verify the instrumentation itself — except `provider_failure`, which drives the real `complete_with_resilience` retry engine. They exist so later migration work can prove call-count improvements against a reproducible baseline. |

## Existing test suite

The pre-existing files under `backend/tests/` are kept — they are real
application tests and are not superseded by the fixtures here.

Scenario tests that freeze heuristics slated for replacement are marked
`MIGRATION-RETIRE (structured-output migration)` in place: in
`test_mcp_gateway.py::TestToolSchemaFiltering`, and in `test_rag_guardrails.py`
the substantive/greeting gate, capability gate, unified router, pipeline MCP
routing and agentic conversational-routing classes. They must be deleted or
rewritten when typed planning lands — never treated as permanent routing
requirements.

## Contents

| File | Purpose |
|---|---|
| `telemetry.py` | Turn telemetry harness: provider attempts (completions + embeddings, with task/model/status/tokens/latency), DB-session and MCP-client counters, per-stage wall time, JSON baselines with reproducibility comparison. |
| `scenarios.py` | The nine representative turn shapes (document-only, follow-up, compound, MCP, hybrid, version diff, cache hit, cancellation, provider failure) as reproducible scripted traces. |
| `test_telemetry_harness.py` | Harness self-tests (counts, statuses, thread safety, baseline round-trip). |
| `test_baseline_scenarios.py` | Reproducibility gate: every scenario runs twice and must be identical modulo latency; pins the current call shapes (compound N+3 completions, per-item diff embeddings, exact-hit probe embedding, 9/3 provider attempts). |
| `test_routing_and_citation_regexes.py` | Frozen fixtures for the regex operations slated for structured-output migration — the shadow-comparison corpus for that migration. Frozen defects are labeled in place. |
| `test_validation_regex_bounds.py` | Bounds/false-positive fixtures for the kept deterministic patterns and validators. |
| `test_known_defect_regressions.py` | Intentionally failing regression tests for confirmed, DB-free-provable defects; each reason cites the defect. |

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

The scripted scenarios replay the recorded *shapes*. To capture live
traces, wrap the real seams with the same recorder (no production edits
needed):

```python
from tests.characterization.telemetry import TurnTelemetry, RecordingGateway

tel = TurnTelemetry("live.document_only")
gateway = RecordingGateway(real_policy_gateway, tel)   # PolicyGateway seam
with tel.stage("agent.iteration.1"):
    gateway.complete(system=..., messages=..., max_tokens=..., ...)
tel.snapshot()  # -> TurnTrace; save_baseline(...) to commit a baseline artifact
```

## Ownership mapping (reference)

Which work area owns each defect class — kept here so the xfail markers
above can stay free of plan jargon:

| Area | Owner | Gate |
|---|---|---|
| Tenancy/isolation: chat scope, retrieval/SQL/diff/cache predicates, MCP redirect policy, safe error mapping, credit/upload integrity | Landed (see `tests/test_workspace_scope_matrix.py`, `tests/test_conversation_scope.py`, `tests/test_mcp_redirects.py`, `tests/test_safe_errors.py`, `tests/test_credits_integrity.py`, `tests/test_document_transitions.py`) | Real-Postgres cross-workspace + revocation matrix |
| AI runtime lifecycle: turn identity, per-conversation serialization, bounded executor, bridge ownership, absolute deadlines | Turn lifecycle work | Concurrency + cancellation + leak-count suite |
| Tool execution boundary: strict typed args, quotas, idempotency, MCP protocol hardening | Typed tool work | Fuzz + quota + replay suite |
| Model I/O contracts: typed decisions/answer drafts, regex migration shadow-parity against the frozen corpus | Structured-output migration | Schema/invalid-output matrix, no-invented-evidence |
| Retrieval/cache/grounding: cache-key redesign, one retrieval path, claim-level grounding | Cache/retrieval redesign | Scope matrix, cache isolation/freshness, recall/nDCG |
| Cost/latency: batched embeddings, merged compound planning, whole-turn budgets, resilience taxonomy | Batching/accounting optimization | Call-count + p95 gates vs the baselines above |

## Deferred defect tests (DB / orchestration bound)

Not provable DB-free; each belongs to the RUN_DB_TESTS=1 suite of the work
that fixes it, listed here so the coverage claim is honest:

- Turn identity / per-conversation serialization; whole-turn deadlines.
- Direct-agentic bridge cleanup + cache-hit-before-join (leak counts).
- Unexpected exception bypasses failed-answer persistence; poisoned-session
  rollback in cache/history handlers.
- Compound/diff sequential amplification (superseded by the call-count
  gates).
- Credit migration cost loss, settlement double-subtract race and
  deleted-user aggregates — landed in `tests/test_credits_integrity.py`;
  mark-safe/quarantine relationship, upload final URL and storage
  commit-failure compensation — landed in
  `tests/test_document_transitions.py`; document-ready at-most-once
  publication (the transactional outbox implementation is future
  events/infra hardening work).
- Prewarm request-`db` capture (refactoring hazard); swallowed embedding
  failures/degraded diff caching; zero-token settlement and `unknown` model
  pricing (the estimated-usage/fail-closed policy is defined in
  `services/ai/credits/service.py`; implementation belongs to the gateway
  resilience work); compound exactly-one-non-empty shortcut.

## Operator inventory (read-only, before any migration work)

Inventory existing data that may already be affected. Run against a
snapshot/replica, never assume — recovery comes from backups/ledger
evidence only:

```sql
-- 1) Semantic-cache rows that may contain MCP/user-specific content.
--    The authorization work invalidated ambiguous rows; count them first.
SELECT count(*) FROM semantic_cache
WHERE response_payload::text ILIKE '%mcp%' OR response_payload::text ILIKE '%tool%';

-- 2) Legacy credit rows affected by the migration that drops cost_cents
--    — verify conversion against the ledger source BEFORE any further
--    migration runs.
SELECT count(*) FROM ai_credit_usage WHERE cost_cents IS NULL;
```
