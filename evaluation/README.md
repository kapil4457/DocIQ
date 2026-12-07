# DocuSama Evaluation Pipeline

Standalone end-to-end evaluation service. Talks to the backend over HTTP
(like a real client), reads the shared Postgres **read-only** for audit
evidence, and scores everything deterministically where possible.

> **Architecture overview with diagrams** (system components, RAG pipeline,
> model gateway, credits, guardrails): see the [root README](../README.md).
> Backend reference: [`../backend/README.md`](../backend/README.md).

**Boundary rule:** never imports backend/document_service code; never writes
to DocuSama tables. Its only writes are its own `reports/`, `goldens/`,
`datasets/`, and the eval org it creates (named `_eval-*`).

The DB credentials in `.env` should be a **dedicated least-privilege
read-only role** (`SELECT` on the audit/chat/chunk tables only) outside
local development — not the `postgres` superuser.

## Setup

```bash
cd evaluation
uv sync                 # creates .venv (ragas, deepeval, httpx, ...)
copy .env.example .env  # fill in credentials
```

Required env:
- `EVAL_API_TOKEN` — a pre-minted super-admin access token, OR
- `EVAL_SUPER_ADMIN_EMAIL` + `EVAL_SUPER_ADMIN_PASSWORD`
- `EVAL_JUDGE_API_KEY` — judge model key (separate from the database-configured RAG gateway)

The first run bootstraps a dedicated `_eval-<id>` organization via the API
and stores its admin credentials in `.eval_state.json` (git-ignored).

## Generate goldens + datasets

```bash
python -m generators.make_synthetic_docs   # synthetic corpus + manifest
python -m generators.make_golden_sets      # 12 suites / 36 cases (JSONL)
```

## Run

```bash
.venv/Scripts/python -m runner.main run rag_qa_core --mode live   # single suite
.venv/Scripts/python -m runner.main run all --mode live           # everything
.venv/Scripts/python -m runner.main run all --gate                # PR gate (mock)
.venv/Scripts/python -m runner.main run small_talk --mode mock --strict # require every case to pass
.venv/Scripts/python -m runner.main shadow --hours 24             # production replay
.venv/Scripts/python -m runner.main pin rag_qa_core               # pin baseline (reviewed runs only!)
```

`--strict` is intended for CI: it exits nonzero for an empty suite or any
failed, errored, skipped, or incomplete case. `--fail-on-errors` only rejects
case errors and is not a full-suite success gate.

Reports land in `reports/<timestamp>/<suite>/` (results.json, summary.json,
report.html).

## Run modes — what each proves

| Mode | Proves | Does NOT prove |
|---|---|---|
| `mock` | Code handles known model responses (guardrails, termination, citations). Zero cost. | Model quality. Never counts as evidence. |
| `live` | Real model decisions on the controlled dataset. | Real-traffic distribution. |
| `shadow` | Drift/integrity over production rows. NOT correctness. | Correctness (needs reference/human). |
| `replay` | Scorers are stable. | Anything new. |

## Prerequisites per suite

- All live suites need the backend running + a **document-service worker**
  (ingestion preflight waits for versions to become `available`).
- `mcp_tools` needs the local mock MCP server + the eval user's MCP config:
  ```bash
  .venv/Scripts/python -m runner.main mcp-setup
  # backend must run with MCP_ALLOW_LOOPBACK=true (documented dev exemption)
  # and an operator-owned read-only allowlist, then be restarted:
  # RAG_MCP_READ_ONLY_TOOLS=http://127.0.0.1:8971/mcp::mock_echo,http://127.0.0.1:8971/mcp::mock_lookup
  export EVAL_ENABLE_MCP_CASES=1
  ```
- Judge-based metrics (ragas/G-Eval) need `EVAL_JUDGE_API_KEY`; without it
  they are skipped (never failed).
- The backend's **semantic cache** must be bypassed for honest benchmarks:
  run the backend with `RAG_CACHE_BYPASS=true` (the eval records the flag in
  `run_meta.semantic_cache_bypass` so a cached benchmark can't hide).

## Cost discipline

Every run records prompt/completion tokens per case (from audit rows) and
judge usage. `EVAL_MAX_COST_USD` is a hard stop. Run the Phase-1 pilot to
calibrate real per-metric costs before setting budgets.

## What mock scores are (and are not)

Mock mode (AI_GATEWAY_PROVIDER=mock) exercises the application code under
scripted model responses — the same invariants the unit tests pin, end-to-end
over HTTP. **Mock scores are never evidence of model quality.** Live and
shadow runs are the model-quality evidence.
