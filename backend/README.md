# DocIQ Backend

FastAPI backend for DocIQ: tenancy (organizations / workspaces / users), document
registration, and the AI chat layer (RAG) over ingested documents — with an explicit
layered architecture, a policy gateway for every model call, real-dollar AI credit
budgeting, and request-level protections.

> **Architecture overview with diagrams** (system components, RAG pipeline, model
> gateway, credits, guardrails): see the [root README](../README.md).
> **Document ingestion pipeline** lives in [`../document_service`](../document_service) —
> see its [PIPELINE_FLOW.md](../document_service/PIPELINE_FLOW.md) for the full flow reference.

## Layered structure

```
backend/
├── main.py                  # FastAPI app, router registration, middleware wiring
├── api/                     # INTERFACE layer — thin HTTP routers (chat, documents,
│   │                        #   workspaces, users, orgs, MCP, consumption, ai-credits)
│   └── ...
├── dto/                     # CONTRACTS — Pydantic request/response models
├── services/                # BUSINESS layer — handlers with ownership/scope guards
│   ├── chat_service.py      # conversation CRUD + RAG turn orchestration
│   ├── mcp_service.py       # MCP config validation + SSRF-guarded connections
│   └── ai/                  # AI domain
│       ├── gateway/         # MODEL GATEWAY: task-based selection, retries +
│       │                    #   fallback chains, credit enforcement (policy.py)
│       ├── gateways/        # provider seam: BaseGateway ABC + Nebius + mock adapters
│       ├── rag/             # orchestrator, agentic loop, retrieval, history,
│       │                    #   guards, semantic cache, answer synthesis
│       ├── guardrails/      # input injection screen + output PII egress filter
│       ├── credits/         # allocation, ledger, pricing, enforcement, rollups
│       ├── classifiers/     # intent classification (Jev primary, LLM fallback)
│       └── config.py        # all RAG/AI env settings (load_dotenv runs at import)
├── core/                    # CROSS-CUTTING: auth deps, JWT, security, error mapping
├── middlewares/             # rate limiting (slowapi) + SSE concurrency cap
├── database/                # PERSISTENCE — SQLAlchemy models + engine (+ migrations)
├── scripts/                 # bootstrap utilities (seed_super_admin for CI/eval)
└── utils/                   # logger, object storage (R2/S3-compatible client)
```

**Layer rule:** `api/` → `services/` → `database/`; `core/` and `middlewares/` are
cross-cutting; `dto/` is referenced by both interface and business layers.

## AI chat (RAG)

One loop per user message — full flow diagram in the [root README](../README.md):

```
persist query → INPUT guardrail (injection screen) → deterministic short-circuits
  → history (verbatim + cached summary) → semantic cache probe
  → routing (RAG_MODE):
      agentic  — the agent loop IS the router (tool calls; grounding gate;
                 guards safety net)
      pipeline — unified router call → compound gate → embed → retrieve → generate
  → OUTPUT guardrail (PII egress) → citation validation (in code)
  → persist RETRIEVAL + TOOL_CALL/TOOL_RESULT + ANSWER audit rows → SSE stream
```

Key invariants (details in the root README): tenant scoping lives in retrieval SQL;
citations are validated in code; the guardrail screens only refuse/mask, never route;
a required-but-skipped metric in evaluation is `incomplete`, never a pass.

## Model gateway & AI credits

- Every model call goes through `PolicyGateway`: task-based model selection
  (`generation` / `routing` / `light` / `embedding`), per-candidate retries with
  backoff, and cross-provider fallback chains (`RAG_MODEL_<TASK>`, `RAG_FALLBACK_<TASK>`).
- **1 credit = 1 US cent**, priced per `provider:model` from `RAG_MODEL_PRICES` and
  locked into `ai_credit_usage` at call time. Ingestion embedding spend is ledgered by
  the worker (attributed to the uploader). Budgets are per-member (org super admin
  sets them); exhaustion refuses the call with **402**.
- The **semantic cache** (pgvector, watermark-staled) replays grounded answers;
  `RAG_CACHE_BYPASS=true` keeps evaluation honest.

## Request protections

- **Rate limiting** (slowapi): per-user window on `/chat/*`, per-IP on auth endpoints,
  per-user SSE concurrency cap — 429 with `Retry-After`; the UI shows a countdown banner.
- **Guardrails**: prompt-injection screen on user input; PII egress filter on answers.
  Both deterministic and config-gated (`RAG_GUARDRAILS_*`).

## Endpoints (selected)

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/chat/conversations` | create a conversation (workspace scope optional) |
| POST | `/chat/conversations/{id}/messages/stream` | SSE RAG turn (rate-limited, concurrency-capped) |
| PUT | `/organization/{org}/ai-credits/{user}` | set a member's monthly AI budget (org super admin) |
| GET | `/organization/{org}/ai-credits/timeseries` | org monthly spend by category (org super admin) |
| GET | `/ai-credits/me` | own balance + spend history |
| GET | `/health` | liveness + dependency checks |

## Configuration

See [.env.example](.env.example). Key invariants:

- `RAG_EMBEDDING_DIMENSIONS` must equal the `document_chunks.embedding` column
  dimension and the ingestion-side model — mismatch fails fast at startup.
- `RAG_MODE=agentic` is the default router; `RAG_ROUTER=unified|legacy` applies to
  pipeline mode only.
- Intent misses fail open to `document_qa` — wrong routing is always the safe
  kind of wrong.

## Running

```bash
uv sync
uv run uvicorn main:app --reload        # or: uv run fastapi dev main.py
uv run python -m unittest discover -s tests -v          # DB-free unit tests
RUN_DB_TESTS=1 uv run python -m unittest ...            # + real-Postgres integration tests
```
