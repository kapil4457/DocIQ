# DocIQ

DocIQ is a **tenant-isolated document intelligence platform**: organizations upload
documents, an independent worker secures and ingests them into a vector index, and an
AI chat layer answers questions **grounded strictly in those documents** — with
citation validation, guardrails, and an evaluation harness that keeps all of it honest.

Three independently runnable services share one PostgreSQL database (with pgvector)
and one S3-compatible object store:

| Service | Role | Entry point |
|---|---|---|
| `backend/` | FastAPI API — tenancy, document registration, AI chat/RAG, MCP | `uv run uvicorn main:app --reload` |
| `document_service/` | Background worker — ClamAV scan → Docling extraction → chunking → embeddings → pgvector index | `python main.py` |
| `frontend/` | Next.js 16 app (App Router) | `npm run dev` |
| `evaluation/` | Standalone end-to-end evaluation harness (live / mock / shadow runs) | `python -m runner.main run rag_qa_core --mode live` |

> **The services never import each other.** The shared database schema and the HTTP
> API are the only contracts. Everything below is what those contracts guarantee.

---

## 1. System overview

### Backend layering

```mermaid
flowchart TB
    subgraph interface["Interface layer"]
        API["api/ — thin HTTP routers (FastAPI)"]
        DTO["dto/ — request/response contracts"]
    end
    subgraph business["Business layer"]
        SVC["services/ — handlers with ownership/scope guards"]
        AI["services/ai/ — RAG orchestration<br/>gateways/ · rag/ · guardrails/ · classifiers/"]
    end
    subgraph crosscutting["Cross-cutting layers"]
        CORE["core/ — auth, JWT, security, error mapping"]
        MW["middlewares/ — rate limiting (slowapi),<br/>SSE concurrency cap"]
    end
    subgraph persistence["Persistence layer"]
        DB["database/ — SQLAlchemy models + engine<br/>pgvector · semantic_cache"]
    end
    API --> SVC
    SVC --> AI
    SVC --> DB
    AI --> DB
    MW -.-> API
    CORE -.-> API
    CORE -.-> SVC
```

### System components

```mermaid
flowchart LR
    subgraph clients["Clients"]
        UI["Frontend<br/>Next.js 16"]
        EVAL["Evaluation harness<br/>acts as a real client"]
    end

    subgraph api["Backend (FastAPI)"]
        API["REST + SSE<br/>controllers → services"]
        RAG["RAG orchestrator<br/>agentic loop / pipeline"]
        MCPGW["MCP gateway<br/>user-connected tools"]
    end

    subgraph worker["Document service (worker)"]
        SEC["Security orchestrator<br/>ClamAV + type validators"]
        ING["Ingestion pipeline<br/>Docling → chunk → embed"]
    end

    subgraph infra["Shared infrastructure"]
        PG[("PostgreSQL + pgvector<br/>tenancy · documents · chunks<br/>audit trail")]
        OBJ[("S3-compatible storage<br/>(R2 / MinIO)")]
        MCP["User's MCP servers<br/>HTTP/SSE only"]
        LLM["LLM provider<br/>(Nebius, OpenAI-compatible)"]
    end

    UI -- "HTTPS + SSE" --> API
    EVAL -- "HTTP (like a real client)" --> API
    API --> PG
    API -- "presigned PUT/GET" --> OBJ
    API -- "OpenAI-format chat" --> LLM
    API -- "SSRF-guarded" --> MCP
    MCPGW --> MCP

    worker -- "claims leases (SQL)" --> PG
    SEC -- "downloads / uploads objects" --> OBJ
    ING -- "writes chunks + embeddings" --> PG
    ING -- "embedding API" --> LLM
```

**Key boundary rules:**

- The **worker claims jobs with leases** (`ingestion_lease_expires_at` / `security_lease_expires_at`)
  and writes results — it never calls the backend, and the backend never calls the worker.
- The **evaluation harness reads the shared Postgres read-only** for audit evidence and
  talks to the backend over HTTP exactly like the frontend does.
- The **audit trail (`chat_messages`)** is the cross-service contract for RAG: routing
  decisions, tool calls, retrieval records, and answers all persist there.

---

## 2. Document lifecycle

Every document version moves through an explicit state machine. States are columns on
`document_versions`; the worker and the API both read/write them under leases.

```mermaid
stateDiagram-v2
    [*] --> pending: upload completes
    pending --> security: worker claims security lease
    security --> security_running: ClamAV scan + validators
    security_running --> available: safe, ingestion done
    security_running --> ingesting: safe, embeddings not ready yet
    ingesting --> available: chunks indexed (pgvector)
    security_running --> quarantined: threat found / validator failed
    security_running --> security_failed: scan errored (retry w/ lease)
    ingesting --> processing_failed: extraction/embedding error (retry)
    processing_failed --> ingesting: lease retry
    quarantined --> [*]
    available --> [*]
```

**Invariants that survive any change:**

- A version is never visible to RAG retrieval unless it is `available`.
- Security scanning precedes extraction: no file is parsed before it is declared safe.
- Leases make the worker horizontally scalable and crash-safe: a lease that expires
  returns the version to the claimable pool.
- Document deletion cascades: workspace delete → conversations + documents + chunks.

---

## 3. RAG request pipeline

Per user message, `RagOrchestrator.answer_query` (`backend/services/ai/rag/orchestrator.py`)
runs a fixed sequence. Routing judgment lives in the **model**; safety lives in **code**.

```mermaid
flowchart TB
    MSG["user message"] --> PERSIST1["persist user message<br/>(crash-safe audit first)"]
    PERSIST1 --> SHORT{"deterministic short-circuit?<br/>(greeting, capability question)"}
    SHORT -- yes --> CONV["conversational reply<br/>(no provider call)"]
    SHORT -- no --> HIST["history: verbatim recent turns<br/>+ cached older-turn summary"]

    HIST --> MODE{"RAG_MODE"}
    MODE -- "agentic" --> AGENT["agent loop IS the router:<br/>model picks per turn<br/>search_documents / query_data /<br/>list_documents / compare_document_versions /<br/>reply_conversationally / ask_user / submit_answer"]
    MODE -- "pipeline" --> ROUTER["one unified router call:<br/>standalone question + intent + compound flag<br/>(fails open to document_qa)"]

    AGENT --> GATE{"grounding gate"}
    GATE -- "zero-source plain-text answer" --> FORCE["refused → forced search"]
    GATE -- ok --> CITES

    ROUTER --> COMPOUND{"compound question?"}
    COMPOUND -- yes --> DECOMP["decompose → answer parts → synthesize"]
    COMPOUND -- no --> RETR["embed (RAG_EMBEDDING_MODEL)<br/>→ retrieve (tenant-scoped SQL)<br/>→ generate"]

    DECOMP --> CITES["parse [n] citations"]
    RETR --> CITES

    CITES --> VALIDATE["validate citations in code:<br/>model cannot cite what it never saw"]
    VALIDATE --> REPLACE["replace ungrounded not-found statements<br/>with the canned reply"]
    REPLACE --> PERSIST2["persist: RETRIEVAL + TOOL_CALL/TOOL_RESULT<br/>(agentic) + ANSWER audit rows"]
    PERSIST2 --> SSE["SSE stream to the client"]
```

**Invariants enforced in code, never in the model:**

| Invariant | Where |
|---|---|
| Tenant scoping in retrieval SQL (`organization_id` filter + latest `available` version per document) | `retrieval.py` — model-supplied `document_ids` can only *narrow* within the org |
| Citation validation (`_extract_citations`, `_strip_and_validate`) | `agent.py` / `orchestrator.py` |
| Guard regexes only pull messages **toward** retrieval, never toward a conversational answer | `guards.py` |
| Only `GatewayError` is caught; every turn persists user message + failed answer row | orchestrator error path |
| History fetch reads only `QUERY`/`ANSWER` rows — tool/retrieval rows never pollute future context | `history.py` |

---

## 4. Agentic loop (the model is the router)

```mermaid
sequenceDiagram
    participant U as User (SSE)
    participant O as Orchestrator
    participant A as Agent loop
    participant G as Gateway (provider seam)
    participant DB as Postgres (audit)

    U->>O: message (stream)
    O->>DB: persist QUERY row
    O->>A: run_turn(history, tools)
    loop bounded tool loop (hard iteration cap)
        A->>G: complete(messages, tools)
        G-->>A: tool_calls or text
        alt tool call
            A->>A: dispatch (search_documents, query_data, ...)
            A->>DB: TOOL_CALL + TOOL_RESULT rows
        else submit_answer
            A->>A: strip [n] markers, validate against retrieved pool
        end
    end
    A-->>O: AgentTurnResult(answer, citations, steps)
    O->>DB: persist RETRIEVAL + ANSWER rows
    O-->>U: SSE events (step, done)
```

The **provider seam** (`services/ai/gateways/`) is a `BaseGateway` ABC with a registry
keyed by `AI_GATEWAY_PROVIDER` (Nebius, and a scripted `mock` for evaluation).
`complete()` accepts OpenAI-format `tools`/`tool_choice` — the agentic loop depends on it.

---

## 5. Ingestion pipeline (worker)

The worker owns security → extraction → chunking → embeddings → indexing. The full
decision-point-by-decision-point map lives in
[`document_service/PIPELINE_FLOW.md`](document_service/PIPELINE_FLOW.md); the condensed version:

```mermaid
flowchart LR
    subgraph stage1["Stage 1 — Security"]
        CLAIM1["claim lease"] --> SCAN["ClamAV scan<br/>+ per-type validators<br/>(pdf/docx/xlsx/csv/md/html/img)"]
        SCAN -- clean --> MARK1["security_passed"]
        SCAN -- dirty --> Q["quarantined"]
    end

    subgraph stage2["Stage 2 — Ingestion"]
        CLAIM2["claim lease"] --> CLASS["classify pages<br/>(visual/manual/digital)"]
        CLASS --> EXTRACT["Docling primary parse<br/>(vision/OCR fallback where needed)"]
        EXTRACT --> CANON["CanonicalDocument<br/>(elements, tables, provenance)"]
        CANON --> CHUNK["Structural chunker<br/>tables chunked INLINE in reading order<br/>small tables carry heading + lead-in context"]
        CHUNK --> MINCHUNK{"len >= MIN_CHUNK_CHARS?"}
        MINCHUNK -- no --> DROP["dropped (noise floor,<br/>counted in metrics)"]
        MINCHUNK -- yes --> PII["PII redaction + secrets scan"]
        PII --> EMBED["embed (Qwen / local model)"]
        EMBED --> INDEX["write document_chunks<br/>(embedding + tenant scoping)"]
    end
```

**Known-good behaviors pinned by tests:** table chunks appear inline in reading order
(not text-first-then-tables), multi-row table headers merge correctly, and a short
lead-in paragraph directly before a table merges into the table chunk instead of being
dropped by the noise floor.

---

## 6. Tenancy & authorization model

```mermaid
flowchart TB
    ORG["Organization"] --> WS1["Workspace A"]
    ORG --> WS2["Workspace B"]
    ORG --> USERS["Users (roles)"]
    USERS -- "membership" --> WS1
    USERS -- "membership" --> WS2
    WS1 --> DOCS1["Documents (scoped)"]
    WS2 --> DOCS2["Documents (scoped)"]
    DOCS1 --> CH1["document_chunks<br/>workspace_id + organization_id"]
    DOCS2 --> CH2["document_chunks<br/>workspace_id + organization_id"]
    CONV["Conversations<br/>per-user, owner-checked"] --> SCOPE["retrieval scope =<br/>conversation's org + workspace"]
    SCOPE --> CH1
    SCOPE --> CH2
```

- Requests flow `api/` (thin routers) → `services/` (ownership/scope guards) →
  `database/models/` + `dto/`. App errors map to HTTP codes in `core/exception_handler.py`.
- Conversations are per-user and owner-checked; retrieval scope comes from the
  conversation's org/workspace — never from model output.
- Caching must stay scope-blind: no workspace-authorized data is ever cached across scopes.

---

## 7. Evaluation harness

A standalone service that talks to the backend over HTTP (like a real client) and reads
the shared database **read-only** for audit evidence. See
[`evaluation/README.md`](evaluation/README.md) for the full guide.

```mermaid
flowchart TB
    subgraph modes["Run modes"]
        LIVE["live<br/>real model, real retrieval"]
        MOCK["mock<br/>scripted gateway, $0"]
        SHADOW["shadow<br/>score production audit rows"]
    end

    subgraph flow["Suite execution (live)"]
        BOOT["bootstrap eval org"] --> GROUP["group cases by doc-set"]
        GROUP --> WS["one workspace per group<br/>(isolation between doc sets)"]
        WS --> PRE["upload goldens<br/>→ wait available (preflight)"]
        PRE --> CASES["sequential cases:<br/>conversation → SSE turn → trace read"]
        CASES --> SCORE["scorers:<br/>deterministic (fast) + ragas/G-Eval (judge)"]
        SCORE --> REPORT["report: results.json / summary.json / report.html"]
        REPORT --> GATE{"--gate<br/>vs pinned baseline (same mode,<br/>same dataset version)"}
    end

    LIVE --> flow
    MOCK --> SEED["same seeding as live<br/>+ scripted gateway responses<br/>judge-backed scorers disabled (zero-cost)"]
    SEED --> SCORE
    SHADOW --> AUDIT["pair each QUERY with its ANSWER,<br/>faithfulness on real chunk text"]
```

**What each mode proves (and doesn't):**

| Mode | Proves | Does NOT prove |
|---|---|---|
| `mock` | Code handles known model responses (guardrails, termination, citations). Zero cost. | Model quality — never counts as evidence |
| `live` | Real model decisions on the controlled dataset | Real-traffic distribution |
| `shadow` | Drift/integrity over production rows | Correctness (needs reference/human) |

Scoring discipline: scorers distinguish bool from graded scores; a required metric that
was **never evaluated** (missing dep, missing judge key) marks the case `incomplete`
instead of pass; mock and live baselines are pinned separately; and a cost budget
(`EVAL_MAX_COST_USD`) is enforced per case across the whole run.

---

## 8. Configuration matrix

Everything is env-driven; each service loads its own `.env` (copy the `.env.example`):

| Area | Backend | Document service | Evaluation |
|---|---|---|---|
| LLM provider | `AI_GATEWAY_PROVIDER` (+ key/base URL) | — | `EVAL_JUDGE_*` (separate judge model) |
| Embeddings | `RAG_EMBEDDING_MODEL`, `RAG_EMBEDDING_DIMENSIONS` | `EMBEDDING_PROVIDER`, `VECTOR_DIMENSION` | — |
| Routing | `RAG_MODE` (agentic/pipeline), `RAG_ROUTER` | — | recorded in `run_meta` |
| Storage | `R2_*` (or `R2_ENDPOINT_URL` for any S3-compatible store) | shares the same store | — |
| MCP | `MCP_ALLOW_LOOPBACK` (dev/eval only) | — | `EVAL_ENABLE_MCP_CASES` |
| Noise floor | `RAG_MIN_CHUNK_CHARS` | `MIN_CHUNK_CHARS` (keep in sync) | — |
| Eval budget | — | — | `EVAL_MAX_COST_USD` |

⚠️ **The embedding model + dimension MUST match between ingestion and query.** A
mismatch fails at query time, not at config time.

---

## 9. Quickstart

```bash
# 1. Backend API
cd backend
cp .env.example .env          # fill in DB, storage, LLM creds
uv run uvicorn main:app --reload

# 2. Document service worker (separate venv, separate process)
cd document_service
pip install -r requirements.txt
python main.py

# 3. Frontend
cd frontend
npm run dev

# 4. Prove it end-to-end (optional, zero-cost)
cd evaluation
uv sync
cp .env.example .env
python -m runner.main run small_talk --mode mock   # 2/2 pass, $0.00
```

Tests: `backend` → `uv run python -m unittest discover -s tests -v` ·
`document_service` → `python -m unittest discover -s tests -t . -v` (from repo root) ·
`evaluation` → `PYTHONPATH=. python -m unittest discover -s tests -v` (from `evaluation/`).
CI runs all four, plus an end-to-end mock evaluation job.
