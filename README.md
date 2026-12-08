# DocuSama

DocuSama is a **tenant-isolated document intelligence platform**: organizations upload
documents, an independent worker secures and ingests them into a vector index, and an
AI chat layer answers questions **grounded strictly in those documents** — with citation
validation, guardrails, and an evaluation harness that keeps all of it honest.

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
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#f8fafc","primaryTextColor":"#0f172a","primaryBorderColor":"#94a3b8","lineColor":"#64748b","secondaryColor":"#e2e8f0","tertiaryColor":"#ffffff","clusterBkg":"#f8fafc","clusterBorder":"#cbd5e1","fontSize":"13px"}}}%%
flowchart TB
    subgraph interface["Interface layer"]
        API["api/ — thin HTTP routers (FastAPI)"]
        DTO["dto/ — request/response contracts"]
    end
    subgraph business["Business layer"]
        SVC["services/ — handlers with ownership/scope guards"]
        AI["services/ai/ — RAG orchestration<br/>gateway/ · rag/ · guardrails/ · credits/"]
    end
    subgraph crosscutting["Cross-cutting layers"]
        CORE["core/ — auth, JWT, security, error mapping"]
        MW["middlewares/ — rate limiting, SSE concurrency cap"]
    end
    subgraph persistence["Persistence layer"]
        DB[("database/ — SQLAlchemy models + engine<br/>pgvector · semantic_cache · credit ledger")]
    end
    API --> SVC
    SVC --> AI
    SVC --> DB
    AI --> DB
    API --> DTO
    SVC --> DTO
    MW -.->|"wraps every request"| API
    CORE -.->|"used by"| API
    CORE -.-> SVC
```

### System components

```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#f8fafc","primaryTextColor":"#0f172a","primaryBorderColor":"#94a3b8","lineColor":"#64748b","secondaryColor":"#e2e8f0","tertiaryColor":"#ffffff","clusterBkg":"#f8fafc","clusterBorder":"#cbd5e1","fontSize":"13px"}}}%%
flowchart LR
    subgraph clients["Clients"]
        UI["Frontend<br/>Next.js 16"]
        EVAL["Evaluation harness<br/>acts as a real client"]
    end
    subgraph api["Backend (FastAPI)"]
        API["REST + SSE<br/>api/ → services/"]
        RAG["RAG orchestrator<br/>agentic loop / pipeline"]
        MCPGW["MCP gateway<br/>user-connected tools"]
    end
    subgraph worker["Document service (worker)"]
        SEC["Security orchestrator<br/>ClamAV + type validators"]
        ING["Ingestion pipeline<br/>Docling → chunk → embed"]
    end
    subgraph infra["Shared infrastructure"]
        PG[("PostgreSQL + pgvector<br/>tenancy · documents · chunks<br/>audit trail · credit ledger")]
        OBJ[("S3-compatible storage<br/>(R2 / MinIO)")]
        MCP["User's MCP servers<br/>HTTP/SSE only"]
        LLM["LLM APIs<br/>(OpenAI-compatible)"]
    end
    UI -- "HTTPS + SSE" --> API
    EVAL -- "HTTP (like a real client)" --> API
    API --> RAG
    RAG -- "task-selected, retried, fallback-chained" --> LLM
    API --> PG
    API -- "presigned PUT/GET" --> OBJ
    API -- "SSRF-guarded" --> MCPGW
    MCPGW --> MCP
    SEC -- "claims leases (SQL)" --> PG
    SEC -- "downloads / uploads objects" --> OBJ
    ING -- "writes chunks + embeddings<br/>+ ingestion credit rows" --> PG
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
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#f8fafc","primaryTextColor":"#0f172a","primaryBorderColor":"#94a3b8","lineColor":"#64748b","fontSize":"13px"}}}%%
stateDiagram-v2
    direction TB
    [*] --> pending: upload completes
    pending --> security: worker claims security lease
    security --> security_running: ClamAV scan + validators
    security_running --> available: safe + chunks indexed (pgvector)
    security_running --> ingesting: safe, embeddings not ready yet
    ingesting --> available: chunks indexed
    security_running --> quarantined: threat found / validator failed
    security_running --> security_failed: scan errored
    security_failed --> security: lease retry
    ingesting --> processing_failed: extraction/embedding error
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
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#f8fafc","primaryTextColor":"#0f172a","primaryBorderColor":"#94a3b8","lineColor":"#64748b","secondaryColor":"#e2e8f0","clusterBkg":"#f8fafc","clusterBorder":"#cbd5e1","fontSize":"13px"}}}%%
flowchart TB
    classDef decision fill:#eff6ff,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a;
    classDef failure fill:#fef2f2,stroke:#dc2626,stroke-width:1.5px,color:#7f1d1d;
    classDef store fill:#faf5ff,stroke:#7c3aed,stroke-width:1.5px,color:#4c1d95;
    classDef done fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#14532d;

    MSG["user message"] --> PERSIST1["persist user message<br/>(crash-safe audit first)"]
    PERSIST1 --> INGUARD{"input guardrail:<br/>prompt-injection screen<br/>(deterministic, zero-cost)"}
    INGUARD -- "injection detected" --> REFUSE["canned refusal<br/>+ violations in audit metadata"]
    INGUARD -- clean --> HIST["history: verbatim recent turns<br/>+ cached older-turn summary"]
    HIST --> CACHE{"semantic cache probe<br/>exact match → cosine hit;<br/>watermark-staled"}
    CACHE -- hit --> REPLAY["replay cached answer<br/>+ stored citations/sources<br/>(flagged cache_hit)"]
    CACHE -- miss --> MODE{"RAG_MODE"}
    MODE -- agentic --> AGENT["agent loop IS the router:<br/>evidence tools + reply_conversationally · ask_user ·<br/>submit_answer (typed AnswerDraft blocks)"]
    MODE -- pipeline --> ROUTER["typed router call:<br/>strict TurnDecision (standalone question +<br/>intent + source + subqueries; fails open)"]
    ROUTER --> INTENT{"closed intent?<br/>(capability · inventory · self profile)"}
    INTENT -- yes --> CONV["code-rendered reply<br/>(presentation is a code contract)"]
    INTENT -- no --> COMPOUND{"subqueries?"}
    COMPOUND -- yes --> DECOMP["retrieve all parts → generate once → synthesize"]
    COMPOUND -- no --> RETR["embed → retrieve (tenant-scoped)<br/>→ generate"]
    AGENT --> GATE{"typed submit gate"}
    GATE -- "no evidence reference" --> FORCE["refused: one evidence nudge<br/>(chunk id / executed tool_call_id required)"]
    FORCE --> AGENT
    GATE -- grounded --> OUTGUARD["output guardrail:<br/>PII egress filter (mask/flag)<br/>+ leak detection"]
    DECOMP --> OUTGUARD
    RETR --> OUTGUARD
    OUTGUARD --> CITES["render validated AnswerDraft blocks<br/>(citations from block chunk ids)"]
    CITES --> VALIDATE{"blocks grounded?<br/>(validated in code)"}
    VALIDATE -- "ungrounded block" --> REPLACE["drop the block; an empty draft<br/>becomes the canned not_found reply"]
    VALIDATE -- ok --> STORE
    REPLACE --> STORE{"cache a grounded answer?"}
    STORE -- yes --> STORED["store payload + sources<br/>stamped with the workspace watermark"]
    STORE -- no --> PERSIST2
    STORED --> PERSIST2
    REPLAY --> PERSIST2
    PERSIST2["persist audit rows:<br/>RETRIEVAL + TOOL_CALL/TOOL_RESULT (agentic)<br/>+ ANSWER + credit ledger rows"]
    CONV --> PERSIST2
    REFUSE --> PERSIST2
    PERSIST2 --> SSE["SSE stream to the client"]
    class INGUARD,CACHE,MODE,INTENT,COMPOUND,GATE,VALIDATE,STORE decision
    class REFUSE failure
    class PERSIST2 store
    class SSE done
```

**Invariants enforced in code, never in the model:**

| Invariant | Where |
|---|---|
| Tenant scoping in retrieval SQL (`organization_id` filter + latest `available` version per document) | `retrieval.py` — model-supplied `document_ids` can only *narrow* within the org |
| Answer grounding (`AnswerDraft` blocks cite `document_chunk_ids` / `evidence_call_ids`) | `agent.py` / `answer.py` — refs are validated against chunks actually shown and tools actually executed; ungrounded blocks never render |
| Deterministic screens never route | `guardrails/` — input screens REFUSE and output screens MASK/FLAG; routing is the typed model decision |
| Only `GatewayError` is caught; every turn persists user message + failed answer row | orchestrator error path |
| History fetch reads only `QUERY`/`ANSWER` rows — tool/retrieval rows never pollute future context | `history.py` |
| The semantic cache is tenant-scoped unconditionally and staled by a document watermark — an answer can't outlive its evidence | `semantic_cache.py` |

---

## 3b. Model gateway — task selection, resilience, credits

Every model call goes through one seam: `PolicyGateway` (`services/ai/gateway/policy.py`),
which wraps the provider adapters behind the same `BaseGateway` interface.

```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#f8fafc","primaryTextColor":"#0f172a","primaryBorderColor":"#94a3b8","lineColor":"#64748b","clusterBkg":"#f8fafc","clusterBorder":"#cbd5e1","fontSize":"13px"}}}%%
flowchart TB
    classDef decision fill:#eff6ff,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a;
    classDef failure fill:#fef2f2,stroke:#dc2626,stroke-width:1.5px,color:#7f1d1d;
    classDef done fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#14532d;
    classDef store fill:#faf5ff,stroke:#7c3aed,stroke-width:1.5px,color:#4c1d95;

    CALL["model call<br/>task = generation | routing | light | embedding"] --> CHAIN["candidate chain from the database:<br/>organization task chain<br/>→ default gateway catalog"]
    CHAIN --> CTX{"AI request context set?<br/>(orchestrator sets org + user<br/>per turn via contextvar)"}
    CTX -- "yes" --> EST{"reserve this attempt's estimate:<br/>prompt estimate + output cap<br/>fits the member's monthly budget?"}
    CTX -- "no (cron / worker / probe)" --> TRY
    EST -- "yes" --> TRY
    EST -- "no" --> D402["402 AiCreditsExhausted<br/>(UI shows the credits banner)"]
    TRY{"one provider attempt"}
    TRY -- "transient failure<br/>(429 / timeout / 5xx)" --> BACKOFF["exponential backoff<br/>RAG_GATEWAY_MAX_RETRIES per candidate"]
    BACKOFF --> EST
    TRY -- "candidate exhausted" --> NEXT{"more candidates<br/>in the chain?"}
    NEXT -- yes --> EST
    NEXT -- "no — all failed" --> GERR["GatewayError with every<br/>attempt's reason<br/>(orchestrator degrades per its paths)"]
    TRY -- success --> LEDGER["ledger write:<br/>task · provider · model · tokens ·<br/>cost_cents (price locked at call time)"]
    LEDGER --> RESULT["result back to the caller"]
    class CTX,EST,TRY,NEXT decision
    class D402,GERR failure
    class LEDGER store
    class RESULT done
```

**Task → model mapping** is managed in Platform Admin. Organization task
chains select models from the database catalog; unconfigured tasks use the
active default gateway's eligible catalog models. The query embedding model
is fixed in `backend/services/ai/config.py` because changing it changes the
vector space:

| Task | Serves | Chain |
|---|---|---|
| `generation` | agentic loop, answer synthesis | Organization chain / default gateway catalog |
| `routing` | pipeline router / query rewrite | Organization chain / default gateway catalog |
| `light` | chit-chat replies, history summaries | Organization chain / default gateway catalog |
| `embedding` | query embedding | `backend/services/ai/config.py`; dimension is configured separately |

---

## 3c. AI credits — real-dollar budgeting with two spend categories

**Unit: 1 credit = 1 US cent.** Prices are USD per 1M tokens (confirmed
Nebius pricing), keyed `provider:model`; fallback calls bill the provider
that actually served the call. Cost is locked into the ledger at call time —
later price changes never rewrite history.

| Model | Input /1M | Output /1M |
|---|---|---|
| Qwen3-30B-A3B-Instruct-2507 (primary) | $0.10 | $0.30 |
| gpt-oss-120b | $0.15 | $0.60 |
| GLM-5.3-Flash | $0.15 | $0.50 |
| Qwen3-Embedding-8B | $0.02 | — |

```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#f8fafc","primaryTextColor":"#0f172a","primaryBorderColor":"#94a3b8","lineColor":"#64748b","clusterBkg":"#f8fafc","clusterBorder":"#cbd5e1","fontSize":"13px"}}}%%
flowchart TB
    classDef decision fill:#eff6ff,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a;
    classDef failure fill:#fef2f2,stroke:#dc2626,stroke-width:1.5px,color:#7f1d1d;
    classDef store fill:#faf5ff,stroke:#7c3aed,stroke-width:1.5px,color:#4c1d95;
    classDef done fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#14532d;

    subgraph spend["Where spend comes from"]
        W["Ingestion (worker)<br/>embedding pass per document"]
        P["Response (backend)<br/>every gateway call"]
    end
    LEDGER[("ai_credit_usage<br/>append-only · period YYYY-MM ·<br/>cost_micros locked at call time")]
    W -->|"task=ingestion<br/>attributed to the uploader"| LEDGER
    P -->|"task=generation · routing · light · embedding<br/>attributed to the conversation owner"| LEDGER
    LEDGER --> ALLOC[("ai_credit_allocations<br/>monthly budget in cents<br/>per member (org admin sets)")]
    ALLOC --> BAL{"balance = allocation −<br/>current-period usage − active reservations<br/>(resets on the 1st — no cron)"}
    BAL -- "remaining ≥ per-attempt estimate" --> CALL["atomically reserve this attempt<br/>then call provider once"]
    CALL -->|"attempt outcome: ledger actual usage<br/>and release this attempt's hold"| LEDGER
    BAL -- "remaining ≤ 0 or < estimate" --> BLOCK["402 refused<br/>UI shows the credits banner"]
    LEDGER --> AUDIT[("ai_credit_allocation_history<br/>every budget change: who · when ·<br/>new value · previous value")]
    LEDGER --> STATS["stats in two categories<br/>ingestion | response<br/>member level + org level<br/>(charging basis: seats × per-member usage)"]
    class BAL decision
    class LEDGER,AUDIT,ALLOC store
    class BLOCK failure
    class CALL,STATS done
```

- **Monthly reset on the 1st**: the balance is computed from the current UTC
  period, so no cron is needed and past months stay intact for billing.
- **Concurrent calls**: provider requests reserve estimated spend under an
  allocation-row lock; successful ledger writes replace the hold atomically.
- **Over-budget**: an admin lowering a budget below spent usage clamps
  enforcement to 0 but the ledger keeps the overage — displayed as
  "over by $X".
- **Audit trail**: `ai_credit_allocation_history` records every budget
  change (who, when, new value, previous value) in the same transaction as
  the change itself; `ai_credit_usage` is the consumption ledger.
- **Where you see it**: member → Settings (budget/spent/remaining by
  category + stacked monthly chart); org super admin → My Organization →
  AI credits (per-member allocations + usage table by category + org spend
  chart, the charging basis: seats × per-member usage).

---

## 4. Agentic loop (the model is the router)

```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#f8fafc","primaryTextColor":"#0f172a","primaryBorderColor":"#94a3b8","lineColor":"#64748b","fontSize":"13px"}}}%%
sequenceDiagram
    autonumber
    participant U as User (SSE)
    participant O as Orchestrator
    participant A as Agent loop
    participant G as PolicyGateway
    participant DB as Postgres (audit + ledger)

    U->>O: message (stream)
    O->>DB: persist QUERY row
    O->>A: run_turn(history, tools)
    loop bounded tool loop (hard iteration cap)
        A->>G: complete(task=generation)
        G->>G: credit estimate-gate + ledger
        G-->>A: tool_calls or text
        alt tool call
            A->>A: dispatch (search_documents, query_data, …)
            A->>DB: TOOL_CALL + TOOL_RESULT rows
        else submit_answer
            A->>A: validate block refs (chunk ids / executed tool_call_ids);
            A->>A: render only grounded blocks, else the not_found reply
        end
    end
    A-->>O: AgentTurnResult(answer, citations, steps)
    O->>DB: persist RETRIEVAL + ANSWER rows
    O-->>U: SSE events (step, done)
```

The **provider seam** (`services/ai/gateways/`) is a `BaseGateway` ABC backed by a
generic OpenAI-compatible adapter. Gateway URLs, encrypted API keys, and
provider names are managed in the Platform Admin UI and stored in the database.
A scripted `mock` gateway is reserved for evaluation.
`complete()` accepts OpenAI-format `tools`/`tool_choice` — the agentic loop depends on it.

---

## 5. Ingestion pipeline (worker)

The worker owns security → extraction → chunking → embeddings → indexing. The full
decision-point-by-decision-point map lives in
[`document_service/PIPELINE_FLOW.md`](document_service/PIPELINE_FLOW.md); the condensed version:

```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#f8fafc","primaryTextColor":"#0f172a","primaryBorderColor":"#94a3b8","lineColor":"#64748b","clusterBkg":"#f8fafc","clusterBorder":"#cbd5e1","fontSize":"13px"}}}%%
flowchart LR
    classDef decision fill:#eff6ff,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a;
    classDef failure fill:#fef2f2,stroke:#dc2626,stroke-width:1.5px,color:#7f1d1d;
    classDef done fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#14532d;
    classDef store fill:#faf5ff,stroke:#7c3aed,stroke-width:1.5px,color:#4c1d95;

    subgraph stage1["Stage 1 — Security"]
        CLAIM1["claim lease"] --> SCAN["ClamAV scan<br/>+ per-type validators"]
        SCAN -- clean --> MARK1["security_passed"]
        SCAN -- dirty --> Q["quarantined"]
    end
    subgraph stage2["Stage 2 — Ingestion"]
        CLAIM2["claim lease"] --> CLASS["classify pages<br/>(visual / manual / digital)"]
        CLASS --> EXTRACT["Docling primary parse<br/>(vision/OCR fallback where needed)"]
        EXTRACT --> CANON["CanonicalDocument<br/>(elements, tables, provenance)"]
        CANON --> CHUNK["Structural chunker<br/>tables chunked INLINE in reading order<br/>small tables carry heading + lead-in context"]
        CHUNK --> MINCHUNK{"len ≥ MIN_CHUNK_CHARS?"}
        MINCHUNK -- no --> DROP["dropped (noise floor,<br/>counted in metrics)"]
        MINCHUNK -- yes --> PII["PII redaction + secrets scan"]
        PII --> EMBED["embed (Qwen / local model)"]
        EMBED --> INDEX["write document_chunks<br/>(embedding + tenant scoping)"]
        INDEX --> LEDGER["credit ledger row:<br/>task=ingestion, cost from the<br/>provider:model price table,<br/>attributed to the uploader"]
    end
    MARK1 --> CLAIM2
    Q --> DONE1["version blocked from retrieval"]
    DROP --> INDEX
    class MINCHUNK decision
    class Q,DROP failure
    class MARK1,INDEX,LEDGER store
    class DONE1 done
```

**Known-good behaviors pinned by tests:** table chunks appear inline in reading order
(not text-first-then-tables), multi-row table headers merge correctly, and a short
lead-in paragraph directly before a table merges into the table chunk instead of being
dropped by the noise floor.

**Boundary note:** the ingestion ledger write goes through raw SQL against the shared
`ai_credit_usage` table — the worker never imports backend code; the schema is the
contract.

---

## 5b. Request protections — rate limiting & guardrails

Two cross-cutting layers protect every request before it reaches the RAG
pipeline (and the answer before it leaves):

```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#f8fafc","primaryTextColor":"#0f172a","primaryBorderColor":"#94a3b8","lineColor":"#64748b","clusterBkg":"#f8fafc","clusterBorder":"#cbd5e1","fontSize":"13px"}}}%%
flowchart LR
    classDef decision fill:#eff6ff,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a;
    classDef failure fill:#fef2f2,stroke:#dc2626,stroke-width:1.5px,color:#7f1d1d;
    classDef done fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#14532d;

    REQ["request"] --> RL{"slowapi limits<br/>per-USER window on /chat/*<br/>(JWT-resolved; invalid tokens → IP)<br/>per-IP window on auth endpoints"}
    RL -- "over limit" --> R429["429 + Retry-After<br/>(UI shows the rate-limit banner)"]
    RL -- ok --> CONC{"SSE stream?"}
    CONC -- yes --> CAP{"per-user concurrency cap<br/>(threading semaphore;<br/>slot released in the generator's<br/>finally — never leaked)"}
    CONC -- no --> ROUTE["api/ → services/"]
    CAP -- "cap exceeded" --> R429
    CAP -- "slot acquired" --> ROUTE
    ROUTE --> ING{"input guardrail:<br/>prompt-injection screen"}
    ING -- "injection" --> REFUSE["canned refusal<br/>(audited with violation names)"]
    ING -- clean --> RAG["RAG pipeline"]
    RAG --> OUT["output guardrail:<br/>PII egress filter (mask | flag | off)<br/>+ leak detection"]
    OUT --> RES["response + SSE"]
    class RL,CONC,CAP,ING,OUT decision
    class R429,REFUSE failure
    class RES done
```

- **slowapi** (the standard FastAPI rate-limiting library) enforces
  per-route limits; `RATE_LIMIT_STORAGE_URI=redis://...` makes the same
  limits multi-instance with zero code change.
- **Guardrails invariant**: the deterministic screens never make routing
  judgments — input screens may only REFUSE (canned reply, persisted and
  audited with violation names), output screens may only MASK or FLAG.

---

## 6. Tenancy & authorization model

```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#f8fafc","primaryTextColor":"#0f172a","primaryBorderColor":"#94a3b8","lineColor":"#64748b","clusterBkg":"#f8fafc","clusterBorder":"#cbd5e1","fontSize":"13px"}}}%%
flowchart TB
    classDef decision fill:#eff6ff,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a;
    classDef store fill:#faf5ff,stroke:#7c3aed,stroke-width:1.5px,color:#4c1d95;

    ORG["Organization"] --> WS1["Workspace A"]
    ORG --> WS2["Workspace B"]
    ORG --> USERS["Users (roles)"]
    USERS -- membership --> WS1
    USERS -- membership --> WS2
    WS1 --> DOCS1["Documents (scoped)"]
    WS2 --> DOCS2["Documents (scoped)"]
    DOCS1 --> CH1[("document_chunks<br/>workspace_id + organization_id")]
    DOCS2 --> CH2[("document_chunks<br/>workspace_id + organization_id")]
    CONV["Conversations<br/>per-user, owner-checked"] --> SCOPE{"retrieval scope =<br/>conversation's org + workspace"}
    SCOPE --> CH1
    SCOPE --> CH2
    class SCOPE decision
    class CH1,CH2 store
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
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#f8fafc","primaryTextColor":"#0f172a","primaryBorderColor":"#94a3b8","lineColor":"#64748b","clusterBkg":"#f8fafc","clusterBorder":"#cbd5e1","fontSize":"13px"}}}%%
flowchart TB
    classDef decision fill:#eff6ff,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a;
    classDef failure fill:#fef2f2,stroke:#dc2626,stroke-width:1.5px,color:#7f1d1d;
    classDef done fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#14532d;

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
        CASES --> SCORE["scorers: deterministic (fast)<br/>+ ragas / G-Eval (judge, disabled in mock)"]
        SCORE --> REPORT["report: results.json · summary.json · report.html<br/>+ required-metric completeness<br/>(skipped required metric → incomplete)"]
        REPORT --> GATE{"--gate vs pinned baseline<br/>(same mode · same dataset version)"}
        GATE -- "pass" --> PASS["gate green"]
        GATE -- "regression or incomplete cases" --> VIOL["violations listed<br/>(non-zero exit)"]
    end
    LIVE --> BOOT
    MOCK --> SEED["same seeding as live<br/>+ scripted gateway responses<br/>judge-backed scorers disabled (zero-cost)"]
    SEED --> SCORE
    SHADOW --> AUDIT["pair each QUERY with its ANSWER,<br/>faithfulness on real chunk text"]
    AUDIT --> REPORT
    class GATE decision
    class VIOL failure
    class PASS done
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

Runtime settings are env-driven; AI gateways and model catalogs are managed in
the database. Each service loads its own `.env` (copy the `.env.example`):

| Area | Backend | Document service | Evaluation |
|---|---|---|---|
| LLM provider | Platform Admin > AI Gateways (DB) | — | `AI_GATEWAY_PROVIDER=mock` for mock mode; `EVAL_JUDGE_*` for judge |
| Model gateway | Per-organization chains in Platform Admin (DB) | — | recorded in `run_meta` |
| AI credits | Model catalog prices (DB) | Worker-specific `RAG_MODEL_PRICES` (keep aligned manually) | — |
| Embeddings | `backend/services/ai/config.py`, `RAG_EMBEDDING_DIMENSIONS` | `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `VECTOR_DIMENSION` | — |
| Routing | `RAG_MODE` (agentic/pipeline); pipeline mode makes one typed router call per turn | - | recorded in `run_meta` |
| Storage | `R2_*` (or `R2_ENDPOINT_URL` for any S3-compatible store) | shares the same store | — |
| MCP | `RAG_MCP_TOOL_POLICY`, `RAG_MCP_READ_ONLY_TOOLS`, `MCP_ALLOW_LOOPBACK` (dev/eval only) | — | `EVAL_ENABLE_MCP_CASES` |
| Noise floor | `RAG_MIN_CHUNK_CHARS` | `MIN_CHUNK_CHARS` (keep in sync) | — |
| Rate limiting | `RATE_LIMIT_*` (slowapi; `RATE_LIMIT_STORAGE_URI=redis://...` for multi-instance) | — | — |
| Guardrails | `RAG_GUARDRAILS_*` (input injection, output PII mask/flag) | — | — |
| Semantic cache | `RAG_SEMANTIC_CACHE_*`, `RAG_CACHE_BYPASS` (eval honesty) | — | — |
| Eval budget | — | — | `EVAL_MAX_COST_USD` |

⚠️ **The embedding model + dimension MUST match between ingestion and query.** A
mismatch fails at query time, not at config time.

---

## 8b. MCP — connecting external tools

Users connect MCP servers per-account (Settings → MCP in the UI, or the API);
servers are HTTP/SSE only, validated against SSRF rules.

Sample MCP config (as stored per user) — five real servers:

```json
{
  "mcpServers": {
    "context7": {
      "url": "https://mcp.context7.com/mcp",
      "transport": "http"
    },
    "deepwiki": {
      "url": "https://mcp.deepwiki.com/mcp",
      "transport": "http"
    },
    "ms-learn": {
      "url": "https://learn.microsoft.com/api/mcp",
      "transport": "sse"
    },
    "huggingface": {
      "url": "https://huggingface.co/mcp",
      "transport": "http"
    },
    "cloudflare-docs": {
      "url": "https://docs.mcp.cloudflare.com/mcp",
      "transport": "sse"
    }
  }
}
```

- Transport: `http` (or `sse`); `stdio` servers are rejected.
- Optional per-server `headers` carry auth (encrypted at rest).
- `RAG_MCP_TOOL_POLICY=read_only` is fail-closed: tools are exposed only when
  their exact endpoint and tool name are listed in
  `RAG_MCP_READ_ONLY_TOOLS` (comma-separated
  `https://server.example/path::tool_name` entries) and the server also marks
  them `readOnlyHint=true`. That annotation alone is not permission.
- `RAG_MCP_TOOL_POLICY=all` is an explicit operator opt-in that exposes every
  tool, including side-effecting tools. Use it only when those actions are
  intentionally authorized for all users of the service.
- Local dev/eval: `MCP_ALLOW_LOOPBACK=true` permits plaintext `http://127.0.0.1:<port>/mcp`
  (e.g. the evaluation mock MCP server on port 8971).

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
