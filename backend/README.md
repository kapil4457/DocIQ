# DocIQ Backend

FastAPI backend for DocIQ: document registration, tenancy (organizations / workspaces / users), and the AI chat layer (RAG) over ingested documents.

> The document ingestion pipeline (Docling parsing → chunking → embeddings → pgvector) lives in [`../document_service`](../document_service) — see its [PIPELINE_FLOW.md](../document_service/PIPELINE_FLOW.md) for the full flow reference.

## Structure

```
backend/
├── main.py                     # FastAPI app + router registration
├── config.py                   # DB URL etc. (env-based)
├── controllers/                # HTTP routers (document, workspace, user, chat, ...)
├── dto/                        # request/response Pydantic models
├── services/                   # business logic handlers
│   ├── chat_service.py         # conversation CRUD + RAG turn orchestration
│   └── ai/                     # AI layer (see below)
│       ├── config.py           # all RAG/AI env settings
│       ├── tokens.py           # token estimation + prompt budget
│       ├── gateways/           # BaseGateway ABC + Nebius adapter + registry
│       ├── classifiers/        # intent classification: Jev (primary), LLM fallback
│       └── rag/                # retrieval, history, answer, decomposition, orchestrator
├── database/models/            # SQLAlchemy models (documents, versions, chunks, chat)
└── utils/                      # auth (JWT), R2 storage, exceptions, logging
```

## AI chat (RAG)

One loop per user message:

```
persist user message (category="query")
  → rewrite to standalone question (resolves pronouns via history)
  → classify intent (Jev System-One; LLM failover; fail-open to document_qa)
  → if compound (Jev Bool): decompose into ≤N sub-queries (fixed intents, depth-1 fan-out)
  → embed standalone question (same model/dimension as ingestion)
  → retrieve: ONLY the latest 'available' version per document, org+workspace scoped
  → empty retrieval → graceful "not found in documents" answer, zero citations
  → generate answer with [n] citation markers (Nebius gateway)
  → parse markers → citations (fallback: all sources, status="degraded")
  → persist answer (category="answer", citations + usage JSONB) and retrieval records
```

Compound queries (multiple intents in one message) fan out once — each
sub-query runs its own retrieval + draft answer, then one synthesis call
merges drafts against a renumbered combined source list. Sub-queries never
re-classify (termination guard for the future agent loop).

### Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/chat/conversations` | create a conversation (workspace scope optional) |
| GET | `/chat/conversations` | list the calling user's conversations |
| GET | `/chat/conversations/{id}/messages` | full message history |
| POST | `/chat/conversations/{id}/messages` | ask a question → RAG answer + citations |

Answer responses include `citations[]` (document, version, pages, chunk ids,
sub-query attribution) and `retrieved[]` (what was searched and at what
distance) for UI transparency.

### Configuration

See [.env.example](.env.example). Key invariants:

- `RAG_EMBEDDING_DIMENSIONS` must equal the `document_chunks.embedding` column
  dimension and the ingestion-side model — mismatch fails fast at startup.
- `INTENT_CLASSIFIER=jev` uses TypeSafe Jev (`TYPESAFE_API_KEY`); the LLM
  fallback (`INTENT_CLASSIFIER=llm`) routes through the Nebius gateway.
- Intent misses fail open to `document_qa` — wrong routing is always the safe
  kind of wrong (old document versions are never mixed into normal answers).

## Running

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

## Verification

- `e2e-style check` for ingestion side: see `../document_service/e2e_flow_test.py`
- RAG live check (requires `NEBIUS_API_KEY` + `TYPESAFE_API_KEY` in `.env`):
  `python verify_rag.py` — runs one real query end-to-end and prints the
  answer, citations and usage.
