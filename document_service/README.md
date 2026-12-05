# Document Service - Background Task

Independent background worker for document processing. Runs separately from the main backend API.

> **Architecture overview with diagrams** (system components, ingestion pipeline,
> credits flow): see the [root README](../README.md). Backend API reference:
> [`../backend/README.md`](../backend/README.md).

Two-stage pipeline in one loop:
1. **Security stage** — validates + antivirus-scans each uploaded version
2. **Ingestion stage** — extracts, chunks, embeds and indexes it for retrieval

Full flow documentation (every decision point) is in
[PIPELINE_FLOW.md](PIPELINE_FLOW.md) — including a rendered Mermaid diagram.

## Structure

```
document_service/
├── main.py                # Entry point - two-stage worker loop
├── config.py              # Configuration (env-based)
├── database.py            # Engine, sessions, idempotent column migrations
├── PIPELINE_FLOW.md       # Full flow reference + Mermaid diagram
├── e2e_flow_test.py       # Integration test: real DB + R2 + ClamAV
├── models/                # SQLAlchemy models (Document, DocumentVersion)
├── security/              # Orchestrator + per-format validators + ClamAV
├── ingestion/             # Job claiming (leases/retries), pipeline orchestration
├── intelligence/          # Docling extraction, profiling, page classifier, router
│   ├── extraction/        #   docling_parser, text/csv parsers, image processor
│   ├── classification/    #   page_classifier (NORMAL/OCR_RETRY/VISION_REVIEW/MANUAL_REVIEW)
│   ├── routing/           #   extraction_router + pluggable VLM providers
│   ├── profiling/         #   document/pdf profilers
│   └── canonical/         #   canonical document model
├── preprocessing/         # normalizer, PII + secrets scanners, quality checker
├── chunking/              # structural + tabular chunkers
├── embeddings/            # remote (Nebius) + local (SentenceTransformers) providers
├── vector_store/          # pgvector repository (tenant-scoped)
├── credits.py             # ingestion AI-credit ledger writes (raw SQL — the
│                          #   shared `ai_credit_usage` schema is the contract)
└── utils/                 # R2 object storage helpers
```

## Setup

```bash
# 1. Copy env template
cp .env.example .env
# Edit .env: database URL, R2 credentials, EMBEDDING_PROVIDER, FALLBACK_PROVIDER...

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
python main.py
```

## Lifecycle

```
uploaded → security_running → ingesting → available
                │                                          (after ingestion completes)
                ├──→ security_failed (quarantine/validate fail, R2 → security_failed/)
                └──→ uploaded (transient retry, max 5)
```

- **Security stage**: per-format validator (PDF/Office/CSV/HTML/PNG/OLE) + ClamAV.
  PASS → `ingesting`; QUARANTINE/FAIL → `security_failed`; download hiccup → retry.
  Claims are atomic (`FOR UPDATE SKIP LOCKED`); a crashed worker's lease
  expires and the version is re-queued automatically.
- **Ingestion stage**: Docling parse → page classification → selective OCR/VLM
  fallbacks → PII/secret redaction → chunking → embedding → pgvector upsert.
  Lease-based jobs with exponential-backoff retries and dead-lettering.
  Completion writes `extraction_metrics` (engines used, VLM tokens per call,
  embedding tokens) to `document_versions.extraction_metrics` JSONB — and the
  embedding spend is ledgered to `ai_credit_usage` (task=`ingestion`,
  attributed to the uploader) so org billing sees ingestion cost alongside
  response-generation cost. Worker ingestion prices come from its own
  `RAG_MODEL_PRICES` env (provider:model key); backend generation prices come
  from the database model catalog, so keep the two price tables aligned.

## Configuration (via `.env`)

See [.env.example](.env.example) for the full list with comments. Key groups:

| Group | Variables | Notes |
|-------|-----------|-------|
| Database | `DATABASE_URL`, pool sizes | postgres + pgvector |
| Security | `MAX_*_SIZE`, `CLAMAV_*`, `SECURITY_SCAN_DIR` | ClamAV must share the scan dir |
| Embeddings | `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, `VECTOR_DIMENSION` | **dimension must match the `document_chunks.embedding` column**; mismatch = fail-fast |
| VLM fallback | `FALLBACK_PROVIDER`, `NEBIUS_*` | optional; disabled/misconfigured → flagged pages become manual-review pending actions |
| Workers | `WORKER_POLL_INTERVAL`, `WORKER_BATCH_SIZE`, `INGESTION_*` | |

## Extraction engines

| Engine | Used for | Notes |
|--------|----------|-------|
| Docling (+RapidOCR, TableFormer) | primary parse of PDFs/images | always runs first |
| TextParser / CSVParser | `.txt`/`.md` files; exact-content fallbacks | |
| Nebius VLM (`google/gemma-3-27b-it` default) | pages flagged OCR_RETRY / VISION_REVIEW | pluggable via provider registry |
| Remote/local embedding model | chunk vectors | `EMBEDDING_PROVIDER` selects |

Per-document provenance + token usage land in `extraction_metrics`;
per-chunk engine attribution in `document_chunks.source_engine`.

## Database migrations

`init_db()` runs `create_all()` plus an **idempotent column-migration list**
(`database.py: _apply_column_migrations`) that ALTERs existing tables for
columns added after initial deployment. For anything beyond adding columns
(index changes, type changes), add a proper migration tool (Alembic) — the
bootstrap list is intentionally minimal.

## Derived artifacts

Each ingested version writes `canonical_document.json` and
`ingestion_summary.json` (plus exported page/picture images) under
`derived/<version_id>/`. The JSON reports are ALSO mirrored to R2 under
`derived/<version_id>/<file>` (best-effort — local copies remain the
fallback when R2 is unreachable), so ephemeral/multi-container workers
don't strand reports on one machine. Images stay local-only.

## Privacy policy for vision fallback

The OCR/VLM fallback provider (when configured via `FALLBACK_PROVIDER`)
processes PAGE IMAGES **before** the PII/secret scanners run on extracted
text. Images are sent to the external vision API as-is, so any PII or
secrets visible in the page image are transmitted to that provider and are
covered only by its data policy — not by the scanner redaction, which
applies to extracted text only. The fallback is opt-in (empty provider =
disabled). For strict-privacy deployments, leave `FALLBACK_PROVIDER` unset
or route it to a self-hosted VLM.

## Completion policy

A document version becomes `available` ONLY when ingestion produced
searchable chunks (`chunks_indexed > 0`). Zero-chunk extractions are marked
`processing_failed` with a retryable error (fix the fallback/OCR config and
re-ingest) — a successful worker run is never conflated with a successful
ingestion, and an empty re-ingestion can never destroy an existing
searchable representation (`upsert_chunks` refuses to delete on zero rows).

## Review queue

Findings from the extraction router (vision review pending, page
classification issues, processor-not-configured, etc.) are persisted to the
shared `document_review_actions` table and surfaced in the UI (expand a
document row → "Ingestion review actions") where org admins can resolve or
dismiss them.

## Tests

- `e2e_flow_test.py` — real end-to-end security flow against live DB/R2/ClamAV:
  clean file → `INGESTING` (ingestion pipeline is a separate stage), EICAR
  file → `security_failed` in the R2 quarantine folder.
- `test_assets/make_complex_pdf.py` — generates a 10-page PDF exercising every
  extraction path (text, tables, OCR, VLM, diagrams, cross-page table).
- `tests/` — deterministic, DB-free unit tests (canonical PII/secret
  scanning incl. `original_text`, chunk ordering, and more). Run with
  `python -m unittest discover -s document_service/tests -t .`
  Both test suites run in CI (`.github/workflows/tests.yml`).
