# Document Service - Background Task

Independent background worker for document processing. Runs separately from the main backend API.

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
  embedding tokens) to `document_versions.extraction_metrics` JSONB.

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
`derived/<version_id>/`. These are local worker artifacts — for multi-worker
or ephemeral deployments, copy them to R2 under version-specific keys
(**not yet implemented**; tracked as a known limitation).

## Tests

- `e2e_flow_test.py` — real end-to-end security flow against live DB/R2/ClamAV:
  clean file → `INGESTING` (ingestion pipeline is a separate stage), EICAR
  file → `security_failed` in the R2 quarantine folder.
- `test_assets/make_complex_pdf.py` — generates a 10-page PDF exercising every
  extraction path (text, tables, OCR, VLM, diagrams, cross-page table).
