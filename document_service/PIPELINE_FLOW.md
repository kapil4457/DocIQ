# Document Service — Complete Flow Reference

Authoritative map of every decision point in the worker. The diagram below
renders directly on GitHub (or paste the fence contents into mermaid.live).
Everything after it documents what the code actually does, with the file
anchors.

```mermaid
%% Document Service — complete flow with all conditionals and decision points
%% Source of truth: main.py, ingestion/pipeline.py, ingestion/state_manager.py,
%% intelligence/{classification,routing,profiling}, security/orchestrator.py
flowchart TB
  %% ============ BOOT ============
  subgraph BOOT["Stage 0 — Boot (main.py main)"]
    B1["main() starts"] --> B2["init_db()<br/>CREATE EXTENSION vector + create_all"]
    B2 --> B3["Build ClamAVScanner<br/>(host, port, timeout, shared mounts)"]
    B3 --> B4["Build DocumentSecurityOrchestrator<br/>VALIDATOR_MAP: pdf/docx/xlsx/pptx/<br/>doc,xls,ppt(OLE)/csv/txt/md/html/png"]
    B4 --> B5{"EMBEDDING_PROVIDER<br/>set?"}
    B5 -- "empty/none/local" --> B6["SentenceTransformerProvider<br/>INGESTION_EMBEDDING_MODEL<br/>(lazy import; missing dep → error)"]
    B5 -- "e.g. nebius" --> B7{"provider in<br/>PROVIDER_REGISTRY?"}
    B7 -- no --> B8["RAISE unknown provider<br/>(fail fast: vector space<br/>would change silently)"]
    B7 -- yes --> B9{"api_key<br/>present?"}
    B9 -- no --> B8
    B9 -- yes --> B10["RemoteEmbeddingProvider<br/>dimension = live API probe"]
    B6 --> B11["EmbeddingManager(provider, batch=32)"]
    B10 --> B11
    B11 --> B12{"manager.dimension ==<br/>VECTOR_DIMENSION env?"}
    B12 -- no --> B13["ValueError → pipeline = None"]
    B12 -- yes --> B14{"FALLBACK_PROVIDER<br/>set & known?"}
    B14 -- "empty/none" --> B15["vision provider = None<br/>(fallbacks disabled)"]
    B14 -- unknown name --> B16["WARN + vision provider = None<br/>(degrades silently — optional)"]
    B14 -- yes, but key missing --> B16
    B14 -- yes, configured --> B17["NebiusVisionProvider<br/>(ocr_processor + vision_processor callables)"]
    B15 --> B18["ExtractionRouter(ocr=..., vision=...)<br/>or bare router if disabled"]
    B16 --> B18
    B17 --> B18
    B18 --> B19["IngestionPipeline built"]
    B13 --> B20{"boot exception?"}
    B19 --> B20
    B20 -- "any error" --> B21["pipeline = None → SECURITY-ONLY MODE<br/>(versions pass security but stay INGESTING<br/>until a worker with embeddings starts)"]
    B20 -- ok --> B22["run_worker_loop(orchestrator, pipeline)"]
  end

  %% ============ WORKER LOOP ============
  subgraph LOOP["Worker loop (run_worker_loop)"]
    L1["cycle starts"] --> L2["fetch_pending_versions<br/>status IN (uploaded, security_pending)<br/>ORDER BY createdAt LIMIT batch"]
    L2 --> L3{"versions<br/>found?"}
    L3 -- yes --> L4["STAGE 1: process each version<br/>per-version exception → mark uploaded<br/>(retry_count unchanged)"]
    L4 --> L5["continue — drain security queue<br/>before touching ingestion"]
    L3 -- no --> L6{"ingestion_pipeline<br/>!= None?"}
    L6 -- no --> L9["sleep(WORKER_POLL_INTERVAL)"]
    L6 -- yes --> L7["STAGE 2: run_worker_once(batch)"]
    L7 --> L8{"ingested > 0?"}
    L8 -- yes --> L5
    L8 -- no --> L9
    L9 --> L10{"KeyboardInterrupt?"}
    L10 -- yes --> L11["exit loop"]
    L10 -- no --> L12{"loop exception?"}
    L12 -- yes --> L13["log + sleep(poll)"]
    L12 -- no --> L1
    L13 --> L1
    L5 --> L1
    L11 --> END1(["worker stopped"])
  end

  B22 --> L1

  %% ============ STAGE 1: SECURITY ============
  subgraph SEC["Stage 1 — Security (process_version)"]
    S1["claim: update_version_status<br/>(security_running)"] --> S2{"claim ok?<br/>(version exists, R2 move ok)"}
    S2 -- no --> S2x(["return False — abort"])
    S2 -- yes --> S3{"version.storage_path<br/>set?"}
    S3 -- no --> S3x["FAIL: no storage path"]
    S3 -- yes --> S4["stage temp file in SECURITY_SCAN_DIR<br/>suffix = MEDIA_TYPE_MAP[mediaType]<br/>(mediaType unmapped → FAIL)"]
    S4 --> S5{"R2 get_object<br/>succeeds?"}
    S5 -- no --> S5x["RETRY — transient download hiccup"]
    S5 -- yes --> S6["DocumentSecurityOrchestrator.inspect"]
    subgraph ORCH["inspect() internals"]
      O1{"file exists,<br/>regular, >0 bytes?"}
      O1 -- no --> O1x["FAIL"]
      O1 -- yes --> O2{"MIME resolvable?<br/>(upload layer value,<br/>else guess by filename)"}
      O2 -- no --> O2x["FAIL: MIME unknown"]
      O2 -- yes --> O3{"VALIDATOR_MAP<br/>hit?"}
      O3 -- no --> O3x["FAIL: unsupported type"]
      O3 -- yes --> O4["validator.check()"]
      O4 --> O5{"validator<br/>exception?"}
      O5 -- yes --> O5x["QUARANTINE: unexpected error"]
      O5 -- no --> O6{"validator<br/>PASS?"}
      O6 -- no --> O6x["return validator verdict<br/>(FAIL or QUARANTINE)"]
      O6 -- yes --> O7{"antivirus_enabled?"}
      O7 -- "disabled" --> O8{"antivirus_required?"}
      O8 -- yes --> O8x["QUARANTINE: required but disabled"]
      O8 -- no --> O9["skip AV (checks.antivirus=false)"]
      O7 -- "enabled" --> O10{"scanner<br/>configured?"}
      O10 -- "no" --> O11{"required?"}
      O11 -- yes --> O11x["QUARANTINE: required not configured"]
      O11 -- no --> O9
      O10 -- yes --> O12{"scan<br/>exception?"}
      O12 -- yes --> O12x["QUARANTINE: scan failed"]
      O12 -- no --> O13{"AV status?"}
      O13 -- INFECTED --> O13x["QUARANTINE: malware detected"]
      O13 -- ERROR --> O13y["QUARANTINE: scan incomplete"]
      O13 -- other/unknown --> O13z["QUARANTINE: unknown status"]
      O13 -- CLEAN --> O14["PASS all checks"]
    end
    S6 --> O1
    O14 --> S7["temp file unlinked"]
    O1x --> S7
    O2x --> S7
    O3x --> S7
    O5x --> S7
    O6x --> S7
    O8x --> S7
    O9 --> S7
    O11x --> S7
    O12x --> S7
    O13x --> S7
    O13y --> S7
    O13z --> S7
    S3x --> S8["temp cleanup on exception → FAIL"]
    S5x --> DEC["decide by result.status"]
    S7 --> DEC
    S3x --> DEC
    S8 --> DEC
    DEC -- "pass" --> D1["update_version_status(INGESTING)<br/>R2 → ingesting/ folder"]
    DEC -- "quarantine" --> D2["SECURITY_FAILED + quarantine_reason<br/>R2 → security_failed/"]
    DEC -- "retry" --> D3{"retry_count >= 5?"}
    D3 -- yes --> D3x["SECURITY_FAILED<br/>(max transient retries)"]
    D3 -- no --> D4["UPLOADED, retry_count += 1<br/>R2 → uploaded/"]
    DEC -- "fail" --> D5["SECURITY_FAILED + reason<br/>(deterministic: same bytes fail same check;<br/>retrying cannot help)"]
  end

  L4 --> S1
  D1 --> INGEST_CLAIM

  %% ============ STAGE 2: CLAIM ============
  subgraph CLAIM["Stage 2a — Job claim (state_manager.claim_batch)"]
    INGEST_CLAIM["claim_batch(worker, batch)"] --> C1["dead-letter sweep:<br/>ingesting + ingested_at NULL + lease expired<br/>+ attempts >= max → processing_failed"]
    C1 --> C2["candidates: FOR UPDATE SKIP LOCKED<br/>ingested_at NULL AND not dead-lettered<br/>AND attempts < max AND<br/>(processing_failed AND next_retry_at due)<br/>OR (ingesting AND lease expired/NULL)"]
    C2 --> C3["atomic UPDATE → ingesting,<br/>worker_id, lease=+900s, attempts+1"]
    C3 --> C4{"document row<br/>exists?"}
    C4 -- no --> C4x["dead-letter immediately"]
    C4 -- yes --> C5{"storage key<br/>present?"}
    C5 -- no --> C5x["dead-letter immediately"]
    C5 -- yes --> C6["IngestionJob ready"]
  end

  C6 --> INGEST_DL

  %% ============ STAGE 2b: INGEST ============
  subgraph ING["Stage 2b — Ingestion (pipeline.run_worker_once)"]
    INGEST_DL["download from R2 to temp dir"] --> DL1{"download ok?"}
    DL1 -- no --> DL1x["raise → mark_failed(retryable)"]
    DL1 -- yes --> HB["start lease heartbeat thread<br/>(renew every lease//3, min 5s)"]
    HB --> INGEST_FILE
    INGEST_FILE["process_file(local_path)"] --> F0{"suffix<br/>== .txt?"}
    F0 -- yes --> F1["TextParser.parse → _canonical_from_text<br/>heading→HEADING / list_item→LIST_ITEM / else TEXT<br/>parser=text_parser; no page classification"]
    F0 -- no --> F2["DoclingParser.parse<br/>(file missing/empty → error → job retry)<br/>OCR=rapidocr, tables=tableformer,<br/>page+picture images generated"]
    F2 --> F3["DocumentProfiler.profile<br/>(per-page chars/words/tables/pictures)"]
    F3 --> F4{"suffix<br/>== .pdf?"}
    F4 -- yes --> F5["PDFProfiler.profile<br/>(page dims, has_page_image, image counts)"]
    F4 -- no --> F6["pdf_profile = None"]
    F5 --> F7["ImageProcessor.process:<br/>export pages/ + pictures/ assets<br/>(sha256, bbox, dimensions)"]
    F6 --> F7
    F7 --> F8{"image-only input with<br/>0 page assets?"}
    F8 -- yes --> F8a["save source image as page_000001.png"]
    F8 -- no --> F9["PageClassifier.classify"]
    F8a --> F9
    F1 --> MERGE
    F9 --> ROUTE
  end

  %% ============ CLASSIFIER ============
  subgraph CLS["Page classification (per page, page-based exts only)"]
    ROUTE["classify(profile, pdf_profile, images)"] --> K0{"extension<br/>page-based?<br/>(pdf png jpg jpeg tif tiff bmp webp)"}
    K0 -- no --> K0x["no per-page decisions<br/>requires_fallback=False"]
    K0 -- yes --> K1{"page provenance<br/>from parser or assets?"}
    K1 -- no --> K1x["empty classification + note"]
    K1 -- yes --> K2{"text_chars < 40<br/>AND tables == 0?"}
    K2 -- yes --> K3{"picture_image<br/>available?"}
    K3 -- yes --> K4["VISION_REVIEW<br/>(picture asset exists)"]
    K3 -- no --> K5{"page_image<br/>available?"}
    K5 -- yes --> K6["OCR_RETRY<br/>(rendered page image)"]
    K5 -- no --> K7["MANUAL_REVIEW<br/>(nothing usable)"]
    K2 -- no --> K8{"pictures >= 2 AND text < 150<br/>AND an image exists?"}
    K8 -- yes --> K9["VISION_REVIEW<br/>(many pictures, little text)"]
    K8 -- no --> K10["NORMAL"]
  end

  %% ============ ROUTER ============
  subgraph RTR["ExtractionRouter.route"]
    ROUTE2["route(source, classification, images, docling_doc)"] --> R1{"ext in<br/>.txt .md .markdown?"}
    R1 -- yes --> R2["TextParser.parse"]
    R2 --> R3{"docling has NO texts AND<br/>text_data non-empty?"}
    R3 -- yes --> R4["emit text_parser_fallback outputs<br/>(kind=block_type, page_no=None)"]
    R3 -- no --> R5["docling output stands"]
    R1 -- no --> R6{"ext == .csv?"}
    R6 -- yes --> R7["CSVParser.parse"]
    R7 --> R8{"docling has NO tables AND<br/>csv has headers?"}
    R8 -- yes --> R8a["warning: rows available as fallback"]
    R8 -- no --> R9{"page_based ext?"}
    R6 -- no --> R9
    R4 --> R9
    R5 --> R9
    R8a --> R9
    R9 -- "no (docx/html/...)" --> R10["route each PICTURE asset individually"]
    R10 --> R11{"vision_processor<br/>configured?"}
    R11 -- no --> R11x["pending_action: processor_not_configured"]
    R11 -- yes --> R12["call vision_processor(asset)"]
    R12 --> R13{"ok + non-empty?"}
    R13 -- yes --> R14["FallbackOutput vision_description"]
    R13 -- "empty" --> R15["warning"]
    R13 -- "exception" --> R15
    R9 -- "yes (pdf/images)" --> R16["for each classified page ≠ NORMAL"]
    R16 --> R17{"decision?"}
    R17 -- MANUAL_REVIEW --> R18["pending_action manual_review<br/>(no processor call)"]
    R17 -- OCR_RETRY --> R19["processor = ocr_processor"]
    R17 -- VISION_REVIEW --> R20["processor = vision_processor"]
    R19 --> R21{"page image<br/>file exists?"}
    R20 --> R21
    R21 -- no --> R21x["pending_action missing_page_image<br/>+ warning"]
    R21 -- yes --> R22{"processor<br/>configured?"}
    R22 -- no --> R22x["pending_action processor_not_configured"]
    R22 -- yes --> R23["call processor(image_path)"]
    R23 --> R24{"ok + non-empty?"}
    R24 -- yes --> R25["FallbackOutput<br/>kind = ocr_text / vision_description"]
    R24 -- "empty" --> R26["warning"]
    R24 -- "exception" --> R26["warning — ingestion NEVER dies<br/>from a VLM/OCR failure"]
  end

  K0x --> MERGE
  K1x --> MERGE
  K4 --> MERGE
  K6 --> MERGE
  K7 --> MERGE
  K9 --> MERGE
  K10 --> MERGE
  R14 --> MERGE
  R15 --> MERGE
  R4 --> MERGE
  R25 --> MERGE
  R26 --> MERGE
  R11x --> MERGE
  R18 --> MERGE
  R21x --> MERGE
  R22x --> MERGE

  %% ============ CANONICAL + PREPROCESSING ============
  subgraph CAN["Canonical merge + preprocessing"]
    MERGE["_merge_fallback_content:<br/>fallback→elements (HEADING/LIST_ITEM/PICTURE/TEXT by kind)<br/>extraction={engine: nebius_vlm, model: &lt;vlm&gt;}<br/>CSV: no table in doc AND csv_data → csv-fallback-table"]
    MERGE --> M1["_build_extraction_metrics<br/>(see METRICS subgraph)"]
    M1 --> M2["canonical.metadata += profile, classification,<br/>routing, extraction_metrics, parser_name, ids"]
    M2 --> M3["TextNormalizer.normalize_document"]
    M3 --> M4["PIIDetector.scan_document(redact=True)<br/>regex findings → in-place redaction"]
    M4 --> M5["SecretsScanner.scan_document(redact=True)<br/>credential patterns → redaction"]
    M5 --> M6["ExtractionQualityChecker.check<br/>(advisory only — never blocks)"]
  end

  M6 --> CHUNK

  %% ============ CHUNKING ============
  subgraph CHK["Chunking"]
    CHUNK["StructuralChunker.walk(elements in order)"] --> CH1{"element<br/>type?"}
    CH1 -- HEADING --> CH2["push (level, text) to heading stack<br/>(pop same+deeper levels)"]
    CH1 -- TABLE --> CH3["flush buffer; skip (tabular owns)"]
    CH1 -- PICTURE --> CH4["flush; text non-empty →<br/>image_description chunk<br/>(extraction from element)"]
    CH1 -- "text/list/other" --> CH5["buffer element"]
    CH5 --> CH6{"candidate > 3500 chars<br/>or > 700 tokens?"}
    CH6 -- yes --> CH7["flush → text chunk"]
    CH6 -- no --> CH8["keep buffering"]
    CH7 --> CH9["extraction provenance:<br/>single engine / mixed {engine: count}"]
    CH2 --> CH10
    CH3 --> CH10
    CH4 --> CH10
    CH9 --> CH10
    CH8 --> CH10
    CH10["FallbackChunker:<br/>oversized text → paragraph split,<br/>250-char overlap"]
    CH10 --> CH11["TabularChunker:<br/>row batches ≤25 rows / ≤700 tokens,<br/>header repeated per batch"]
    CH11 --> CH12["stamp per chunk: ids, org, workspace,<br/>source_file; missing extraction →<br/>{engine: parser_name}"]
  end

  CH12 --> EMB

  %% ============ EMBED + INDEX ============
  subgraph EMB2["Embedding + vector indexing"]
    EMB{"embedding_manager AND<br/>vector_repository present?"}
    EMB -- no --> E0["chunks_indexed = 0<br/>(summary records unindexed)"]
    EMB -- yes --> E1{"organization_id<br/>provided?"}
    E1 -- no --> E1x["ValueError: tenant-safe indexing<br/>requires organization_id"]
    E1 -- yes --> E2["embed_chunks: batch 32<br/>dim mismatch → error"]
    E2 --> E3{"embedding dim ==<br/>VECTOR_DIMENSION?"}
    E3 -- no --> E3x["ValueError — schema/model mismatch"]
    E3 -- yes --> E4["DELETE chunks for (version, org)<br/>← idempotent re-ingestion"]
    E4 --> E5["INSERT ... ON CONFLICT<br/>(version_id, chunk_id) DO UPDATE<br/>incl. source_engine"]
    E5 --> E6{"remote embedding<br/>provider?"}
    E6 -- yes --> E7["append usage to metrics:<br/>remote_embeddings (requests, prompt_tokens)"]
    E6 -- no --> E8["no embedding metrics"]
  end

  E0 --> ART
  E7 --> ART
  E8 --> ART

  %% ============ ARTIFACTS + COMPLETION ============
  subgraph ART2["Artifacts + completion"]
    ART["write derived/&lt;v&gt;/canonical_document.json<br/>+ ingestion_summary.json (atomic tmp→replace)"] --> A1["mark_completed(version, worker,<br/>extraction_metrics)"]
    A1 --> A2{"still owns lease?<br/>(worker_id matches)"}
    A2 -- no --> A2x["log 'lost claim'<br/>(another worker won)"]
    A2 -- yes --> A3["_move_to_safe:<br/>R2 → available/ + sync keys"]
    A3 --> A4{"R2 move ok?"}
    A4 -- no --> A4x["log loudly; DB already available;<br/>object left — manual reconcile"]
    A4 -- yes --> A5["completed += 1"]
    A1 --> A6{"exception anywhere<br/>in ingestion?"}
    A6 -- yes --> A7["mark_failed(retryable=True)"]
    A7 --> A8{"attempts < 5?"}
    A8 -- yes --> A9["processing_failed +<br/>next_retry_at = now + 30*2^(n-1) capped 1800s"]
    A8 -- no --> A10["dead-letter:<br/>ingestion_dead_lettered_at set"]
  end

  A5 --> A5c["credit ledger row:<br/>task=ingestion → ai_credit_usage<br/>(raw SQL; attributed to the uploader;<br/>worker RAG_MODEL_PRICES env; keep aligned with DB catalog)"]
  A5c --> DONE1(["version available — searchable"])
  A2x --> DONE2(["skip completion"])
  A9 --> LOOPQ(("re-claimed when<br/>next_retry_at due"))
  A10 --> DLQ(("dead-lettered —<br/>manual retry only"))

  %% ============ METRICS ============
  subgraph MET["Extraction metrics (transparency)"]
    MT1["provider.calls: VisionCallRecord per VLM call<br/>(image_path, action, model, status, latency_ms,<br/>image_bytes, chars_output, prompt/completion/total tokens)"]
    MT1 --> MT2["join records → pages by image_path<br/>(routing.fallback_outputs.source_asset)"]
    MT2 --> MT3["engines[]: primary_parser | vision_fallback<br/>(model + calls) | remote_embeddings (requests, tokens)"]
    MT3 --> MT4["totals: vision_calls, vision_prompt_tokens,<br/>vision_completion_tokens, embedding_prompt_tokens"]
    MT4 --> MT5["persist: document_versions.extraction_metrics JSONB<br/>+ ingestion_summary.json;<br/>per chunk: source_engine + metadata_json.extraction"]
  end

  M1 -.-> MT1
  E7 -.-> MT3
  MT5 -.-> A1

  %% ============ STATE MACHINE ============
  subgraph SM["document_versions.status state machine"]
    ST1([uploaded]) -- "security pass" --> ST2([ingesting])
    ST1 -- claim --> ST3([security_running])
    ST3 -- "crash" --> ST4([security_pending])
    ST4 -- "re-picked (idempotent)" --> ST3
    ST3 -- "pass" --> ST2
    ST3 -- "quarantine / fail / retries exhausted" --> ST5([security_failed])
    ST1 -- "RETRY (transient, <5)" --> ST1
    ST2 -- "mark_completed + lease held" --> ST6([available])
    ST2 -- "mark_failed attempts<5" --> ST7([processing_failed])
    ST7 -- "next_retry_at due" --> ST2
    ST7 -- "attempts>=5" --> ST8([dead-lettered])
    ST2 -- "lease expired + attempts>=5" --> ST8
  end

  style ST6 fill:#2e7d32,color:#fff
  style ST5 fill:#c62828,color:#fff
  style ST8 fill:#616161,color:#fff
  style B21 fill:#f9a825,color:#000
  style B8 fill:#c62828,color:#fff
  style DONE1 fill:#2e7d32,color:#fff
```

The prose sections below expand on each region of the diagram.

## Stage 0 — Boot (`main.py: main()`)

1. `init_db()` — creates pgvector extension + all tables (create_all)
2. Build `ClamAVScanner(host, port, timeout, shared mounts)` and
   `DocumentSecurityOrchestrator`
3. `build_ingestion_pipeline()`:
   - **EMBEDDING_PROVIDER set?** → `build_remote_embedding_provider()`
     - Unknown provider name → **raise** (fail fast; embedding model defines
       the vector space — never silently switch)
     - Missing API key → **raise** → caught → pipeline = None
   - **empty/local?** → `SentenceTransformerProvider(INGESTION_EMBEDDING_MODEL)`
   - `VectorRepository(expected_dimension=manager.dimension)`
     - dimension ≠ `VECTOR_DIMENSION` env → **ValueError** → pipeline = None
   - **FALLBACK_PROVIDER set & valid?** → `build_vision_provider()`
     - Unknown name / missing key → **warn + None** (degrades silently — VLM
       fallback is optional; flagged pages become manual-review pending actions)
   - Pipeline built → returns it. **Any exception → pipeline = None**
     (security-only mode: versions pass security but stay INGESTING forever
     until a worker with embeddings starts)
4. Enter `run_worker_loop(orchestrator, ingestion_pipeline)`

## Worker loop (`main.py: run_worker_loop`)

```
every cycle:
  fetch_pending_versions(status IN [UPLOADED, SECURITY_PENDING])   ← Stage 1
  if any found: process each (exceptions → mark UPLOADED, retry_count unchanged) → continue
  else if ingestion_pipeline: run_worker_once(batch)                ← Stage 2
       if ingested > 0: continue (don't sleep)
  else: sleep(WORKER_POLL_INTERVAL)
  loop-level exception → log + sleep(poll interval); KeyboardInterrupt → exit
```

Stage 1 always drains fully before Stage 2 runs. `SECURITY_PENDING` only
appears as crash-recovery leftover (claimed but worker died) — re-picking is
safe because checks are idempotent.

## Stage 1 — Security (`main.py: process_version`)

```
update_version_status(SECURITY_RUNNING)   ← claim; failure → abort (return False)
  └─ if status changed AND objectKey set AND document row exists:
       candidate_key = org/doc/version/<new status value>/
       if candidate_key != old_key: R2 move_object
         move FAILS → keep old key, commit status anyway, log loudly
       document row MISSING → status updated without move (warn)

run_security_checks_on_version(version, orchestrator):
  storage_path missing?                          → FAIL "no storage path"
  stage temp file in SECURITY_SCAN_DIR with
    MEDIA_TYPE_MAP[mediaType].suffix
    (mediaType not in map → FAIL "unsupported media type")
  download from R2 fails?                        → RETRY (transient)
  orchestrator.inspect(temp, mime, filename):
    file missing / unreadable / 0 bytes          → FAIL
    MIME unknown (upload layer gave none)        → FAIL
    VALIDATOR_MAP lookup misses (unsupported)    → FAIL
    validator.check():
      exception                                  → QUARANTINE (unexpected)
      non-PASS (FAIL/QUARANTINE from validator)  → returned as-is
    antivirus_enabled?:
      scanner None + antivirus_required          → QUARANTINE
      scanner None + not required                → skip (checks.antivirus=false)
      scan exception                             → QUARANTINE
      INFECTED                                   → QUARANTINE "Malware detected"
      ERROR                                      → QUARANTINE
      anything not CLEAN                         → QUARANTINE
      CLEAN                                      → PASS
    antivirus disabled + required                → QUARANTINE
    antivirus disabled + optional                → skip
  (temp file always unlinked; exception during check → FAIL "check error")

decision by result["status"]:
  PASS      → INGESTING  (R2 shift to ingesting/ folder)
  QUARANTINE→ SECURITY_FAILED + quarantine_reason  (R2 → security_failed/)
  RETRY:
    retry_count >= 5 → SECURITY_FAILED (max transient retries)
    else             → UPLOADED, retry_count += 1  (R2 → uploaded/)
  FAIL      → SECURITY_FAILED + reason  (deterministic — same bytes fail same
              check every time; retrying cannot help)
```

## Stage 2 — Ingestion job claim (`ingestion/state_manager.py`)

```
claim_batch(worker_id, batch):
  0. dead-letter sweep: status=ingesting AND ingested_at NULL AND
     lease expired AND attempts >= max_attempts → processing_failed
  1. candidates (FOR UPDATE SKIP LOCKED, oldest first):
       ingested_at IS NULL AND not dead-lettered AND attempts < max
       AND (status=processing_failed AND next_retry_at due)
        OR (status=ingesting AND (lease NULL or expired))
  2. atomically UPDATE → status=ingesting, worker_id, lease=+900s,
     attempts+1, error=NULL
  3. per candidate: document row missing → dead-letter immediately
                    no storage key     → dead-letter immediately
```

During processing a heartbeat thread renews the lease every
`lease_seconds // 3` (min 5s); a lost lease stops the heartbeat (processing
continues but completion will fail the ownership check).

## Stage 2 — Per-file ingestion (`ingestion/pipeline.py: process_file`)

```
artifact_dir = derived/<version_id>/ (mkdir)
extension == ".txt"?
  YES → TextParser.parse → _canonical_from_text
        (blocks → HEADING if block_type=heading, LIST_ITEM if list_item, else TEXT)
        parser=text_parser, classification=non-paged, routing=empty
  NO  → DoclingParser.parse
          file missing/empty → DocumentExtractionError (job fails → retry)
          converter.convert → warnings collected
        DocumentProfiler.profile (per-page char/word/table/picture counts)
        pdf suffix? → PDFProfiler.profile (page dims, has_page_image...)
        ImageProcessor.process → export page images + picture assets to
          derived/<v>/images/{pages,pictures}/  (sha256 recorded per asset)
          standalone .png/.jpg input with 0 page assets → source itself saved
          as page_000001.png
        PageClassifier.classify(profile, pdf_profile, images)  ← see below
        ExtractionRouter.route(...)                            ← see below
        CanonicalDocument.from_docling
```

### Page classification decision table (`page_classifier.py`)

Applies only to page-based extensions (.pdf .png .jpg .jpeg .tif .tiff .bmp .webp);
others → requires_fallback=False, no per-page decisions.

Inputs per page: `text_chars` (pdf profile preferred, else generic),
`tables`, `pictures`, `has_page_image`, `has_picture_image`
(asset sets merged with profile flags).

| # | Condition (evaluated in order) | Decision |
|---|---|---|
| 1 | text_chars < 40 AND tables == 0 AND picture_image | `VISION_REVIEW` |
| 2 | text_chars < 40 AND tables == 0 AND page_image    | `OCR_RETRY` |
| 3 | text_chars < 40 AND tables == 0 AND neither       | `MANUAL_REVIEW` |
| 4 | pictures >= 2 AND text_chars < 150 AND (page or picture image) | `VISION_REVIEW` |
| 5 | else                                              | `NORMAL` |

No page provenance at all → empty classification, note added.

### Router (`extraction_router.py`)

```
ext in {.txt .md .markdown}? → TextParser.parse
    docling has NO texts AND text_data non-empty → emit text_parser_fallback
      FallbackOutputs (kind=block_type, page_no=None)
ext == .csv? → CSVParser.parse
    docling has NO tables AND headers exist → warning (rows available)
page_based? (pdf/png/jpg/jpeg/tif/tiff/bmp/webp)
  NO (docx/html/...) → route each PICTURE asset individually:
      vision_processor None → pending_action processor_not_configured
      call ok + non-empty   → FallbackOutput kind=vision_description
      call raises           → warning per asset (page keeps no output)
  YES → per classified page (skip NORMAL):
      MANUAL_REVIEW          → pending_action (no processor call)
      OCR_RETRY              → processor = ocr_processor
      VISION_REVIEW          → processor = vision_processor
      page image missing     → pending_action missing_page_image + warning
      processor None         → pending_action processor_not_configured
      call ok + non-empty    → FallbackOutput kind=ocr_text / vision_description
      call ok + empty        → warning
      call raises            → warning (ingestion never dies from VLM errors)
```

### Canonical merge (`_merge_fallback_content`)

- each FallbackOutput → element kind→type: heading→HEADING, list_item→LIST_ITEM,
  vision_description→PICTURE, ocr_text/text_parser_fallback→TEXT;
  metadata.extraction = {engine: nebius_vlm, model: <vlm model>}
- CSV: if routing.csv_data AND canonical has NO table element → synthesize
  csv-fallback-table (engine: csv_parser via tabular chunker default)
- extraction_metrics built here (see "Metrics" below)

### Preprocessing (always, in order)

```
TextNormalizer.normalize_document (whitespace/unicode cleanup)
PIIDetector.scan_document(redact=True)     → regex findings, in-place redaction
SecretsScanner.scan_document(redact=True)  → credential patterns, redaction
ExtractionQualityChecker.check             → advisory only, never blocks:
     errors: no_elements | content nearly empty (<20 chars, 0 tables, 0 pictures)
     warnings: picture without asset, repeated long text blocks (>=80 chars
     fingerprint seen more than once)
```

### Chunking

```
StructuralChunker: walks elements in order
  HEADING      → push (level, text) onto heading stack (pop same+deeper levels)
  TABLE        → flush buffer; skip (TabularChunker owns tables)
  PICTURE      → flush; non-empty text → image_description chunk
                 (extraction carried from element metadata)
  text-ish     → buffer; flush when candidate > 3500 chars or > 700 tokens
  flush → text chunk: heading_path, source_element_ids, source_pages,
          extraction provenance (single engine / mixed {engine: count})
FallbackChunker: oversized chunk text split by paragraph with 250-char overlap
TabularChunker: tables in row batches (<=25 rows, <=700 tokens), header row
  repeated on every batch, row_count recorded
pipeline stamps per chunk: document_id, version_id, organization_id,
  workspace_id, source_file; missing extraction → {engine: parser_name}
```

### Embedding + indexing

```
embedding_manager and vector_repository present?
  NO  → chunks_created but chunks_indexed=0 (summary records it)
  YES → organization_id missing → ValueError (tenant safety)
        EmbeddingManager.embed_chunks: batch 32; dimension mismatch → error
        VectorRepository.upsert_chunks:
          dimension != VECTOR_DIMENSION → ValueError (schema/model mismatch)
          DELETE all chunks for (version_id, organization_id)  ← idempotent
          re-insert with ON CONFLICT (version_id, chunk_id) DO UPDATE
          stores source_engine per chunk
remote embedding provider? → total_prompt_tokens/requests appended to
  extraction_metrics.engines as "remote_embeddings"
```

### Artifacts + DB writeback

```
derived/<v>/canonical_document.json  (full canonical doc + metadata incl.
  document_profile, classification, routing, extraction_metrics)
derived/<v>/ingestion_summary.json   (all reports + chunk counts + warnings)
run_worker_once:
  mark_completed(version, worker, extraction_metrics)  [atomic; owns lease?]
    YES → _move_to_safe: R2 move to available/ + sync objectKey/storage_path
          (best-effort: move failure logged, object left, DB already available)
    NO  → log "lost claim" (another worker won)
  any exception → mark_failed(retryable=True):
    attempts < 5 → processing_failed + next_retry_at = now + 30*2^(attempts-1)
                   capped 1800s
    attempts >= 5 → dead-lettered (ingestion_dead_lettered_at set)
```

## Extraction metrics (transparency data)

- `VisionCallRecord` per VLM call: image_path, action (ocr_retry /
  vision_review), model, status, latency_ms, image_bytes, chars_output,
  prompt/completion/total tokens, error
- Pipeline joins records → pages by image path
- Summary shape: engines[] (primary_parser, vision_fallback with calls,
  remote_embeddings) + totals (vision_calls, vision tokens, embedding tokens)
- Stored: `document_versions.extraction_metrics` (JSONB) on completion +
  `ingestion_summary.json`; per-chunk: `document_chunks.source_engine` +
  `metadata_json.extraction`
- Token counts only — no USD math anywhere

## Provider retry policies

| Call | Retryable | Non-retryable | Records |
|---|---|---|---|
| Vision (VLM) | 408 425 429 500 502 503 504 → 3 attempts, backoff 2s×n | 4xx others → immediate error | every attempt outcome in provider.calls |
| Embeddings | same set → 3 attempts | 4xx others → immediate error | cumulative prompt_tokens, requests |
| R2 download (security) | → RETRY status (max 5 requeues) | — | quarantine_reason on fail |
| R2 download (ingestion) | exception → mark_failed retryable | — | ingestion_error |
| R2 folder move | never fails the job | — | log + manual reconcile |

## State machine (document_versions.status)

```
uploaded ──security pass──▶ ingesting ──mark_completed──▶ available
   │  ▲                          │
   │  └── RETRY requeue ─────────┤ (retry_count + 1, max 5)
   │                             │ mark_failed (attempts<5) → next_retry_at
   ├──▶ security_running (claim) │
   │      │                      ▼
   │      │ crash → security_pending (re-picked, idempotent)
   │      │
   └──▶ security_failed ◀── QUARANTINE / FAIL / retry budget exhausted
          (quarantine_reason persisted; R2 → security_failed/)

ingestion side: ingesting → available | processing_failed (retry/dead-letter)
available = terminal success; R2 folder mirrors status at all times.
```
