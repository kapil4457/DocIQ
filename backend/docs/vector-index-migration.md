# Vector index and embedding-dimension migration

Vector search is only correct when the query embedding dimension, the
`document_chunks.embedding` column dimension, and the ANN index definition all
agree. Changing any one of them without the others produces rows that are
written but silently unsearchable. This runbook keeps the three in lock-step
and makes the cutover observable.

## Invariants

- `RAG_EMBEDDING_DIMENSIONS` and `VECTOR_DIMENSION` must be equal. The
  application refuses to start when they differ.
- Every `document_chunks.embedding` value and every cache embedding comes from
  the same embedding model generation.
- Retrieval always filters by `organization_id`/`workspace_id` before the
  vector ordering, so an ANN scan can never widen tenant scope.
- ANN indexes are derived data. They can be dropped and rebuilt; the
  authoritative vectors live in the table.

## Coordinated dimension change

1. **Pause ingestion.** Stop the ingestion worker/queue consumers (or put the
   queue in maintenance) so no version is chunked while the schema is being
   changed. Existing retrieval stays online.
2. **Add the new column.** Do not alter the live column in place:
   `ALTER TABLE document_chunks ADD COLUMN embedding_next vector(<new_dim>)`.
   Keep the old column readable.
3. **Re-embed into the new column.** Process documents in organization order,
   batching by version. Record progress per `version_id` so a restart resumes
   instead of redoing work. Rows not yet re-embedded stay `NULL` in
   `embedding_next`.
4. **Dual-read window.** Retrieval selects the old column until the backfill
   reports complete. The backfill job verifies `COUNT(*) FILTER (WHERE
   embedding_next IS NULL) = 0` before signalling readiness.
5. **Build the ANN index on the new column.** Use `CREATE INDEX
   CONCURRENTLY` with the workload-appropriate operator class (see below).
6. **Cut over atomically.** In one transaction: rename `embedding` to
   `embedding_old`, rename `embedding_next` to `embedding`, update
   `VECTOR_DIMENSION`/`RAG_EMBEDDING_DIMENSIONS`, and invalidate the semantic
   cache (its old embeddings are in the previous dimension).
7. **Resume ingestion** after the cutover transaction commits. New chunks are
   embedded with the new model/dimension from the first write.
8. **Drop the old column and old index** after the rollback window. Keeping
   the old column temporarily is the rollback path: point the application
   back, invalidate the cache again, and resume.

Never run steps 2–6 while ingestion is writing chunks, and never leave the
application serving queries at a dimension different from the column.

## ANN index choice

| Workload | Index | Notes |
| --- | --- | --- |
| Read-mostly, high recall, frequent updates | HNSW (`vector_cosine_ops`) | Highest recall/latency trade-off; more memory. Build after backfill, not before. |
| Large, mostly-static corpus, memory constrained | IVFFlat (`vector_cosine_ops`) | Build after data exists so `lists` is meaningful; tune `probes` at query time. |
| Small corpus or exact-distance requirements | No ANN index | Sequential scan is fine and exact. |

Both index types support `CONCURRENTLY`; schedule the build outside peak
retrieval traffic. After bulk ingestion, `REINDEX INDEX CONCURRENTLY` (HNSW) or
rebuild IVFFlat lists so the index reflects the new distribution.

## Verification

Run `EXPLAIN (ANALYZE, BUFFERS)` for one retrieval query per workspace scope
before and after the change. The plan must:

- use the tenant/version composite indexes (`ix_document_chunks_scope_version`,
  `ix_document_versions_latest_available`) before vector ordering;
- show the ANN index (`Index Scan`) instead of `Seq Scan on document_chunks`
  once the corpus is large enough to justify it;
- return the same chunk ids for a fixed evaluation set at the old and new
  dimensions (after re-embedding), with recall@k and nDCG within the agreed
  tolerance.

Cache rows are keyed by watermark and model version; invalidating the cache
during cutover is mandatory because a cache row's embedding dimension must
match the query embedding dimension.
