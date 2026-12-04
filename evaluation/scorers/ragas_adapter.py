"""Ragas adapter (optional): faithfulness, answer relevancy, context
precision/recall. Skips gracefully when ragas is not installed or the judge
key is missing — a skipped metric never fails a case."""

from __future__ import annotations

from typing import Any

try:
    from ragas import evaluate as ragas_evaluate  # noqa: F401
    from ragas.metrics import (  # noqa: F401
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )
    from datasets import Dataset  # noqa: F401
    RAGAS_AVAILABLE = True
except Exception:  # ImportError or ragas' own transitive issues
    RAGAS_AVAILABLE = False


def ragas_available() -> bool:
    return RAGAS_AVAILABLE


RAGAS_METRIC_NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def _skip_all_ragas(detail: str) -> list[dict]:
    """Emit one named skip entry PER metric — never a single generic 'ragas'
    entry. The required-metric completeness check in the runner looks for
    exact metric names; a generic aggregate would hide that faithfulness was
    never evaluated."""
    return [{"metric": m, "value": None, "min": None, "pass": None,
             "detail": detail, "failure_type": "skipped"} for m in RAGAS_METRIC_NAMES]


def score_rag_metrics(ctx) -> list[dict]:
    """Runs the four core RAG metrics for one case. Uses the judge model for
    all LLM-backed steps (set via Ragas' global LLM config). Returns
    [{metric, value, min, pass, detail}] with skips when unavailable."""
    if not RAGAS_AVAILABLE:
        return _skip_all_ragas("ragas not installed — install via `uv pip install ragas datasets`")

    gold_answer = (ctx.expected().get("gold_answer") or "").strip()
    # "Not covered" answers make faithfulness/context precision meaningless:
    # the claim "the KB has no X" is never in the retrieved context. Ragas
    # measures whether an answer is grounded in evidence; unanswerable cases
    # are already scored deterministically (not_found_when_unanswerable).
    if ctx.expected().get("unanswerable"):
        return _skip_all_ragas("skipped for unanswerable cases (groundedness not applicable)")
    # Ragas needs the retrieved CONTEXT TEXT, not IDs — pull it from the
    # audit trace's retrieval row (sources carry chunk refs, not text), so we
    # reconstruct context from the source pool blocks stored in trace steps.
    context_texts = _context_texts(ctx)
    if not context_texts:
        return _skip_all_ragas("no retrieved context text available for ragas")

    data = {
        "question": [ctx.case["flow"]["input"]],
        "answer": [ctx.answer_text],
        "contexts": [context_texts],
        "ground_truth": [gold_answer or ctx.answer_text],
        "reference": [gold_answer or ctx.answer_text],
    }
    try:
        from ragas import evaluate
        from langchain_openai import ChatOpenAI
    except Exception as exc:
        return _skip_all_ragas(f"ragas deps unavailable: {exc}")

    from config import get_eval_config
    conf = get_eval_config()
    if not conf.judge_api_key:
        return _skip_all_ragas("EVAL_JUDGE_API_KEY not configured")

    judge_llm = ChatOpenAI(
        model=conf.judge_model, temperature=0,
        api_key=conf.judge_api_key, base_url=conf.judge_base_url,
        # Route ragas' LLM usage into the per-case judge accounting (same
        # counters the cost budget enforces on).
        callbacks=ctx.judge.langchain_callbacks() if ctx.judge else [],
    )
    metrics = [faithfulness, answer_relevancy]
    if gold_answer:
        metrics += [context_precision, context_recall]

    try:
        result = evaluate(
            Dataset.from_dict(data),
            metrics=metrics,
            llm=judge_llm,
            embeddings=_judge_embeddings(),
            raise_exceptions=False,
        )
    except Exception as exc:
        return _skip_all_ragas(f"ragas run failed: {exc}")

    out = []
    thresholds = {"faithfulness": 0.80, "answer_relevancy": 0.70,
                  # Tiny corpus (~7 chunks/doc, top-k=4): one relevant chunk in
                  # a 3-chunk window (≈0.33) is well above the ~0.2 random floor
                  # and normal quality — 0.5 punished correct answers for the
                  # filler chunks a narrow question legitimately retrieves.
                  "context_precision": 0.34, "context_recall": 0.70}
    for m in metrics:
        name = m.name
        try:
            value = float(result.to_pandas()[name].iloc[0])
        except Exception:
            value = None
        if value is None or value != value:  # None or NaN → no score produced
            out.append({"metric": name, "value": None, "min": None, "pass": None,
                        "detail": "no score produced", "failure_type": "skipped"})
            continue
        mn = thresholds.get(name, 0.7)
        # epsilon absorbs ragas' ensembling float noise (0.49999999995 == 0.5)
        out.append({"metric": name, "value": value, "min": mn, "pass": bool(value >= mn - 1e-6),
                    "detail": "", "failure_type": "reasoning" if name in ("faithfulness", "answer_relevancy") else "retrieval"})
    return out


def _version_label(ctx, version_id: str) -> str | None:
    """Resolve a chunk's version_id to its version label (v1/v2/...) using
    the goldens manifest: version_ids lists run parallel to the case's
    requested versions per document."""
    for doc in (ctx.goldens.get("documents") or []):
        ids = doc.get("version_ids") or []
        if version_id in ids:
            labels = doc.get("versions") or []
            try:
                return labels[ids.index(version_id)]
            except (IndexError, TypeError):
                return None
    return None


def _context_texts(ctx) -> list[str]:
    """Fetch REAL retrieved chunk text from document_chunks (read-only DB
    access) for the case's sources — ragas faithfulness needs the actual
    evidence text, not metadata. Each context is prefixed with its document
    name, version label and heading_path so gold answers that reference
    section numbers or versions ("clause 4.2 (v2)") can be attributed."""
    sources = (ctx.trace.get("retrieval") or {}).get("sources", []) or []
    sources = [s for s in sources if s.get("chunk_id")]
    if not sources:
        return []
    chunk_ids = [s["chunk_id"] for s in sources]
    try:
        from adapters.db_reader import _read
        rows = _read(
            "SELECT chunk_id, content, metadata_json FROM document_chunks WHERE chunk_id = ANY(:ids)",
            {"ids": chunk_ids},
        )
        by_id = {r["chunk_id"]: r for r in rows}
        texts = []
        for s in sources:
            row = by_id.get(s["chunk_id"])
            if not row:
                continue
            meta = row.get("metadata_json") or {}
            doc_name = meta.get("source_file") or ""
            label = _version_label(ctx, s.get("version_id") or "")
            heading_path = meta.get("heading_path") or []
            parts = []
            if doc_name:
                parts.append(f"{doc_name}" + (f" (version {label})" if label else ""))
            if heading_path:
                parts.append(" > ".join(heading_path))
            prefix = "\n".join(parts)
            body = row["content"]
            texts.append(f"{prefix}\n{body}" if prefix else body)
        return [t for t in texts if t.strip()]
    except Exception:
        return []


def _judge_embeddings():
    """Ragas needs an embeddings object for answer_relevancy; use the same
    judge provider's embedding endpoint if configured, else ragas' default."""
    try:
        from langchain_openai import OpenAIEmbeddings
        from config import get_eval_config
        conf = get_eval_config()
        return OpenAIEmbeddings(model=conf.judge_embedding_model,
                                api_key=conf.judge_api_key,
                                base_url=conf.judge_base_url)
    except Exception:
        return None


# Mock mode must be zero-cost: this scorer judges model output and would
# otherwise make provider calls against scripted responses.
score_rag_metrics.requires_judge = True

score_rag_metrics.skip_metrics = RAGAS_METRIC_NAMES
