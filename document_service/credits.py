"""AI-credit ledger writes for INGESTION spend.

The document_service worker performs the embedding calls that ingest a
document — that spend belongs to the uploader's credit balance and must
appear in the org's billing rollup alongside response-generation spend.

Boundary: this module writes to the SHARED `ai_credit_usage` table via raw
SQL — the worker never imports backend code; the schema is the contract.
Pricing is computed here with the same provider:model table semantics the
backend uses (backend/services/ai/credits/pricing.py), duplicated ONLY as
the raw pricing JSON source (RAG_MODEL_PRICES env) — the worker reads the
same env var so both sides agree on prices without sharing code.

Attribution: the uploader is the version's createdBy (whoever registered the
document consumes the embedding spend). task='ingestion' distinguishes these
rows from response-generation rows in every stat/query.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone

from sqlalchemy import text

from document_service.database import engine

logger = logging.getLogger("document_service.credits")

_FALLBACK_INPUT_PER_M = 0.50
_FALLBACK_OUTPUT_PER_M = 1.50
_DEFAULT_PRICES: dict[str, dict[str, float]] = {
    "Qwen/Qwen3-Embedding-8B": {"input": 0.02, "output": 0.0},
    "nebius:Qwen/Qwen3-Embedding-8B": {"input": 0.02, "output": 0.0},
}


def _prices() -> dict[str, dict[str, float]]:
    raw = os.getenv("RAG_MODEL_PRICES", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return {
            str(model): {"input": float(p.get("input", _FALLBACK_INPUT_PER_M)),
                         "output": float(p.get("output", _FALLBACK_OUTPUT_PER_M))}
            for model, p in (parsed or {}).items()
        }
    except (ValueError, TypeError):
        return {}


def cost_cents(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> int:
    """Same integer math as the backend's pricing module (kept in sync)."""
    table = {**_DEFAULT_PRICES, **_prices()}
    entry = table.get(f"{provider}:{model}") or table.get(model) or {}
    in_per_tok = float(entry.get("input", _FALLBACK_INPUT_PER_M)) / 1_000_000
    out_per_tok = float(entry.get("output", _FALLBACK_OUTPUT_PER_M)) / 1_000_000
    micro_usd = prompt_tokens * in_per_tok * 1_000_000 + completion_tokens * out_per_tok * 1_000_000
    return int(micro_usd // 10_000) + (1 if micro_usd % 10_000 else 0)


def current_period(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"{now.year:04d}-{now.month:02d}"


def record_ingestion_usage(
    *,
    organization_id: uuid.UUID,
    workspace_id: uuid.UUID | None,
    version_id: uuid.UUID,
    provider: str,
    model: str,
    prompt_tokens: int,
) -> None:
    """Write one ledger row for this document's embedding spend, attributed to
    the uploader (document_versions.createdBy). Best-effort: a ledger failure
    must never fail the ingestion."""
    if not organization_id or int(prompt_tokens or 0) <= 0:
        return
    try:
        with engine.begin() as conn:
            owner_row = conn.execute(
                text('SELECT "createdBy" FROM document_versions WHERE "versionId" = :vid'),
                {"vid": str(version_id)},
            ).first()
            uploader = owner_row[0] if owner_row else None
            if uploader is None:
                logger.warning("No uploader found for version %s; ingestion spend not ledgered", version_id)
                return
            conn.execute(text("""
            INSERT INTO ai_credit_usage
                (id, organization_id, user_id, period, task, provider, model,
                 prompt_tokens, completion_tokens, cost_cents, failed,
                 "createdAt", "createdBy", "modifiedAt", "modifiedBy")
            VALUES
                (gen_random_uuid(), :org, :user, :period, 'ingestion', :provider, :model,
                 :prompt_tokens, 0, :cost_cents, FALSE,
                 NOW(), :user, NOW(), :user)
        """), {
                "org": str(organization_id),
                "user": str(uploader),
                "period": current_period(),
                "provider": provider or "unknown",
                "model": model or "unknown",
                "prompt_tokens": int(prompt_tokens),
                "cost_cents": cost_cents(provider, model, int(prompt_tokens), 0),
            })
    except Exception as exc:  # noqa: BLE001
        logger.error("Ingestion credit ledger write FAILED: %s", exc)
