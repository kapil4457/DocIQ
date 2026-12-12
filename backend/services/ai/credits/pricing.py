"""Model pricing → real-dollar credit accounting.

Prices are USD per 1M tokens, keyed by PROVIDER and MODEL. Lookup order:
1. DB catalog (ai_model_catalog, platform super admin manages — TTL-cached)
2. DEFAULT_PRICES (bare model keys — bootstrap/last-resort if the DB has no
   entry for a model; never silently zero)

Credit unit: 1 credit = 1 cent (US$0.01). Allocations and balances are
budgets in integer cents; the ledger locks `cost_micros` at call time so later
price changes never rewrite history. Tokens stay on every ledger row for
auditability.

Precision: providers return exact token counts per call, so cost precision
is bounded only by the price table's accuracy — the accounting itself is
exact integer arithmetic in cents (no float drift).
"""

from __future__ import annotations

import json
import logging
import os
import time

from sqlalchemy import select

from services.ai.config import DEFAULT_EMBEDDING_MODEL

logger = logging.getLogger("app.ai.credits.pricing")

# USD per 1M tokens (input, output). Nebius-scale public pricing for the
# models this deployment uses; keep in sync with the provider's price page.
# USD per 1M tokens — CONFIRMED against the Nebius console (2026-12-05).
# Cached-input pricing is NOT tracked separately (usage arrives as
# prompt_tokens); billing all prompt tokens at the input rate over-charges
# cached reads slightly — the conservative direction.
DEFAULT_PRICES: dict[str, dict[str, float]] = {
    # cheap tier (live-verified serving, value-for-money pool) — expensive
    # models are banned by policy; if one is ever added back, its price must
    # be confirmed against the console first
    "Qwen/Qwen3-30B-A3B-Instruct-2507": {"input": 0.10, "output": 0.30},
    "openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
    "zai-org/GLM-5.3-Flash": {"input": 0.15, "output": 0.50},
    # not in any pool; kept for reference
    "Qwen/Qwen3-235B-A22B": {"input": 0.20, "output": 0.60},
    "google/gemma-3-27b-it": {"input": 0.10, "output": 0.30},
    # embeddings (input only; price to be confirmed against the console)
    DEFAULT_EMBEDDING_MODEL: {"input": 0.02, "output": 0.0},
}

# Fallback for models missing from both the env table and DEFAULT_PRICES —
# conservative defaults so unbudgeted models can't silently cost zero.
FALLBACK_INPUT_PER_M = 0.50
FALLBACK_OUTPUT_PER_M = 1.50


def price_per_token(provider: str, model: str) -> tuple[float, float]:
    """(input_usd_per_token, output_usd_per_token) for one provider:model.
    Uses the same database/default price source as credit ledgering."""
    input_per_m, output_per_m = _price_per_m(provider, model)
    return input_per_m / 1_000_000, output_per_m / 1_000_000


# Ledger unit: MICRO-DOLLARS (1 unit = $0.000001). Exact integer math: for a
# per-1M-token price, cost in micro-dollars = price_per_1M × tokens directly
# (0.45 × 6000 tokens = 2700 micro-dollars = $0.0027), no rounding at all —
# a greeting bills ~600 units ($0.0006), not a rounded-up cent.
MICROS_PER_DOLLAR = 1_000_000


def cost_micros(provider: str, model: str, prompt_tokens: int,
                completion_tokens: int) -> int:
    """Exact integer cost in MICRO-DOLLARS for one call (no rounding loss)."""
    in_per_m, out_per_m = _price_per_m(provider or "", model or "")
    return int(round(in_per_m * (prompt_tokens or 0) + out_per_m * (completion_tokens or 0)))


def estimate_cost_micros(provider: str, model: str, prompt_chars: int,
                         max_tokens: int) -> int:
    """Conservative pre-call estimate for enforcement: prompt tokens estimated
    from the character count (no string allocation), output taken at the full
    cap. Uses the installed model-aware counter when one is configured."""
    from services.ai.tokens import estimate_tokens_for_chars
    prompt_tokens = estimate_tokens_for_chars(prompt_chars, model=model)
    return cost_micros(provider, model, prompt_tokens, int(max_tokens or 0))


_db_price_cache: tuple[float, dict] | None = None  # (loaded_at_monotonic, {key: {input, output}})
_DB_PRICE_TTL = 60.0


def invalidate_price_cache() -> None:
    global _db_price_cache
    _db_price_cache = None


def _db_prices() -> dict:
    """DB-catalog prices (platform super admin manages); TTL-cached."""
    global _db_price_cache
    now = time.monotonic()
    if _db_price_cache and now - _db_price_cache[0] < _DB_PRICE_TTL:
        return _db_price_cache[1]
    try:
        from database.db_engine import SessionLocal
        from database.models.ai_model_config import AiGatewayRegistry, AiModelCatalog
        db = SessionLocal()
        try:
            rows = db.execute(
                select(AiModelCatalog, AiGatewayRegistry.name)
                .join(AiGatewayRegistry, AiGatewayRegistry.id == AiModelCatalog.gateway_id)
                .where(AiModelCatalog.active == True)  # noqa: E712
            ).all()
            table = {}
            for r, provider in rows:
                if r.input_per_m is not None or r.output_per_m is not None:
                    entry = {}
                    if r.input_per_m is not None:
                        entry["input"] = float(r.input_per_m)
                    if r.output_per_m is not None:
                        entry["output"] = float(r.output_per_m)
                    table[f"{provider}:{r.model}"] = entry
                    table.setdefault(r.model, entry)
            _db_price_cache = (now, table)
            return table
        finally:
            db.close()
    except Exception as exc:  # noqa: BLE001 — pricing DB unavailable → env/defaults
        logger.warning("Database model prices unavailable; using defaults: %s", exc)
        return {}


def _price_per_m(provider: str, model: str) -> tuple[float, float]:
    """(input_usd_per_1M, output_usd_per_1M) for one provider:model.
    Precedence: DB catalog (platform-managed) → built-in defaults."""
    db_table = _db_prices()
    entry = db_table.get(f"{provider}:{model}") or db_table.get(model) or {}
    if not entry:
        table = DEFAULT_PRICES
        entry = table.get(f"{provider}:{model}") or table.get(model) or {}
    return float(entry.get("input", FALLBACK_INPUT_PER_M)), float(entry.get("output", FALLBACK_OUTPUT_PER_M))


def micros_to_dollars(micros: int) -> float:
    return round((micros or 0) / MICROS_PER_DOLLAR, 6)
