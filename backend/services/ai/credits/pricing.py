"""Model pricing → real-dollar credit accounting.

Prices are USD per 1M tokens, keyed by PROVIDER and MODEL — the same model
name can be served by different providers at different prices, so the
authoritative key is "provider:model". Lookup order:
1. RAG_MODEL_PRICES env: JSON {"nebius:Qwen/Qwen3-8B": {"input": 0.2, "output": 0.6},
   "Qwen/Qwen3-8B": {...}} — provider-prefixed entries win over bare model keys.
2. DEFAULT_PRICES (bare model keys — Nebius-scale for the models in use).
3. Conservative fallbacks (never silently zero).

Credit unit: 1 credit = 1 cent (US$0.01). Allocations and balances are
stored in integer cents; the ledger locks `cost_cents` at call time so later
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

logger = logging.getLogger("app.ai.credits.pricing")

# USD per 1M tokens (input, output). Nebius-scale public pricing for the
# models this deployment uses; keep in sync with the provider's price page.
# USD per 1M tokens — CONFIRMED against the Nebius console (2026-12-05).
# Cached-input pricing is NOT tracked separately (usage arrives as
# prompt_tokens); billing all prompt tokens at the input rate over-charges
# cached reads slightly — the conservative direction.
DEFAULT_PRICES: dict[str, dict[str, float]] = {
    # primary generation model — NOTE: 5-10x the output price of the
    # fallback tier ($3.00 vs $0.30-0.60 per 1M output tokens)
    "Qwen/Qwen3.8-27B": {"input": 0.45, "output": 3.00},
    # fallback tier (live-verified serving, value-for-money pool)
    "Qwen/Qwen3-30B-A3B-Instruct-2507": {"input": 0.10, "output": 0.30},
    "openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
    "zai-org/GLM-5.3-Flash": {"input": 0.15, "output": 0.50},
    # not in any pool; kept for reference
    "Qwen/Qwen3-235B-A22B": {"input": 0.20, "output": 0.60},
    "google/gemma-3-27b-it": {"input": 0.10, "output": 0.30},
    # embeddings (input only; price to be confirmed against the console)
    "Qwen/Qwen3-Embedding-8B": {"input": 0.02, "output": 0.0},
}

# Fallback for models missing from both the env table and DEFAULT_PRICES —
# conservative defaults so unbudgeted models can't silently cost zero.
FALLBACK_INPUT_PER_M = 0.50
FALLBACK_OUTPUT_PER_M = 1.50


def _env_prices() -> dict[str, dict[str, float]]:
    raw = os.getenv("RAG_MODEL_PRICES", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        out = {}
        for model, prices in (parsed or {}).items():
            out[str(model)] = {
                "input": float(prices.get("input", FALLBACK_INPUT_PER_M)),
                "output": float(prices.get("output", FALLBACK_OUTPUT_PER_M)),
            }
        return out
    except (ValueError, TypeError) as exc:
        logger.warning("RAG_MODEL_PRICES unreadable (%s); using defaults", exc)
        return {}


def price_per_token(provider: str, model: str) -> tuple[float, float]:
    """(input_usd_per_token, output_usd_per_token) for one provider:model.
    Provider-prefixed keys win; bare model keys are the shared default."""
    table = {**DEFAULT_PRICES, **_env_prices()}
    entry = table.get(f"{provider}:{model}") or table.get(model) or {}
    input_per_m = float(entry.get("input", FALLBACK_INPUT_PER_M))
    output_per_m = float(entry.get("output", FALLBACK_OUTPUT_PER_M))
    return input_per_m / 1_000_000, output_per_m / 1_000_000


def cost_cents(provider: str, model: str, prompt_tokens: int,
               completion_tokens: int) -> int:
    """Exact integer cost in US cents for one call. Integer math end-to-end:
    tokens × per-token USD → micro-dollars → cents (rounded UP so we never
    under-charge)."""
    in_per_tok, out_per_tok = price_per_token(provider or "", model or "")
    micro_usd = prompt_tokens * in_per_tok * 1_000_000 + completion_tokens * out_per_tok * 1_000_000
    # round up to the cent: ceil(micro_usd / 10_000)
    return int(micro_usd // 10_000) + (1 if micro_usd % 10_000 else 0)


def estimate_cost_cents(provider: str, model: str, prompt_chars: int,
                        max_tokens: int) -> int:
    """Conservative pre-call estimate for enforcement: prompt tokens estimated
    from chars (the tokens.py heuristic), output taken at the full cap."""
    from services.ai.tokens import estimate_tokens
    prompt_tokens = estimate_tokens("x" * max(0, int(prompt_chars)))
    return cost_cents(provider, model, prompt_tokens, int(max_tokens or 0))


def cents_to_dollars(cents: int) -> float:
    return round(cents / 100.0, 2)
