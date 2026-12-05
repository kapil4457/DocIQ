"""Task-based model selection.

The gateway resolves WHICH model serves a call from the TASK it performs,
not from a single global knob. A reasoning model is excellent for
agentic generation and wasteful/expensive for one-line chit-chat replies
(Qwen3-class models burn their entire output budget on the reasoning
trace before answering — hitting the cap with no answer emitted).

Tasks:
- generation    : agentic loop turns, answer synthesis (primary, reasoning-capable)
- routing       : pipeline-mode router calls (structured JSON, fast)
- light         : chit-chat replies, history summaries (cheap, non-reasoning)
- embedding     : embed_query (fixed by RAG_EMBEDDING_MODEL — matching the
                  ingestion embedding is a hard invariant, NOT a preference)

Env knobs (all optional; sensible fallbacks to RAG_RESPONSE_MODEL):
- RAG_MODEL_GENERATION, RAG_MODEL_ROUTING, RAG_MODEL_LIGHT
- RAG_FALLBACK_<TASK> — comma-separated "provider:model" fallback chain,
  e.g. RAG_FALLBACK_GENERATION="openai:gpt-4.1-mini,google/gemma-3-27b-it"
  (provider omitted → the primary provider). "none" disables fallbacks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

TASKS = ("generation", "routing", "light", "embedding")

_MODEL_ENV = {
    "generation": "RAG_MODEL_GENERATION",
    "routing": "RAG_MODEL_ROUTING",
    "light": "RAG_MODEL_LIGHT",
}


@dataclass(frozen=True)
class ModelChoice:
    provider: str      # "" = primary provider (AI_GATEWAY_PROVIDER)
    model: str
    task: str


def _model_for_task(task: str) -> str:
    if task in _MODEL_ENV:
        return os.getenv(_MODEL_ENV[task]) or os.getenv("RAG_RESPONSE_MODEL", "")
    if task == "embedding":
        return os.getenv("RAG_EMBEDDING_MODEL", "")
    raise ValueError(f"Unknown AI task: {task!r}")


def _fallback_chain(task: str) -> list[ModelChoice]:
    """Parse RAG_FALLBACK_<TASK>="provider:model,provider:model". The
    provider part may be empty (primary provider). """
    raw = os.getenv(f"RAG_FALLBACK_{task.upper()}", "").strip()
    if not raw or raw.lower() == "none":
        return []
    primary_provider = os.getenv("AI_GATEWAY_PROVIDER", "")
    chain: list[ModelChoice] = []
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" in entry:
            provider, _, model = entry.partition(":")
        else:
            provider, model = primary_provider, entry
        if not model:
            continue
        chain.append(ModelChoice(provider=provider, model=model, task=task))
    return chain


# 3-layer fallback: primary → fallback 1 → fallback 2, on DIFFERENT model
# families so one model-family outage (e.g. gemma serving hanging) is
# survivable. The pool is ordered for the common primary; whatever the
# primary resolves to, the chain takes the next two DISTINCT models from the
# pool — so every generation task always yields three distinct layers.
# Env (RAG_FALLBACK_<TASK>) overrides; "none" opts out. The embedding task is
# the deliberate exception: a fallback embedding model would change the vector
# space of the index/query — the dimension invariant requires failing fast,
# never silently switching.
# VALUE-FOR-MONEY + QUALITY-CONSISTENCY policy: every layer of a task's
# chain must be gemma-class-or-better for that task's purpose — a reply must
# be indistinguishable in quality regardless of which layer served it.
# LIVE-VERIFIED on Nebius (5-token pings, 2026-12-05): Qwen3-30B-A3B-Instruct
# 917ms, gpt-oss-120b 933ms, GLM-5.3-Flash 1225ms. gemma-3-27b-it is
# EXCLUDED — its serving endpoint hangs intermittently. Nemotron-Nano was
# also dropped: a cheap-tier backstop would break quality consistency.
# - Qwen3-30B-A3B-Instruct: MoE (3B active) — ≈gemma-27B capability at ≤gemma price
# - gpt-oss-120b: MoE (~5B active) — above gemma capability, same low band
# - GLM-5.3-Flash: Flash-tier serving — gemma-class general instruct
# EXPENSE POLICY: expensive models are banned entirely. Every task's primary
# is the strongest cheap model (Qwen3-30B-A3B-Instruct, $0.10/$0.30 per 1M);
# the pools hold the other verified cheap models (all ≤$0.60/M output), so
# every layer of every chain costs the same cheap-tier band.
FALLBACK_POOLS: dict[str, list[str]] = {
    "generation": ["openai/gpt-oss-120b", "zai-org/GLM-5.3-Flash", "Qwen/Qwen3-30B-A3B-Instruct-2507"],
    "routing": ["openai/gpt-oss-120b", "zai-org/GLM-5.3-Flash", "Qwen/Qwen3-30B-A3B-Instruct-2507"],
    "light": ["openai/gpt-oss-120b", "zai-org/GLM-5.3-Flash", "Qwen/Qwen3-30B-A3B-Instruct-2507"],
}

FALLBACK_LAYERS = 3  # including the primary


def resolve_chain(task: str) -> list[ModelChoice]:
    """The full candidate chain for a task: primary model first, then the
    3-layer fallback (default or env-configured). Deduplicated by model.

    RAG_FALLBACK_<TASK> semantics:
    - unset      → the 3-layer default chain (primary + two cross-family models)
    - "none"     → explicit opt-out: single-model chain, no fallback
    - a list     → exactly that chain (1 entry = no fallback, N > 3 allowed)"""
    if task not in TASKS:
        raise ValueError(f"Unknown AI task: {task!r}")
    primary = ModelChoice(provider="", model=_model_for_task(task), task=task)
    if task == "embedding":
        # Dimension invariant: no silent vector-space changes.
        return [primary]
    env_raw = os.getenv(f"RAG_FALLBACK_{task.upper()}", "").strip()
    if env_raw.lower() == "none":
        return [primary]
    fallbacks = _fallback_chain(task)
    if fallbacks:
        ordered = [primary] + fallbacks
    else:
        pool = [m for m in FALLBACK_POOLS.get(task, []) if m != primary.model]
        ordered = [primary] + [ModelChoice(provider="", model=m, task=task)
                               for m in pool[: FALLBACK_LAYERS - 1]]
    seen = set()
    chain = []
    for choice in ordered:
        if choice.model not in seen:
            chain.append(choice)
            seen.add(choice.model)
    return chain


def default_for_task(task: str) -> str:
    """The primary model name for a task (call sites that always pass an
    explicit model use this)."""
    return _model_for_task(task)
