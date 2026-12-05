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

No env knobs: models and chains live in the DB (ai_model_catalog +
ai_org_model_config, platform super admin). This module provides the
BOOTSTRAP seed (FALLBACK_POOLS — the initial models seeded into the DB) and
the LAST-RESORT chain used when the DB is unreachable or an org has no
override. All env-based model config (RAG_MODEL_*, RAG_FALLBACK_*) is gone.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

TASKS = ("generation", "routing", "light", "embedding")

@dataclass(frozen=True)
class ModelChoice:
    provider: str      # "" = primary provider (AI_GATEWAY_PROVIDER)
    model: str
    task: str


def _model_for_task(task: str) -> str:
    if task == "embedding":
        return os.getenv("RAG_EMBEDDING_MODEL", "")
    pool = FALLBACK_POOLS.get(task, [])
    return pool[0] if pool else os.getenv("RAG_RESPONSE_MODEL", "")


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
    "generation": ["Qwen/Qwen3-30B-A3B-Instruct-2507", "openai/gpt-oss-120b", "zai-org/GLM-5.3-Flash"],
    "routing": ["Qwen/Qwen3-30B-A3B-Instruct-2507", "openai/gpt-oss-120b", "zai-org/GLM-5.3-Flash"],
    "light": ["Qwen/Qwen3-30B-A3B-Instruct-2507", "openai/gpt-oss-120b", "zai-org/GLM-5.3-Flash"],
}

FALLBACK_LAYERS = 3  # including the primary


def resolve_chain(task: str) -> list[ModelChoice]:
    """The full candidate chain for a task: primary model first, then the
    3-layer fallback (default or env-configured). Deduplicated by model.

    The chain is purely from FALLBACK_POOLS — per-org overrides live in
    ai_org_model_config (DB), managed by the platform super admin."""
    if task not in TASKS:
        raise ValueError(f"Unknown AI task: {task!r}")
    primary = ModelChoice(provider="", model=_model_for_task(task), task=task)
    if task == "embedding":
        # Dimension invariant: no silent vector-space changes.
        return [primary]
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
