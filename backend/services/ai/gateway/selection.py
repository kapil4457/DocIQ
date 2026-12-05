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


def resolve_chain(task: str) -> list[ModelChoice]:
    """The full candidate chain for a task: primary model first, then the
    configured fallbacks (different models and/or different providers)."""
    if task not in TASKS:
        raise ValueError(f"Unknown AI task: {task!r}")
    primary = ModelChoice(provider="", model=_model_for_task(task), task=task)
    return [primary] + _fallback_chain(task)


def default_for_task(task: str) -> str:
    """The primary model name for a task (call sites that always pass an
    explicit model use this)."""
    return _model_for_task(task)
