"""Token estimation and prompt budgeting.

Uses the chars/4 heuristic (same as the chunker in document_service) — no
tokenizer dependency. Budget layout:

    total prompt budget (RAG_MAX_PROMPT_TOKENS)
    ├── overhead (system prompt scaffolding)   fixed
    ├── sources                                greedy fill by rank
    ├── history (verbatim recent turns)        capped share
    └── output reserve                         max_tokens for the answer
"""

from dataclasses import dataclass


def estimate_tokens(text: str) -> int:
    """Heuristic token estimate; ~4 chars per token for English + code."""
    if not text:
        return 0
    return max(1, len(text) // 4)


@dataclass(frozen=True)
class PromptBudget:
    """Resolved token budgets for one generation request."""

    total: int
    overhead: int
    output_reserve: int
    history_budget: int
    sources_budget: int

    @classmethod
    def resolve(cls, config) -> "PromptBudget":
        overhead = config.prompt_overhead_tokens
        output_reserve = config.max_output_tokens
        history_budget = int(
            (config.max_prompt_tokens - overhead - output_reserve) * config.history_share
        )
        sources_budget = config.max_prompt_tokens - overhead - output_reserve - history_budget
        return cls(
            total=config.max_prompt_tokens,
            overhead=overhead,
            output_reserve=output_reserve,
            history_budget=max(history_budget, 0),
            sources_budget=max(sources_budget, 0),
        )
