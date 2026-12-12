"""Token estimation and prompt budgeting.

Default estimator: a script-aware heuristic (no tokenizer dependency). Latin
text is ~4 characters per token; CJK characters are billed roughly one token
each by every provider this deployment uses, so a plain chars/4 estimate
under-counts them by ~4x and breaks both prompt budgets and credit estimates.
A deployment that has a real provider tokenizer can install it with
``configure_model_token_counter`` — every accounting path then routes through
it.

Budget layout:

    total prompt budget (RAG_MAX_PROMPT_TOKENS)
    ├── overhead (system prompt scaffolding)   fixed
    ├── sources                                greedy fill by rank
    ├── history (verbatim recent turns)        capped share
    └── output reserve                         max_tokens for the answer
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger("app.ai.tokens")

# CJK scripts: one token per character is the conservative provider behavior.
_CJK_RE = re.compile(
    "["
    "\u2e80-\u2eff"      # CJK radicals supplement
    "\u3000-\u303f"      # CJK punctuation
    "\u3040-\u30ff"      # Hiragana + Katakana
    "\u3100-\u312f"      # Bopomofo
    "\u3200-\u32ff"      # Enclosed CJK
    "\u3400-\u4dbf"      # CJK unified ideographs extension A
    "\u4e00-\u9fff"      # CJK unified ideographs
    "\uac00-\ud7af"      # Hangul syllables
    "\uf900-\ufaff"      # CJK compatibility ideographs
    "\U00020000-\U0003134f"  # CJK extensions B-G
    "]"
)

# Optional deployment-installed tokenizer: (text, model) -> token count.
_model_token_counter: Callable[[str, str | None], int] | None = None


def configure_model_token_counter(
    counter: Callable[[str, str | None], int] | None,
) -> None:
    """Install (or clear) a provider/model-specific token counter.

    The counter must return the token count for ``text`` under ``model``.
    A failing counter never breaks accounting: the built-in estimator is
    used instead and the failure is logged once per call site.
    """
    global _model_token_counter
    _model_token_counter = counter


def _heuristic_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    return max(1, cjk + (other + 3) // 4)


def estimate_tokens(text: str, model: str | None = None) -> int:
    """Token estimate for prompt budgeting and credit reservation.

    Uses the installed model-aware counter when available, otherwise the
    script-aware heuristic (CJK ≈ 1 token/char, other text ≈ 4 chars/token).
    """
    if not text:
        return 0
    if _model_token_counter is not None:
        try:
            return max(1, int(_model_token_counter(text, model)))
        except Exception as exc:  # noqa: BLE001 — accounting falls back, never fails
            logger.warning("Model token counter failed (%s); using heuristic", exc)
    return _heuristic_tokens(text)


def estimate_tokens_for_chars(char_count: int, model: str | None = None) -> int:
    """Token estimate from a character COUNT without materializing the text.

    Credit estimates run before every provider call; allocating a string of
    the full prompt size just to measure it is a pointless memory copy (and
    was O(prompt) garbage per attempt). The caller has the count already.
    """
    try:
        count = max(0, int(char_count or 0))
    except (TypeError, ValueError):
        return 0
    if not count:
        return 0
    # The char-only path cannot distinguish CJK; assume the conservative
    # 4-chars-per-token density used by the English corpus.
    return max(1, (count + 3) // 4)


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
