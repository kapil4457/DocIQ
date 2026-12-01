"""Intent classifier interface — routes each query to the right flow.

Known intents (extensible): document_qa (default), version_comparison,
chit_chat. Unknown/low-confidence classification fails open to document_qa.
Future intents (tool_use etc.) plug into the same ABC.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

logger = logging.getLogger("app.ai.classifiers")

INTENT_DOCUMENT_QA = "document_qa"
INTENT_VERSION_COMPARISON = "version_comparison"
INTENT_CHIT_CHAT = "chit_chat"
KNOWN_INTENTS = (INTENT_DOCUMENT_QA, INTENT_VERSION_COMPARISON, INTENT_CHIT_CHAT)


@dataclass(frozen=True)
class ClassificationResult:
    intent: str
    confidence: float
    classifier: str
    # True when the query appears to ask multiple distinct things — triggers
    # LLM decomposition into sub-queries (multi-intent fan-out).
    is_compound: bool = False


@dataclass(frozen=True)
class SubQuery:
    """One decomposed sub-question with its fixed intent.

    Sub-queries NEVER re-classify (depth-1 fan-out) — this terminates the
    cycle; true recursive planning belongs to the future agent loop.
    """

    intent: str
    sub_query: str
    confidence: float = 1.0


class IntentClassifierError(RuntimeError):
    pass


class BaseIntentClassifier(ABC):
    name: str = "base"

    @abstractmethod
    def classify(self, query: str, history_snippet: str, timeout: float) -> ClassificationResult:
        """Classify one user query. Implementations must never raise on
        provider errors — callers fail open — but validation errors are fine."""
        raise NotImplementedError


def normalize_intent(
    intent: str | None,
    confidence: float | None,
    source: str,
    is_compound: bool | None = None,
) -> ClassificationResult:
    """Guardrail: map anything unknown/low-confidence to the default intent."""
    label = (intent or "").strip().lower()
    if label not in KNOWN_INTENTS:
        return ClassificationResult(INTENT_DOCUMENT_QA, 0.0, source, is_compound=bool(is_compound))
    try:
        conf = float(confidence if confidence is not None else 1.0)
    except (TypeError, ValueError):
        conf = 1.0
    return ClassificationResult(label, conf, source, is_compound=bool(is_compound))
