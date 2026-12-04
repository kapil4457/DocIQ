"""Intent classifier interface — routes each query to the right flow.

Known intents (extensible): document_qa (default), version_comparison,
small_talk. Unknown/low-confidence classification fails open to document_qa.
Future intents (tool_use etc.) plug into the same ABC.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

logger = logging.getLogger("app.ai.classifiers")

INTENT_DOCUMENT_QA = "document_qa"
INTENT_VERSION_COMPARISON = "version_comparison"
INTENT_SMALL_TALK = "small_talk"
# Back-compat alias: legacy rows and older code paths still reference it.
INTENT_CHIT_CHAT = INTENT_SMALL_TALK
KNOWN_INTENTS = (INTENT_DOCUMENT_QA, INTENT_VERSION_COMPARISON, INTENT_SMALL_TALK)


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


# Deterministic greeting detection: pure greetings are ALWAYS chit_chat,
# even when every classifier is down (out of credits, network down). Checked
# before any model call.
import re as _re

_GREETING_RE = _re.compile(
    r"^(hi|hello|hey|heya|hiya|hola|yo|sup|greetings|namaste|good\s*"
    r"(?:morning|afternoon|evening|day)|thanks|thank\s*you|thankyou)"
    r"(\s+(there|documate|documate!|team|everyone|all|folks))?"
    r"[!.,?\s]*$",
    _re.IGNORECASE,
)


def is_greeting(query: str) -> bool:
    """True when the ENTIRE query is a greeting/thanks — no other content.

    Collapses repeated characters first ("hiiiii" → "hi", "heyyyy" → "hey").
    """
    text = (query or "").strip()
    if not text or len(text) > 40:
        return False
    collapsed = _re.sub(r"(.)\1+", r"\1", text)
    return bool(_GREETING_RE.fullmatch(collapsed.strip()))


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
    # Legacy label from older prompts/models — accepted and normalized.
    if label == "chit_chat":
        label = INTENT_SMALL_TALK
    if label not in KNOWN_INTENTS:
        return ClassificationResult(INTENT_DOCUMENT_QA, 0.0, source, is_compound=bool(is_compound))
    try:
        conf = float(confidence if confidence is not None else 1.0)
    except (TypeError, ValueError):
        conf = 1.0
    return ClassificationResult(label, conf, source, is_compound=bool(is_compound))
