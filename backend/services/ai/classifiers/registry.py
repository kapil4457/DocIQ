"""Intent classifier registry — Jev primary, LLM fallback, default passthrough."""

from __future__ import annotations

import logging
from functools import lru_cache

from services.ai.classifiers.base import (
    BaseIntentClassifier,
    ClassificationResult,
    INTENT_CHIT_CHAT,
    INTENT_DOCUMENT_QA,
    normalize_intent,
)
from services.ai.gateways.base import GatewayCancelled
from services.ai.config import get_ai_config

logger = logging.getLogger("app.ai.classifiers")


@lru_cache
def build_intent_classifier() -> BaseIntentClassifier:
    config = get_ai_config()
    if config.intent_classifier == "jev":
        try:
            from services.ai.classifiers.jev import JevIntentClassifier

            classifier = JevIntentClassifier(
                api_key=config.typesafe_api_key,
                base_url=config.typesafe_base_url,
                model=config.typesafe_model,
            )
            logger.info("Intent classifier: Jev (%s)", config.typesafe_model)
            return classifier
        except Exception as exc:
            logger.warning("Jev classifier unavailable (%s); falling back to LLM classifier", exc)
    if config.intent_classifier == "llm" or config.intent_classifier == "jev":
        from services.ai.classifiers.llm import LLMIntentClassifier
        from services.ai.gateways.registry import build_generation_gateway

        classifier = LLMIntentClassifier(
            gateway=build_generation_gateway()
        )
        logger.info("Intent classifier: LLM (database-selected model)")
        return classifier
    # No classifier configured — passthrough: everything is document_qa.
    return _PassthroughClassifier()


class _PassthroughClassifier(BaseIntentClassifier):
    name = "none"

    def classify(self, query: str, history_snippet: str, timeout: float) -> ClassificationResult:
        return normalize_intent(INTENT_DOCUMENT_QA, 1.0, self.name)


class IntentClassifierService:
    """Guardrailed classifier with a full failover chain:

    1. deterministic greeting rule (no model call) → chit_chat — greetings
       are answered as greetings even with every provider down
    2. primary classifier (Jev)
    3. fallback classifier (LLM via gateway)
    4. default document_qa — a broken classifier never breaks the chat flow.
    """

    def __init__(
        self,
        classifier: BaseIntentClassifier,
        confidence_floor: float,
        fallback: BaseIntentClassifier | None = None,
    ) -> None:
        self.classifier = classifier
        self.fallback = fallback
        self.confidence_floor = confidence_floor

    def classify(self, query: str, history_snippet: str, timeout: float) -> ClassificationResult:
        from services.ai.classifiers.base import is_greeting

        if is_greeting(query):
            return ClassificationResult(INTENT_CHIT_CHAT, 1.0, "rule")

        try:
            result = self.classifier.classify(query, history_snippet, timeout)
        except GatewayCancelled:
            raise
        except Exception as exc:
            logger.warning(
                "Intent classifier %r failed (%s); trying fallback",
                getattr(self.classifier, "name", "?"), exc,
            )
            if self.fallback is not None:
                try:
                    return self._apply_floor(
                        self.fallback.classify(query, history_snippet, timeout)
                    )
                except GatewayCancelled:
                    raise
                except Exception as fallback_exc:
                    logger.warning("Fallback intent classifier failed (%s)", fallback_exc)
            return ClassificationResult(INTENT_DOCUMENT_QA, 0.0, "fail_open")
        return self._apply_floor(result)

    def _apply_floor(self, result: ClassificationResult) -> ClassificationResult:
        if result.confidence < self.confidence_floor:
            logger.info(
                "Intent confidence %.2f below floor %.2f; defaulting to document_qa",
                result.confidence, self.confidence_floor,
            )
            return ClassificationResult(INTENT_DOCUMENT_QA, result.confidence, result.classifier)
        return result


@lru_cache
def get_intent_classifier_service() -> IntentClassifierService:
    config = get_ai_config()
    return IntentClassifierService(
        classifier=build_intent_classifier(),
        confidence_floor=config.intent_confidence_floor,
        fallback=get_llm_fallback_classifier(),
    )


def get_llm_fallback_classifier() -> BaseIntentClassifier | None:
    try:
        from services.ai.classifiers.llm import LLMIntentClassifier
        from services.ai.gateways.registry import build_generation_gateway

        classifier = LLMIntentClassifier(
            gateway=build_generation_gateway()
        )
        logger.info("LLM fallback intent classifier ready (database-selected model)")
        return classifier
    except Exception as exc:
        logger.warning("LLM fallback classifier unavailable (%s)", exc)
        return None
