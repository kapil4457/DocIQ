"""Intent classifier registry — Jev primary, LLM fallback, default passthrough."""

from __future__ import annotations

import logging
from functools import lru_cache

from services.ai.classifiers.base import (
    BaseIntentClassifier,
    ClassificationResult,
    INTENT_DOCUMENT_QA,
    normalize_intent,
)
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
            gateway=build_generation_gateway(), model=config.response_model
        )
        logger.info("Intent classifier: LLM (%s)", config.response_model)
        return classifier
    # No classifier configured — passthrough: everything is document_qa.
    return _PassthroughClassifier()


class _PassthroughClassifier(BaseIntentClassifier):
    name = "none"

    def classify(self, query: str, history_snippet: str, timeout: float) -> ClassificationResult:
        return normalize_intent(INTENT_DOCUMENT_QA, 1.0, self.name)


class IntentClassifierService:
    """Wraps the configured classifier with the fail-open guardrail:

    classification errors, unknown labels and sub-threshold confidence all
    fall back to the default intent — a broken classifier must never break
    the chat flow.
    """

    def __init__(self, classifier: BaseIntentClassifier, confidence_floor: float) -> None:
        self.classifier = classifier
        self.confidence_floor = confidence_floor

    def classify(self, query: str, history_snippet: str, timeout: float) -> ClassificationResult:
        try:
            result = self.classifier.classify(query, history_snippet, timeout)
        except Exception as exc:
            logger.warning("Intent classification failed (%s); defaulting to document_qa", exc)
            return normalize_intent(INTENT_DOCUMENT_QA, 0.0, "fail_open")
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
    )
