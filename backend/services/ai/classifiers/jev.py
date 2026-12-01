"""TypeSafe Jev System-One intent classifier.

Jev takes natural-language state and returns typed decisions with calibrated
probabilities — designed exactly for this slot (fast classification, no text
generation). Choice question via POST {base}/v1/systemone.

The exact Choice response schema is not fully documented on the public docs
page, so the parser is defensive: it looks for the chosen label + a numeric
confidence anywhere in the response JSON, and raises (→ caller fails open to
the LLM classifier) if it cannot find one.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import requests

from services.ai.classifiers.base import (
    BaseIntentClassifier,
    ClassificationResult,
    IntentClassifierError,
    KNOWN_INTENTS,
    normalize_intent,
)

logger = logging.getLogger("app.ai.classifiers.jev")

# Jev reads text and images only; we pass the query + a short history snippet.
_SYSTEM_TEMPLATE = (
    "The user is chatting with a system that answers questions about their "
    "uploaded documents. Classify what the user's latest message is asking for."
)


class JevIntentClassifier(BaseIntentClassifier):
    name = "jev"

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        base_url = (base_url or "").rstrip("/")
        if not api_key:
            raise IntentClassifierError("TYPESAFE_API_KEY is required for the Jev classifier")
        self.base_url = base_url
        self.model = model
        self._session = requests.Session()
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def classify(self, query: str, history_snippet: str, timeout: float) -> ClassificationResult:
        state = query if not history_snippet else f"{history_snippet}\n\nLatest message: {query}"
        payload = {
            "model": self.model,
            "state": state,
            "questions": {
                "intent": {
                    "type": "choice",
                    "instructions": (
                        "Classify the user's latest message intent. "
                        "'document_qa' = asks something about their uploaded documents. "
                        "'version_comparison' = asks how something changed/was updated "
                        "ACROSS document versions or over time. "
                        "'chit_chat' = greetings, small talk, or anything unrelated to documents."
                    ),
                    "criteria": list(KNOWN_INTENTS),
                },
                # Same request, second question: multi-intent gate. Jev's
                # calibrated Bool is what decides whether the (more expensive)
                # LLM decomposition step runs.
                "is_compound": {
                    "type": "noul",
                    "instructions": (
                        "true if the latest message asks MORE THAN ONE distinct "
                        "question or mixes topics (e.g. compares versions AND "
                        "asks a separate factual question); false if it asks a "
                        "single thing."
                    ),
                },
            },
        }

        started = time.perf_counter()
        try:
            response = self._session.post(
                f"{self.base_url}/systemone",
                json=payload,
                headers=self._headers,
                timeout=timeout,
            )
            if response.status_code != 200:
                raise IntentClassifierError(
                    f"Jev HTTP {response.status_code}: {response.text[:200]}"
                )
            body = response.json()
        except requests.RequestException as exc:
            raise IntentClassifierError(f"Jev request failed: {exc}") from exc

        label, confidence = self._extract_decision(body, "intent")
        if label is None:
            raise IntentClassifierError(
                f"Could not parse a Choice decision from Jev response: {str(body)[:200]}"
            )
        is_compound = self._extract_bool(body, "is_compound")
        logger.info(
            "Jev classified intent=%s confidence=%s compound=%s in %dms",
            label, confidence, is_compound, int((time.perf_counter() - started) * 1000),
        )
        return normalize_intent(label, confidence, self.name, is_compound=is_compound)

    # -- response parsing (defensive; docs don't fix the Choice shape) ---------

    @staticmethod
    def _extract_decision(body: Any, question_name: str) -> tuple[str | None, float | None]:
        """Walk the response JSON looking for our intent labels and a confidence.

        Prefers the value under ``question_name`` when the shape is a keyed
        questions dict; falls back to a whole-body search otherwise.
        """
        question = body.get(question_name) if isinstance(body, dict) else None
        if question is not None:
            label, confidence = JevIntentClassifier._scan(question)
            if label is not None:
                return label, confidence
        return JevIntentClassifier._scan(body)

    @staticmethod
    def _extract_bool(body: Any, question_name: str) -> bool | None:
        """Defensive Bool (noul) extraction: prefer the keyed question, then
        search the whole body for a boolean under a matching name."""
        question = body.get(question_name) if isinstance(body, dict) else None
        if question is not None:
            found = JevIntentClassifier._scan_bool(question)
            if found is not None:
                return found
        return JevIntentClassifier._scan_bool(body, name_hint=question_name)

    @staticmethod
    def _scan(node: Any) -> tuple[str | None, float | None]:
        confidence: float | None = None

        def walk(inner: Any) -> str | None:
            nonlocal confidence
            if isinstance(inner, str):
                for known in KNOWN_INTENTS:
                    if inner.strip().lower() == known:
                        return known
                return None
            if isinstance(inner, dict):
                for key, value in inner.items():
                    if isinstance(value, (int, float)) and key.lower() in (
                        "confidence", "probability", "calibrated_probability", "score",
                    ):
                        if confidence is None:
                            confidence = float(value)
                for value in inner.values():
                    found = walk(value)
                    if found:
                        return found
                return None
            if isinstance(inner, list):
                for item in inner:
                    found = walk(item)
                    if found:
                        return found
            return None

        label = walk(node)
        return label, confidence

    @staticmethod
    def _scan_bool(node: Any, name_hint: str | None = None) -> bool | None:
        """Find a boolean decision; keyed lookup first, then a loose search."""
        if isinstance(node, bool):
            return node
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, bool) and (
                    name_hint is None or name_hint.lower() in str(key).lower()
                ):
                    return value
            for value in node.values():
                found = JevIntentClassifier._scan_bool(value, name_hint)
                if found is not None:
                    return found
        if isinstance(node, list):
            for item in node:
                found = JevIntentClassifier._scan_bool(item, name_hint)
                if found is not None:
                    return found
        if isinstance(node, str):
            lowered = node.strip().lower()
            if lowered in ("true", "false"):
                return lowered == "true"
        return None
