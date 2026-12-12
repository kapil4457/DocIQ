"""Factory for creating event publishers based on environment configuration.

Contract:

* development (default): a named-but-unconfigured transport degrades to
  the noop publisher with a warning, so local runs work without a queue;
* production (``APP_ENV=production|prod`` or ``EVENT_PUBLISHER_STRICT=true``):
  a named-but-unconfigured or unknown transport RAISES
  ``EventPublisherConfigError`` at startup instead of silently swallowing
  ingestion triggers — a misconfigured deploy must fail loudly;
* ``EVENT_PUBLISHER_TYPE=noop`` in production is explicit and healthy.

``validate_publisher_config``/``publisher_health`` expose the same checks
for readiness probes without constructing a transport.
"""

import json
import logging
import os
from events.publisher import (
    EventPublisher,
    EventPublisherConfigError,
)
from events.strategies import (
    NoopEventPublisher,
    HttpWebhookEventPublisher,
    CloudflareQueuesEventPublisher,
)

logger = logging.getLogger("app.events")

_PRODUCTION_ENVS = frozenset({"production", "prod"})


def _is_production() -> bool:
    if os.getenv("EVENT_PUBLISHER_STRICT", "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    return os.getenv("APP_ENV", "").strip().lower() in _PRODUCTION_ENVS


def publisher_strict() -> bool:
    """True in production/strict mode: a misconfigured named transport must
    fail startup instead of silently degrading to noop."""
    return _is_production()


def publisher_type() -> str:
    return os.getenv("EVENT_PUBLISHER_TYPE", "noop").strip().lower() or "noop"


def _missing_http_settings() -> list[str]:
    missing = []
    if not os.getenv("EVENT_WEBHOOK_URL"):
        missing.append("EVENT_WEBHOOK_URL")
    return missing


def _missing_cloudflare_settings() -> list[str]:
    missing = []
    for name in ("CF_QUEUE_ACCOUNT_ID", "CF_QUEUE_ID", "CF_API_TOKEN"):
        if not os.getenv(name):
            missing.append(name)
    return missing


def validate_publisher_config() -> tuple[bool, str]:
    """(healthy, detail) for readiness reporting. Never raises, never
    includes secret values in the detail."""
    kind = publisher_type()
    if kind == "noop":
        return True, "noop publisher configured"
    if kind == "http":
        missing = _missing_http_settings()
        if missing:
            return False, f"http publisher missing: {', '.join(missing)}"
        return True, "http publisher configured"
    if kind == "cloudflare-queues":
        missing = _missing_cloudflare_settings()
        if missing:
            return False, f"cloudflare-queues publisher missing: {', '.join(missing)}"
        return True, "cloudflare-queues publisher configured"
    return False, f"unknown EVENT_PUBLISHER_TYPE {kind!r}"


def publisher_health() -> dict:
    healthy, detail = validate_publisher_config()
    return {
        "publisherType": publisher_type(),
        "healthy": healthy,
        "strict": _is_production(),
        "detail": detail,
    }


def create_event_publisher() -> EventPublisher:
    """Factory: reads env and returns the configured publisher.

    Config:
      EVENT_PUBLISHER_TYPE: "noop" | "http" | "cloudflare-queues" (default: "noop")

      # For type="http":
      EVENT_WEBHOOK_URL: required
      EVENT_WEBHOOK_TIMEOUT: seconds (default: 5)
      EVENT_WEBHOOK_HEADERS: JSON object (optional)

      # For type="cloudflare-queues":
      CF_QUEUE_ACCOUNT_ID: required
      CF_QUEUE_ID: required
      CF_API_TOKEN: required
      CF_QUEUE_TIMEOUT: seconds (default: 10)
    """
    kind = publisher_type()
    strict = _is_production()

    if kind == "http":
        missing = _missing_http_settings()
        if missing:
            message = f"EVENT_PUBLISHER_TYPE=http but {', '.join(missing)} not set"
            if strict:
                raise EventPublisherConfigError(message)
            logger.warning("%s; falling back to noop", message)
            return NoopEventPublisher()
        timeout = float(os.getenv("EVENT_WEBHOOK_TIMEOUT", "5"))
        headers = {}
        raw_headers = os.getenv("EVENT_WEBHOOK_HEADERS")
        if raw_headers:
            try:
                headers = json.loads(raw_headers)
            except Exception:
                logger.warning("EVENT_WEBHOOK_HEADERS invalid JSON; ignoring")
        return HttpWebhookEventPublisher(os.getenv("EVENT_WEBHOOK_URL", ""), timeout, headers)

    if kind == "cloudflare-queues":
        missing = _missing_cloudflare_settings()
        if missing:
            message = (
                "EVENT_PUBLISHER_TYPE=cloudflare-queues but "
                f"{', '.join(missing)} not all set"
            )
            if strict:
                raise EventPublisherConfigError(message)
            logger.warning("%s; falling back to noop", message)
            return NoopEventPublisher()
        timeout = float(os.getenv("CF_QUEUE_TIMEOUT", "10"))
        return CloudflareQueuesEventPublisher(
            os.getenv("CF_QUEUE_ACCOUNT_ID", ""),
            os.getenv("CF_QUEUE_ID", ""),
            os.getenv("CF_API_TOKEN", ""),
            timeout,
        )

    if kind != "noop":
        message = f"Unknown EVENT_PUBLISHER_TYPE {kind!r}"
        if strict:
            raise EventPublisherConfigError(message)
        logger.warning("%s; falling back to noop", message)

    return NoopEventPublisher()
