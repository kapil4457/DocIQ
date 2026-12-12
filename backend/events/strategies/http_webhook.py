"""HTTP webhook event publisher — generic JSON POST endpoint."""

import json
import logging
import urllib.error
import urllib.request
from events.publisher import DocumentReadyEvent, EventPublishError, EventPublisher

logger = logging.getLogger("app.events")


class HttpWebhookEventPublisher(EventPublisher):
    """Generic HTTP webhook publisher — works with Cloudflare Queues HTTP pull,
    SQS HTTP endpoint, Kafka REST proxy, or any JSON webhook.

    Transport failures raise ``EventPublishError`` (type only, never the
    provider body) so the outbox relay can retry; the event payload itself
    is identifiers/metadata, never credentials.
    """

    def __init__(
        self,
        endpoint_url: str,
        timeout_seconds: float = 5.0,
        headers: dict[str, str] | None = None,
    ):
        self.endpoint_url = endpoint_url
        self.timeout_seconds = timeout_seconds
        self.headers = {"Content-Type": "application/json", **(headers or {})}

    def publish_document_ready(self, event: DocumentReadyEvent) -> None:
        payload = event.to_json().encode("utf-8")
        req = urllib.request.Request(
            self.endpoint_url,
            data=payload,
            headers=self.headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                if resp.status >= 300:
                    logger.warning(
                        "Event webhook returned non-2xx",
                        extra={"extra_data": {"status": resp.status, "documentVersionId": event.document_version_id}},
                    )
                    raise EventPublishError(f"webhook returned HTTP {resp.status}")
                logger.info(
                    "Document ready event published",
                    extra={"extra_data": {"documentVersionId": event.document_version_id}},
                )
        except EventPublishError:
            raise
        except Exception as exc:
            logger.error(
                "Failed to publish document ready event",
                extra={"extra_data": {"documentVersionId": event.document_version_id, "error_type": type(exc).__name__}},
                exc_info=True,
            )
            raise EventPublishError(f"webhook publish failed ({type(exc).__name__})") from exc
