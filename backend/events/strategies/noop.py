"""No-op event publisher — default when no queue is configured."""

import logging
from events.publisher import DocumentReadyEvent, EventPublisher

logger = logging.getLogger("app.events")


class NoopEventPublisher(EventPublisher):
    """Default publisher that does nothing — used when no queue is configured.

    Publication through noop is a successful no-op delivery for outbox
    purposes: with no downstream consumer configured there is nothing to
    retry. Production deployments that name a real transport get strict
    configuration validation in the factory instead.
    """

    def publish_document_ready(self, event: DocumentReadyEvent) -> None:
        logger.debug(
            "Event publishing disabled (noop); would publish",
            extra={"extra_data": {"documentVersionId": event.document_version_id}},
        )