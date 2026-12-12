"""Event publisher protocol and event types."""


class EventPublishError(RuntimeError):
    """A publish attempt failed and the delivery may be retried.

    Strategies raise this instead of swallowing transport failures so the
    transactional outbox relay can apply bounded retries; direct (legacy)
    callers keep their own catch-and-log behaviour.
    """


class EventPublisherConfigError(RuntimeError):
    """The configured publisher transport is missing required settings."""


from dataclasses import dataclass
from typing import Protocol
import json


@dataclass(frozen=True)
class DocumentReadyEvent:
    """Published when a document version becomes available for processing."""
    document_version_id: str
    user_id: str
    document_id: str
    organization_id: str
    workspace_id: str | None
    object_key: str
    file_size: int
    media_type: str
    sha256_hash: str | None
    published_at: str  # ISO 8601 UTC

    def to_json(self) -> str:
        return json.dumps(self.__dict__, separators=(",", ":"))


class EventPublisher(Protocol):
    """Publish document-ready events to a downstream queue/stream."""

    def publish_document_ready(self, event: DocumentReadyEvent) -> None:
        """Publish one event. Raises EventPublishError on failure so the
        caller (outbox relay) can retry with backoff."""
        ...
