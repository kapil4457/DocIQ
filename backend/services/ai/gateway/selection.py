"""Types for database-configured model selection."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelChoice:
    provider: str      # "" = database-configured default gateway
    model: str
    task: str
