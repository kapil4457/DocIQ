"""Shared test isolation hooks."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai.gateway.resilience import reset_circuit_breakers  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_provider_circuits():
    """Provider circuits are process-wide by design; tests must not inherit
    another test's open breaker (a happy-path test would then see 'circuit
    open' instead of running the chain)."""
    reset_circuit_breakers()
    yield
    reset_circuit_breakers()
