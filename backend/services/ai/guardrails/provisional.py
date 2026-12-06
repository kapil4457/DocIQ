"""Incremental, output-screened text for provisional chat drafts."""

from __future__ import annotations

import re
from collections.abc import Callable

from services.ai.guardrails.pipeline import screen_output

_CARD_NUMBER_TAIL = re.compile(r"\d[\d -]*$")


class ProvisionalTextEmitter:
    """Emit screened complete words while retaining unfinished PII candidates."""

    def __init__(self, emit: Callable[[str], None]) -> None:
        self._emit = emit
        self._raw = ""
        self._sent = 0

    def push(self, text: str) -> None:
        if not text:
            return
        self._raw += text
        boundary = max(
            (index for index, char in enumerate(self._raw) if char.isspace()),
            default=-1,
        )
        if boundary < 0:
            return
        stable_end = boundary + 1
        card_tail = _CARD_NUMBER_TAIL.search(self._raw)
        if card_tail is not None:
            stable_end = min(stable_end, card_tail.start())
        self._emit_prefix(stable_end)

    def finish(self) -> None:
        self._emit_prefix(len(self._raw))

    def _emit_prefix(self, end: int) -> None:
        if end <= self._sent:
            return
        stable = self._raw[:end]
        screened = screen_output(stable)
        visible = screened.text if screened.text is not None else stable
        if len(visible) > self._sent:
            self._emit(visible[self._sent:])
            self._sent = len(visible)

    def reset(self) -> None:
        self._raw = ""
        self._sent = 0
