"""Incremental, output-screened text for provisional chat drafts."""

from __future__ import annotations

import re
from collections.abc import Callable

from services.ai.guardrails.pipeline import screen_output

_CARD_NUMBER_TAIL = re.compile(r"\d[\d -]*$")


class ProvisionalTextEmitter:
    """Emit screened complete words while retaining unfinished PII candidates.

    The emitted stream is anchored on what has ALREADY been emitted (not on a
    byte offset into the raw buffer): when a screening mask rewrites text
    that was already streamed (e.g. an email address completed after its
    local part streamed as plain words), the raw prefix and the emitted
    stream diverge — slicing the new screened string at the old offset would
    emit misaligned, duplicated, or partially leaked content. Emitted bytes
    cannot be retracted, so on divergence the emitter resyncs on a fresh
    line with the fully-screened text instead of splicing.
    """

    def __init__(self, emit: Callable[[str], None]) -> None:
        self._emit = emit
        self._raw = ""
        # What has already been sent to the client (screened form).
        self._emitted = ""
        # The raw prefix that produced the current emitted stream — used to
        # avoid re-screening/re-sending identical prefixes on every push.
        self._prefix_source = ""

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
        if end <= len(self._prefix_source):
            return
        stable = self._raw[:end]
        screened = screen_output(stable)
        visible = screened.text if screened.text is not None else stable
        emitted = self._emitted
        if visible == emitted:
            pass
        elif not emitted or visible.startswith(emitted):
            # Consistent extension: send only the new tail.
            self._emit(visible[len(emitted):])
        else:
            # Divergence: the mask rewrote already-emitted text. Emit the
            # fully-screened string on a fresh line so the viewer sees the
            # masked content rather than a misaligned splice.
            self._emit(("\n" if emitted else "") + visible)
        self._emitted = visible
        self._prefix_source = stable

    def reset(self) -> None:
        self._raw = ""
        self._emitted = ""
        self._prefix_source = ""
