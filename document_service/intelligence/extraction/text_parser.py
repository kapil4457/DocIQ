"""Lightweight text/Markdown reader used for source verification and fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class TextBlock:
    block_type: str
    text: str
    heading_level: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(slots=True)
class TextParseResult:
    encoding: str
    blocks: list[TextBlock]
    full_text: str


class TextParser:
    """Read TXT/MD files without losing basic Markdown structure."""

    _HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
    _LIST = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)(.+)$")

    def parse(self, source_path: Path | str) -> TextParseResult:
        path = Path(source_path)
        raw = path.read_bytes()
        text, encoding = self._decode(raw)
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

        blocks: list[TextBlock] = []
        paragraph: list[str] = []
        paragraph_start: int | None = None

        def flush(end_line: int) -> None:
            nonlocal paragraph, paragraph_start
            value = "\n".join(paragraph).strip()
            if value:
                blocks.append(TextBlock(
                    block_type="paragraph", text=value,
                    line_start=paragraph_start, line_end=end_line,
                ))
            paragraph = []
            paragraph_start = None

        for number, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped:
                flush(number - 1)
                continue

            heading = self._HEADING.match(line)
            if heading:
                flush(number - 1)
                blocks.append(TextBlock(
                    block_type="heading",
                    text=heading.group(2).strip(),
                    heading_level=len(heading.group(1)),
                    line_start=number,
                    line_end=number,
                ))
                continue

            list_match = self._LIST.match(line)
            if list_match:
                flush(number - 1)
                blocks.append(TextBlock(
                    block_type="list_item", text=list_match.group(1).strip(),
                    line_start=number, line_end=number,
                ))
                continue

            if paragraph_start is None:
                paragraph_start = number
            paragraph.append(line)

        flush(len(lines))
        return TextParseResult(encoding=encoding, blocks=blocks, full_text=text)

    @staticmethod
    def _decode(raw: bytes) -> tuple[str, str]:
        # Honor common Unicode BOMs; use UTF-8 as the deterministic default.
        candidates = [
            (b"\xef\xbb\xbf", "utf-8-sig"),
            (b"\xff\xfe", "utf-16"),
            (b"\xfe\xff", "utf-16"),
        ]
        for bom, encoding in candidates:
            if raw.startswith(bom):
                return raw.decode(encoding), encoding
        try:
            return raw.decode("utf-8"), "utf-8"
        except UnicodeDecodeError:
            return raw.decode("utf-8", errors="replace"), "utf-8-replacement"
