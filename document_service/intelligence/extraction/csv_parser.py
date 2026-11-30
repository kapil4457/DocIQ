"""CSV reader that preserves rows and headers for table-aware chunking."""

from __future__ import annotations

import csv
from io import StringIO
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class CSVParseResult:
    headers: list[str]
    rows: list[list[str]]
    delimiter: str
    encoding: str
    source_file: str
    warnings: list[str] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def column_count(self) -> int:
        return len(self.headers)


class CSVParser:
    """Read CSV deterministically; does not infer or coerce numeric types."""

    def parse(self, source_path: Path | str) -> CSVParseResult:
        path = Path(source_path)
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
            encoding = "utf-8-sig"
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")
            encoding = "utf-8-replacement"

        sample = text[:8192]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            delimiter = dialect.delimiter
        except csv.Error:
            delimiter = ","

        reader = csv.reader(StringIO(text), delimiter=delimiter)
        all_rows = [[cell.strip() for cell in row] for row in reader]
        all_rows = [row for row in all_rows if any(cell for cell in row)]
        warnings: list[str] = []
        if not all_rows:
            return CSVParseResult([], [], delimiter, encoding, path.name, ["CSV is empty"])

        headers = all_rows[0]
        width = len(headers)
        rows: list[list[str]] = []
        for row_number, row in enumerate(all_rows[1:], start=2):
            if len(row) != width:
                warnings.append(
                    f"Row {row_number} has {len(row)} cells; expected {width}."
                )
                row = (row + [""] * width)[:width]
            rows.append(row)

        return CSVParseResult(
            headers=headers,
            rows=rows,
            delimiter=delimiter,
            encoding=encoding,
            source_file=path.name,
            warnings=warnings,
        )
