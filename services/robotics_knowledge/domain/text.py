# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure text/table helpers shared by the retrieval application and index adapters."""

from __future__ import annotations

import re
from collections import Counter
from html.parser import HTMLParser

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*|[\u3400-\u9fff]+", re.UNICODE)
_CODE_SPLIT_RE = re.compile(r"[-_./]+")


def tokenize(text: str) -> list[str]:
    """Tokenize Latin codes/words and CJK unigrams/bigrams for lexical search."""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        token = match.group(0)
        if token[0].isascii():
            tokens.append(token)
            if any(sep in token for sep in "-_./"):
                for part in _CODE_SPLIT_RE.split(token):
                    if len(part) >= 2 and part != token:
                        tokens.append(part)
        else:
            tokens.extend(token)
            if len(token) >= 2:
                tokens.extend(token[i : i + 2] for i in range(len(token) - 1))
    return tokens


def token_counts(text: str) -> Counter[str]:
    return Counter(tokenize(text))


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self.has_spans = False
        self.table_count = 0
        self.first_row_is_header = False
        self._row: list[str] | None = None
        self._row_is_header = True
        self._cell_parts: list[str] | None = None

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: ANN001
        tag = tag.lower()
        if tag == "table":
            self.table_count += 1
        elif tag == "tr":
            self._finish_row()
            self._row = []
        elif tag in {"td", "th"}:
            cell_attrs = dict(attrs)
            self.has_spans |= any((cell_attrs.get(key) or "1").strip() != "1" for key in ("rowspan", "colspan"))
            self._row_is_header &= tag == "th" and (cell_attrs.get("scope") or "col").strip().lower() == "col"
            self._finish_cell()
            if self._row is None:
                self._row = []
            self._cell_parts = []
        elif tag == "br":
            if self._cell_parts is not None:
                self._cell_parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"td", "th"}:
            self._finish_cell()
        elif tag == "tr":
            self._finish_row()

    def handle_data(self, data: str) -> None:
        if self._cell_parts is not None:
            self._cell_parts.append(data)

    def _finish_cell(self) -> None:
        if self._cell_parts is None:
            return
        if self._row is None:
            self._row = []
        text = " ".join("".join(self._cell_parts).split())
        self._row.append(text)
        self._cell_parts = None

    def _finish_row(self) -> None:
        self._finish_cell()
        if self._row:
            if any(cell for cell in self._row):
                if not self.rows:
                    self.first_row_is_header = self._row_is_header
                self.rows.append(self._row)
        self._row = None
        self._row_is_header = True


def _parse_table(text: str) -> _TableParser | None:
    if "<table" not in text.lower():
        return None
    parser = _TableParser()
    try:
        parser.feed(text)
        parser.close()
        parser._finish_row()  # noqa: SLF001
    except Exception:
        return None
    return parser


def parse_table_cells(text: str) -> list[list[str]]:
    """Parse HTML table rows into cleaned cell strings."""
    parsed = _parse_table(text)
    return parsed.rows if parsed else []


def table_evidence_layout(text: str) -> tuple[int, bool, list[str]]:
    """Return text row count, whether original HTML is needed, and explicit column headers."""
    parsed = _parse_table(text)
    if not parsed:
        return 0, False, []
    complex_layout = parsed.has_spans or parsed.table_count != 1
    headers = parsed.rows[0] if parsed.rows and parsed.first_row_is_header and not complex_layout else []
    return len(parsed.rows), complex_layout, headers


def parse_table_rows(text: str) -> list[str]:
    """Render parsed HTML table rows as flat pipe-separated text."""
    return [" | ".join(cells) for cells in parse_table_cells(text)]
