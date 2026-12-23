# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep source blocks intact unless they exceed the embedding model's text budget."""

from bisect import bisect_right
from itertools import groupby

from bs4 import BeautifulSoup
from tokenizers import Tokenizer


class BudgetExceeded(ValueError):
    """Even a single Unicode character cannot fit in the configured budget."""


class TextBudget:
    def __init__(self, tokenizer: Tokenizer, limit: int):
        if limit < 1:
            raise ValueError("The embedding text budget must be positive")
        self.tokenizer = tokenizer
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.limit = limit

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def ranges(self, text: str, boundaries: list[int]) -> list[tuple[int, int]]:
        """Partition original Unicode offsets, preferring source-block boundaries."""
        parts = []
        start = 0
        while start < len(text):
            encoded = self.tokenizer.encode(text[start:], add_special_tokens=False)
            if len(encoded.ids) <= self.limit:
                parts.append((start, len(text)))
                break
            # Token offsets can repeat for multibyte characters; re-encode the
            # actual substring because tokens may also change at a split edge.
            cut = start + max(1, encoded.offsets[self.limit][0])
            boundary = bisect_right(boundaries, cut) - 1
            if boundary >= 0 and boundaries[boundary] > start:
                cut = boundaries[boundary]
            else:
                line_end = text.rfind("\n", start + 1, cut)
                if line_end >= 0:
                    cut = line_end + 1
            while self.count(text[start:cut]) > self.limit:
                if cut - start == 1:
                    raise BudgetExceeded("A source character cannot fit in the embedding budget")
                cut = start + (cut - start) // 2
            parts.append((start, cut))
            start = cut
        return parts


def _chunk(blocks: list[dict], text: str) -> dict:
    first = blocks[0]
    return {
        "section_id": first["section_id"],
        "subheading": first["subheading"],
        "kind": first["type"],
        "text": text,
        "sources": [b["source"] for b in blocks],
        "is_warning": any(b["is_warning"] for b in blocks),
    }


def _text_chunks(blocks: list[dict], budget: TextBudget):
    spans = []
    cursor = 0
    for block in blocks:
        end = cursor + len(block["text"])
        spans.append((cursor, end))
        cursor = end + 1  # One newline between original blocks.
    text = "\n".join(block["text"] for block in blocks)
    for start, end in budget.ranges(text, [start for start, _ in spans[1:]]):
        fragment = text[start:end]
        if fragment.strip():
            sources = [b for b, (left, right) in zip(blocks, spans, strict=True) if left < end and start < right]
            yield _chunk(sources, fragment)


def build_chunks(blocks: list[dict], budget: TextBudget) -> tuple[list[dict], list[dict]]:
    """Group natural prose blocks and keep usable tables atomic; record omissions."""
    chunks, omitted = [], []

    def omit(block: dict, reason: str) -> None:
        omitted.append({**block["source"], "reason": reason})

    for (kind, _, _), group in groupby(blocks, key=lambda b: (b["type"], b["section_id"], b["subheading"])):
        if kind == "table":
            for block in group:
                text = block["text"]
                soup = BeautifulSoup(text, "html.parser")
                if not any(table.get_text(strip=True) for table in soup.find_all("table")):
                    omit(block, "table_without_searchable_text")
                elif budget.count(text) > budget.limit:
                    # Splitting arbitrary HTML can detach merged cells, units or warnings.
                    omit(block, "oversized_table")
                else:
                    chunks.append(_chunk([block], text))
        elif kind == "text":
            section = list(group)
            try:
                chunks.extend(_text_chunks(section, budget))
            except BudgetExceeded:
                for block in section:
                    omit(block, "unrepresentable_text_budget")
    for ordinal, chunk in enumerate(chunks, start=1):
        chunk["chunk_id"] = f"chunk:{ordinal:05d}"
    return chunks, omitted
