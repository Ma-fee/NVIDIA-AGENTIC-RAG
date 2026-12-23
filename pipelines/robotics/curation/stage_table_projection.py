# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Build a staging-only, typed projection from explicitly reviewed table rows."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

from pipelines.robotics.curation.mineru_table_html import MEDIA_SELECTOR
from pipelines.robotics.curation.mineru_table_html import cell_text
from pipelines.robotics.curation.mineru_table_html import expand_cell_tokens
from pipelines.robotics.curation.mineru_table_html import single_table


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Source(Contract):
    document_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    pdf_page: int = Field(gt=0)


class ReviewGroup(Contract):
    first_row: int = Field(gt=0)
    last_row: int = Field(gt=0)
    header_rows: list[int]


class ReviewCase(Source):
    content_id: str = Field(pattern=r"^c:[0-9a-f]{20}$")
    tables: list[ReviewGroup] = Field(min_length=1)
    spacer_rows: list[int] = Field(default_factory=list)
    notice_rows: list[int] = Field(default_factory=list)


class Cell(Contract):
    column: int = Field(gt=0)
    row_span: int = Field(gt=0)
    column_span: int = Field(gt=0)
    text: str


class Row(Contract):
    number: int = Field(gt=0)
    role: Literal["header", "data"]
    cells: list[Cell]


class Table(Contract):
    kind: Literal["table"] = "table"
    record_id: str
    source: Source
    rows: list[Row] = Field(min_length=1)


class Notice(Contract):
    kind: Literal["notice"] = "notice"
    record_id: str
    source: Source
    text: str = Field(min_length=1)


def _anchored_cells(html: str) -> list[list[Cell]]:
    table = single_table(html)
    if table.select_one(MEDIA_SELECTOR):
        raise ValueError("Media requires independent asset resolution before staging")
    rows = table.find_all("tr")
    grid, originals = expand_cell_tokens(table)
    if len(grid) != len(rows):
        raise ValueError("Expanded grid cannot be aligned to original rows")
    row_index = {id(row): i for i, row in enumerate(rows)}
    positions = defaultdict(list)
    for y, row in enumerate(grid):
        for x, token in enumerate(row):
            if token:
                positions[token].append((y, x))
    result: list[list[Cell]] = [[] for _ in rows]
    for token, cell in originals.items():
        points = positions[token]
        if not points:
            raise ValueError("Expanded grid omitted a source cell")
        ys, xs = zip(*points, strict=True)
        y, x = min(ys), min(xs)
        height, width = max(ys) - y + 1, max(xs) - x + 1
        if (
            row_index.get(id(cell.find_parent("tr"))) != y
            or len(points) != height * width
            or height != int(cell.get("rowspan", 1))
            or width != int(cell.get("colspan", 1))
        ):
            raise ValueError("Expanded cell geometry differs from source spans")
        result[y].append(Cell(column=x + 1, row_span=height, column_span=width, text=cell_text(cell)))
    return [sorted(row, key=lambda cell: cell.column) for row in result]


def project(html: str, case: ReviewCase) -> list[Table | Notice]:
    content_id = "c:" + sha256(("table\0" + html).encode()).hexdigest()[:20]
    if content_id != case.content_id:
        raise ValueError("Reviewed content ID does not match table HTML")
    anchored = _anchored_cells(html)
    assigned = Counter([*case.spacer_rows, *case.notice_rows])
    for group in case.tables:
        if not 1 <= group.first_row <= group.last_row <= len(anchored):
            raise ValueError("Invalid reviewed table row range")
        included = range(group.first_row, group.last_row + 1)
        if set(group.header_rows) - set(included):
            raise ValueError("Header is outside the reviewed table range")
        assigned.update(included)
    if assigned != Counter(range(1, len(anchored) + 1)):
        raise ValueError("Review must assign every source row exactly once")
    non_table_rows = [*case.spacer_rows, *case.notice_rows]
    if any(len(anchored[n - 1]) != 1 or anchored[n - 1][0].row_span != 1 for n in non_table_rows):
        raise ValueError("Expected one independent cell in each reviewed spacer or notice row")
    if any(anchored[n - 1][0].text for n in case.spacer_rows):
        raise ValueError("Cannot skip a spacer containing text")

    source = Source(document_id=case.document_id, pdf_page=case.pdf_page)

    def record_id(kind: str, row: int) -> str:
        evidence = f"table-projection-v1:{source.document_id}:{source.pdf_page}:{case.content_id}:{kind}:{row}"
        return sha256(evidence.encode()).hexdigest()

    records = []
    for group in case.tables:
        rows = []
        for n in range(group.first_row, group.last_row + 1):
            cells = anchored[n - 1]
            if any(n + cell.row_span - 1 > group.last_row for cell in cells):
                raise ValueError("A cell spans across a reviewed table boundary")
            rows.append(Row(number=len(rows) + 1, role="header" if n in group.header_rows else "data", cells=cells))
        records.append(Table(record_id=record_id("table", group.first_row), source=source, rows=rows))
    for n in case.notice_rows:
        records.append(Notice(record_id=record_id("notice", n), source=source, text=anchored[n - 1][0].text))
    return records


def stage(curator_root: Path, cases: list[ReviewCase]) -> dict:
    directories = defaultdict(list)
    for path in sorted(curator_root.glob("*/report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        directories[report["pdf_sha256"]].append((path.parent, report["pdf_pages"]))
    records = []
    for case in cases:
        matches = directories[case.document_id]
        if len(matches) != 1 or case.pdf_page > matches[0][1]:
            raise ValueError("Expected exactly one curation report covering the reviewed page")
        with (matches[0][0] / "chunks.jsonl").open(encoding="utf-8") as stream:
            chunks = [chunk for line in stream if (chunk := json.loads(line))["content_id"] == case.content_id]
        if len(chunks) != 1 or chunks[0]["kind"] != "table":
            raise ValueError("Expected exactly one reviewed table chunk")
        pages = {source["pdf_page"] for occurrence in chunks[0]["occurrences"] for source in occurrence["sources"]}
        if case.pdf_page not in pages:
            raise ValueError("Table chunk has no source reference on the reviewed page")
        records.extend(project(chunks[0]["text"], case))
    if len({record.record_id for record in records}) != len(records):
        raise ValueError("Duplicate projected record IDs")
    return {
        "projection_version": 1,
        "staging_only": True,
        "source_cases": len(cases),
        "counts": dict(Counter(record.kind for record in records)),
        "records": [record.model_dump() for record in records],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curator_root", type=Path)
    parser.add_argument("review_plan", type=Path)
    args = parser.parse_args()
    try:
        plan = json.loads(args.review_plan.read_text(encoding="utf-8"))
        if not isinstance(plan, list) or not plan:
            raise ValueError("Expected a nonempty reviewed case list")
        result = stage(args.curator_root, [ReviewCase.model_validate(case) for case in plan])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"error_type": type(exc).__name__}))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
