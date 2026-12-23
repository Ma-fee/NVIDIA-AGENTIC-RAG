# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Build a staging-only projection from explicitly reviewed table rows."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from pathlib import PurePosixPath
from typing import Annotated

from bs4 import CData
from bs4 import NavigableString
from bs4 import Tag
from PIL import Image
from pydantic import Field

from pipelines.robotics.curation.image_identity import pixel_digest
from pipelines.robotics.curation.mineru_table_html import MEDIA_SELECTOR
from pipelines.robotics.curation.mineru_table_html import expand_cell_tokens
from pipelines.robotics.curation.mineru_table_html import single_table
from pipelines.robotics.curation.table_projection_contract import ASSET_ID
from pipelines.robotics.curation.table_projection_contract import CONTENT_ID
from pipelines.robotics.curation.table_projection_contract import Cell
from pipelines.robotics.curation.table_projection_contract import Contract
from pipelines.robotics.curation.table_projection_contract import ImageRef
from pipelines.robotics.curation.table_projection_contract import Notice
from pipelines.robotics.curation.table_projection_contract import PendingReview
from pipelines.robotics.curation.table_projection_contract import Prose
from pipelines.robotics.curation.table_projection_contract import ReviewReason
from pipelines.robotics.curation.table_projection_contract import Row
from pipelines.robotics.curation.table_projection_contract import Source
from pipelines.robotics.curation.table_projection_contract import StagingBundle
from pipelines.robotics.curation.table_projection_contract import Table

_AssetID = Annotated[str, Field(pattern=ASSET_ID)]


class RowRange(Contract):
    first_row: int = Field(gt=0)
    last_row: int = Field(gt=0)


class ReviewGroup(RowRange):
    header_rows: list[int]


class ReviewCase(Source):
    content_id: str = Field(pattern=CONTENT_ID)
    tables: list[ReviewGroup] = Field(default_factory=list)
    notices: list[RowRange] = Field(default_factory=list)
    prose_rows: list[int] = Field(default_factory=list)
    spacer_rows: list[int] = Field(default_factory=list)
    image_asset_ids: list[_AssetID] = Field(default_factory=list)
    defer: ReviewReason | None = None


class ReviewRequired(ValueError):
    def __init__(self, reason: ReviewReason, message: str):
        super().__init__(message)
        self.reason = reason


def _image_bindings(table: Tag, case: ReviewCase, asset_candidates: dict[str, set[str]]) -> dict[int, str]:
    bindings = {}
    for tag in table.select(MEDIA_SELECTOR + ", picture, source, track"):
        if tag.name != "img" or tag.find_parent(["td", "th"]) is None or tag.has_attr("srcset"):
            raise ReviewRequired("unsupported_media", "Unsupported media requires source review")
        src = tag.get("src")
        candidates = asset_candidates.get(src, set()) if isinstance(src, str) else set()
        if len(candidates) != 1:
            raise ReviewRequired("image_unresolved", "Media requires one matching asset at the source occurrence")
        bindings[id(tag)] = next(iter(candidates))
    if list(bindings.values()) != case.image_asset_ids:
        raise ReviewRequired("image_unresolved", "Media requires reviewed asset IDs in source order")
    return bindings


def _join_parts(parts: list[tuple[str, list[ImageRef]]], separator: str) -> tuple[str, list[ImageRef]]:
    text = ""
    images = []
    for content, refs in parts:
        if text and content:
            text += separator
        images.extend(ref.model_copy(update={"offset": len(text) + ref.offset}) for ref in refs)
        text += content
    return text, images


def _cell_content(cell: Tag, bindings: dict[int, str]) -> tuple[str, list[ImageRef]]:
    # Normalize whitespace and preserve the positions of embedded images.
    # Do not add spaces at arbitrary inline markup boundaries (e.g. <b>).
    lines = []
    runs = []
    pending = []
    for node in cell.descendants:
        if type(node) in (NavigableString, CData):
            pending.append(str(node))
        elif isinstance(node, Tag) and node.name in {"br", "img"}:
            runs.append((" ".join("".join(pending).split()), []))
            pending.clear()
            if node.name == "br":
                lines.append(_join_parts(runs, " "))
                runs.clear()
            else:
                alt = " ".join(str(node.get("alt", "")).split())
                runs.append(("", [ImageRef(asset_id=bindings[id(node)], offset=0, alt=alt)]))
    runs.append((" ".join("".join(pending).split()), []))
    lines.append(_join_parts(runs, " "))
    return _join_parts(lines, "\n")


def _anchored_cells(table: Tag, bindings: dict[int, str]) -> list[list[Cell]]:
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
        text, images = _cell_content(cell, bindings)
        result[y].append(Cell(column=x + 1, row_span=height, column_span=width, text=text, images=images))
    return [sorted(row, key=lambda cell: cell.column) for row in result]


def _groups(case: ReviewCase, anchored: list[list[Cell]]) -> list[tuple[str, RowRange]]:
    groups = [
        *(("table", group) for group in case.tables),
        *(("notice", group) for group in case.notices),
        *(("prose", RowRange(first_row=n, last_row=n)) for n in case.prose_rows),
        *(("spacer", RowRange(first_row=n, last_row=n)) for n in case.spacer_rows),
    ]
    assigned: Counter[int] = Counter()
    for _, group in groups:
        if not 1 <= group.first_row <= group.last_row <= len(anchored):
            raise ValueError("Invalid reviewed row range")
        included = range(group.first_row, group.last_row + 1)
        if isinstance(group, ReviewGroup) and set(group.header_rows) - set(included):
            raise ValueError("Header is outside the reviewed table range")
        assigned.update(included)
    if assigned != Counter(range(1, len(anchored) + 1)):
        raise ValueError("Review must assign every source row exactly once")
    return sorted(groups, key=lambda entry: entry[1].first_row)


def project(
    html: str, case: ReviewCase, asset_candidates: dict[str, set[str]] | None = None
) -> list[Table | Notice | Prose]:
    content_id = "c:" + sha256(("table\0" + html).encode()).hexdigest()[:20]
    if content_id != case.content_id:
        raise ValueError("Reviewed content ID does not match table HTML")
    if case.defer:
        raise ReviewRequired(case.defer, "Case explicitly deferred by source review")
    table = single_table(html)
    anchored = _anchored_cells(table, _image_bindings(table, case, asset_candidates or {}))
    source = Source(document_id=case.document_id, pdf_page=case.pdf_page)
    records = []
    for kind, group in _groups(case, anchored):
        rows = []
        for n in range(group.first_row, group.last_row + 1):
            cells = anchored[n - 1]
            if any(n + cell.row_span - 1 > group.last_row for cell in cells):
                raise ReviewRequired("crossing_span", "A cell spans across a reviewed boundary")
            header = isinstance(group, ReviewGroup) and n in group.header_rows
            rows.append(Row(number=len(rows) + 1, role="header" if header else "data", cells=cells))
        # The record ID namespace is independent of the staging bundle schema version.
        evidence = (
            f"table-projection-v1:{source.document_id}:{source.pdf_page}:{case.content_id}:{kind}:{group.first_row}"
        )
        record_id = sha256(evidence.encode()).hexdigest()
        if kind == "table":
            records.append(Table(record_id=record_id, source=source, rows=rows))
            continue
        if kind in {"notice", "spacer"} and any(len(row.cells) != 1 for row in rows):
            raise ValueError("Reviewed spacer and notice rows must contain one independent cell")
        text, images = _join_parts([(cell.text, cell.images) for row in rows for cell in row.cells], "\n")
        if kind == "spacer":
            if text or images:
                raise ValueError("Cannot skip a spacer containing text or images")
        elif kind == "notice":
            records.append(Notice(record_id=record_id, source=source, text=text, images=images))
        else:
            records.append(Prose(record_id=record_id, source=source, text=text, images=images))
    if not records:
        raise ValueError("Review must produce at least one record")
    return records


def _occurrence_assets(directory: Path, location: dict) -> dict[str, set[str]]:
    part = location.get("part")
    index = location.get("element_index")
    if not isinstance(part, str) or type(index) is not int:
        return {}
    matches = defaultdict(set)
    try:
        with (directory / "image_assets.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                asset = json.loads(line)
                for occurrence in asset["occurrences"]:
                    if any(occurrence.get(key) != location[key] for key in ("part", "element_index", "pdf_page")):
                        continue
                    path = Path(occurrence["source"])
                    # Match the local curated occurrence, never open a path supplied by HTML.
                    if path.parts[-4:-1] == (part, "output", "images"):
                        matches[str(PurePosixPath("images", path.name))].add((path, asset["asset_id"]))
    except FileNotFoundError:
        return {}
    found = {}
    for src, candidates in matches.items():
        if len(candidates) != 1:
            continue
        path, asset_id = next(iter(candidates))
        try:
            with Image.open(path) as image:
                if asset_id == "img:" + pixel_digest(image.convert("RGB"))[:20]:
                    found[src] = {asset_id}
        except (OSError, Image.DecompressionBombError):
            continue
    return found


def stage(curator_root: Path, cases: list[ReviewCase]) -> dict:
    directories = defaultdict(list)
    for path in sorted(curator_root.glob("*/report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        directories[report["pdf_sha256"]].append((path.parent, report["pdf_pages"]))
    records = []
    pending = []
    reviewed = set()
    for case in cases:
        key = case.document_id, case.pdf_page, case.content_id
        if key in reviewed:
            raise ValueError("Duplicate review case")
        reviewed.add(key)
        matches = directories[case.document_id]
        if len(matches) != 1 or case.pdf_page > matches[0][1]:
            raise ValueError("Expected exactly one curation report covering the reviewed page")
        directory = matches[0][0]
        with (directory / "chunks.jsonl").open(encoding="utf-8") as stream:
            chunks = [chunk for line in stream if (chunk := json.loads(line))["content_id"] == case.content_id]
        if len(chunks) != 1 or chunks[0]["kind"] != "table":
            raise ValueError("Expected exactly one reviewed table chunk")
        locations = [
            source
            for occurrence in chunks[0]["occurrences"]
            for source in occurrence["sources"]
            if source["pdf_page"] == case.pdf_page
        ]
        if not locations:
            raise ValueError("Table chunk has no source reference on the reviewed page")
        try:
            if len(locations) != 1:
                raise ReviewRequired("ambiguous_occurrence", "Expected a single occurrence on the reviewed page")
            assets = _occurrence_assets(directory, locations[0]) if case.image_asset_ids and not case.defer else {}
            records.extend(project(chunks[0]["text"], case, assets))
        except ReviewRequired as exc:
            pending.append(
                PendingReview(
                    document_id=case.document_id, pdf_page=case.pdf_page, content_id=case.content_id, reason=exc.reason
                )
            )
    return StagingBundle(
        projection_version=2,
        staging_only=True,
        source_cases=len(cases),
        counts=dict(Counter(record.kind for record in records)),
        records=records,
        pending_reviews=pending,
    ).model_dump()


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
