#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Compare stored MinerU table regions to PDF vector grids, offline and read-only."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

import pdfplumber

_COORDINATE_SCALE = 1000
_PART_NAME = re.compile(r"pages_\d+_\d+")


def pdf_bbox(box: list[int], page_box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Convert MinerU's 0–1000 top-origin box to PDF points, including page origin."""
    left, top, right, bottom = box
    if not (0 <= left < right <= _COORDINATE_SCALE and 0 <= top < bottom <= _COORDINATE_SCALE):
        raise ValueError("Invalid MinerU bounding box")
    x0, y0, x1, y1 = page_box
    width, height = x1 - x0, y1 - y0
    return (
        x0 + width * left / _COORDINATE_SCALE,
        y0 + height * top / _COORDINATE_SCALE,
        x0 + width * right / _COORDINATE_SCALE,
        y0 + height * bottom / _COORDINATE_SCALE,
    )


def _contains(outer, inner) -> bool:
    return outer[0] <= inner[0] <= inner[2] <= outer[2] and outer[1] <= inner[1] <= inner[3] <= outer[3]


def detected_grids(tables, region) -> list[dict]:
    """Select grids by center in the region; annotate contained grids rather than hiding them."""
    found = []
    for table in tables:
        left, top, right, bottom = table.bbox
        x, y = (left + right) / 2, (top + bottom) / 2
        if _contains(region, (x, y, x, y)):
            found.append(table)
    return [
        {
            "bbox_points": [round(value, 2) for value in table.bbox],
            "rows": len(table.rows),
            "columns": len(table.columns),
            "contained_by_another_grid": any(
                other.bbox != table.bbox and _contains(other.bbox, table.bbox) for other in found
            ),
        }
        for table in found
    ]


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _one(paths, description: str):
    matches = list(paths)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {description}; found {len(matches)}")
    return matches[0]


def _source_for_page(curated: Path, content_id: str, page: int) -> dict:
    rows = []
    with (curated / "chunks.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            chunk = json.loads(line)
            if chunk["kind"] == "table" and chunk["content_id"] == content_id:
                rows.extend(
                    source
                    for occurrence in chunk["occurrences"]
                    for source in occurrence["sources"]
                    if source["pdf_page"] == page
                )
    return _one(rows, "table occurrence on the requested page")


def _check_mineru(part: Path, source: dict, document_id: str) -> list[str] | None:
    state = _json(part / "state.json")
    if state["source_sha256"] != document_id or state["status"] != "complete":
        raise ValueError("MinerU checkpoint does not match the verified PDF")
    entries = _json(_one((part / "output").glob("*_content_list.json"), "MinerU content list"))
    index = source["element_index"]
    if not 0 <= index < len(entries):
        raise ValueError("MinerU element index out of range")
    element = entries[index]
    page_index = source["pdf_page"] - state["page_start"]
    if not 0 <= page_index <= state["page_end"] - state["page_start"]:
        raise ValueError("Source page outside MinerU part")
    if element["type"] != "table" or element["page_idx"] != page_index or element["bbox"] != source["bbox"]:
        raise ValueError("MinerU element does not match the curated source reference")
    v2_artifacts = list((part / "output").glob("*_content_list_v2.json"))
    if not v2_artifacts:
        return None
    pages_v2 = _json(_one(v2_artifacts, "MinerU v2 content list"))
    if not 0 <= page_index < len(pages_v2):
        raise ValueError("MinerU v2 page index out of range")
    return sorted(item["type"] for item in pages_v2[page_index] if item.get("bbox") == source["bbox"])


def audit(root: Path, cases: list[dict]) -> dict:
    pdf_root = root / "pdf_originals"
    pdfs = defaultdict(list)
    for path in pdf_root.rglob("*.pdf"):
        pdfs[path.name].append(path)
    index = {row["sha256"]: row for row in _json(root / "metadata/document_index.json")}
    reports = defaultdict(list)
    for path in (root / "curator_trials").glob("*/report.json"):
        reports[_json(path)["pdf_sha256"]].append(path.parent)
    results = []
    for case in cases:
        document_id, page_number = case["document_id"], case["pdf_page"]
        try:
            curated = _one(reports[document_id], "curation report")
            filename = Path(index[document_id]["pdf_path"]).name
            pdf_path = _one(pdfs[filename], "local source PDF")
            with pdf_path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != document_id:
                    raise ValueError("Local PDF hash does not match document ID")
            source = _source_for_page(curated, case["content_id"], page_number)
            if _PART_NAME.fullmatch(source["part"]) is None:
                raise ValueError("Invalid MinerU part label")
            parsed = root / "parsed" / pdf_path.relative_to(pdf_root).parent / pdf_path.stem / "mineru_vlm_parts"
            v2_types = _check_mineru(parsed / source["part"], source, document_id)
            with pdfplumber.open(pdf_path) as pdf:
                if not 1 <= page_number <= len(pdf.pages):
                    raise ValueError("PDF page out of range")
                page = pdf.pages[page_number - 1]
                box = pdf_bbox(source["bbox"], page.bbox)
                grids = detected_grids(page.find_tables(), box)
            outer_grids = sum(not grid["contained_by_another_grid"] for grid in grids)
            results.append(
                {**case, "mineru_v2_same_box_types": v2_types, "pdf_grids": grids, "outer_grids": outer_grids}
            )
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            results.append({**case, "error_type": type(exc).__name__})
    return {
        "scope": "targeted geometric comparison only; lack of vector grids does not prove lack of a table",
        "pdfplumber_version": version("pdfplumber"),
        "cases": len(results),
        "outer_grid_count_matches": sum(row.get("outer_grids") == row["visible_tables"] for row in results),
        "mineru_v2_unavailable": sum(
            "mineru_v2_same_box_types" in row and row["mineru_v2_same_box_types"] is None for row in results
        ),
        "errors": sum("error_type" in row for row in results),
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("fixtures", type=Path)
    args = parser.parse_args()
    try:
        cases = _json(args.fixtures)
        if not isinstance(cases, list) or not cases:
            raise ValueError("Expected a nonempty review case list")
        result = audit(args.data_root, cases)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"error_type": type(exc).__name__}))
        return 2
    print(json.dumps(result, indent=2))
    return 1 if result["errors"] or result["outer_grid_count_matches"] != result["cases"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
