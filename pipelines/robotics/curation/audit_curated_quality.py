#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only structural audit of local Curator artifacts; never synchronizes data."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import ValidationError


class Contract(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)


class Report(Contract):
    pdf_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pdf_pages: int = Field(gt=0)
    document_language: str = Field(min_length=1)
    counts: dict[str, int]


class Section(Contract):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    parent_id: str | None
    pages: list[int]


class Block(Contract):
    block_id: str = Field(min_length=1)
    type: str = Field(min_length=1)
    text: str = Field(min_length=1)
    occurrences: list[dict[str, Any]] = Field(min_length=1)


class Chunk(Contract):
    content_id: str = Field(min_length=1)
    kind: str
    text: str = Field(min_length=1)
    occurrences: list[dict[str, Any]] = Field(min_length=1)


class Asset(Contract):
    asset_id: str = Field(min_length=1)
    size: tuple[int, int] | list[int]
    source: str = Field(min_length=1)
    occurrences: list[dict[str, Any]] = Field(min_length=1)


class Group(Contract):
    group_id: str = Field(min_length=1)
    representative: str = Field(min_length=1)
    member_asset_ids: list[str] = Field(min_length=1)
    occurrences: list[dict[str, Any]] = Field(min_length=1)


FILES = {
    "navigation.json": (Section, False, "section_nodes", "id"),
    "blocks.jsonl": (Block, True, "unique_exact_blocks", "block_id"),
    "chunks.jsonl": (Chunk, True, "unique_exact_chunks", "content_id"),
    "image_assets.jsonl": (Asset, True, "exact_pixel_unique_assets", "asset_id"),
    "image_groups.jsonl": (Group, True, "visual_asset_groups", "group_id"),
}


def audit_document(directory: Path) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []

    def issue(code: str, file: str, detail: str) -> None:
        issues.append({"code": code, "file": file, "detail": detail})

    try:
        report = Report.model_validate_json((directory / "report.json").read_bytes())
    except (OSError, ValidationError) as exc:
        issue("invalid_report", "report.json", type(exc).__name__)
        return {"directory": directory.name, "document_id": None, "issues": issues}
    rows: dict[str, list[Any]] = {}
    for filename, (model, jsonl, count_key, id_key) in FILES.items():
        path = directory / filename
        if model is Group and count_key not in report.counts and not path.exists():
            rows[filename] = []
            continue
        parsed = []
        try:
            with path.open(encoding="utf-8") as source:
                values = (
                    ((line_no, json.loads(line)) for line_no, line in enumerate(source, 1) if line.strip())
                    if jsonl
                    else [(0, json.load(source))]
                )
                for line_no, value in values:
                    if not jsonl:
                        if not isinstance(value, list):
                            raise ValueError("navigation must be an array")
                        entries = enumerate(value, 1)
                    else:
                        entries = [(line_no, value)]
                    for index, entry in entries:
                        try:
                            parsed.append(model.model_validate(entry))
                        except ValidationError:
                            issue("schema_error", filename, f"record {index}")
        except (OSError, ValueError) as exc:
            issue("unreadable_artifact", filename, type(exc).__name__)
        rows[filename] = parsed
        ids = [getattr(row, id_key) for row in parsed]
        if len(ids) != len(set(ids)):
            issue("duplicate_id", filename, "record identifiers are not unique")
        if report.counts.get(count_key) != len(parsed):
            issue("count_mismatch", filename, f"report={report.counts.get(count_key)} valid_records={len(parsed)}")
    sections = {x.id: x for x in rows["navigation.json"]}
    for section in sections.values():
        if section.pages != sorted(set(section.pages)):
            issue("section_pages_unsorted", "navigation.json", section.id)
        if any(page < 1 or page > report.pdf_pages for page in section.pages):
            issue("page_out_of_range", "navigation.json", section.id)
        visited = {section.id}
        parent = section.parent_id
        while parent:
            if parent not in sections:
                issue("missing_parent", "navigation.json", section.id)
                break
            if parent in visited:
                issue("parent_cycle", "navigation.json", section.id)
                break
            visited.add(parent)
            parent = sections[parent].parent_id
    assets = {x.asset_id for x in rows["image_assets.jsonl"]}
    for asset in rows["image_assets.jsonl"]:
        if len(asset.size) != 2 or any(n <= 0 for n in asset.size):
            issue("invalid_image_size", "image_assets.jsonl", asset.asset_id)
    for group in rows["image_groups.jsonl"]:
        if set(group.member_asset_ids) - assets:
            issue("missing_group_member", "image_groups.jsonl", group.group_id)
    for filename in ("blocks.jsonl", "chunks.jsonl", "image_assets.jsonl", "image_groups.jsonl"):
        for row in rows[filename]:
            for occurrence in row.occurrences:
                section_id = occurrence.get("section_id")
                if section_id is not None and section_id not in sections:
                    issue("missing_occurrence_section", filename, str(section_id))
                if filename == "chunks.jsonl":
                    locations = occurrence.get("sources", [])
                elif filename == "blocks.jsonl":
                    locations = [occurrence.get("source")]
                else:
                    locations = [occurrence]
                if filename == "chunks.jsonl" and (not isinstance(locations, list) or not locations):
                    issue("missing_chunk_sources", filename, row.content_id)
                    continue
                for location in locations:
                    if isinstance(location, dict):
                        page = location.get("pdf_page")
                        if not isinstance(page, int) or isinstance(page, bool) or not 1 <= page <= report.pdf_pages:
                            issue("invalid_occurrence_page", filename, str(page))
                    else:
                        issue("invalid_occurrence_location", filename, type(location).__name__)
    return {"directory": directory.name, "document_id": report.pdf_sha256, "issues": issues}


def audit_root(root: Path) -> dict[str, Any]:
    if not root.is_dir():
        raise ValueError("Curator root does not exist or is not a directory")
    directories = sorted(
        p for p in root.iterdir() if p.is_dir() and any((p / name).exists() for name in ("report.json", *FILES))
    )
    documents = [audit_document(path) for path in directories]
    ids = Counter(d["document_id"] for d in documents if d["document_id"])
    duplicates = sorted(doc_id for doc_id, count in ids.items() if count > 1)
    counts = Counter(issue["code"] for doc in documents for issue in doc["issues"])
    return {
        "contract_version": 1,
        "scope": "local curated artifacts only; not source fidelity, PostgreSQL, S3, or retrieval quality",
        "documents_checked": len(documents),
        "documents_with_issues": sum(bool(d["issues"]) for d in documents),
        "duplicate_document_ids": duplicates,
        "issue_counts": dict(sorted(counts.items())),
        "documents": documents,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curator_root", type=Path, help="Directory containing per-document curated artifacts")
    args = parser.parse_args()
    try:
        result = audit_root(args.curator_root)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return (
        1
        if result["documents_with_issues"] or result["duplicate_document_ids"] or not result["documents_checked"]
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
