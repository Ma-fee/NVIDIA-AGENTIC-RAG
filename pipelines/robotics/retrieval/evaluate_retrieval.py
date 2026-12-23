#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a small retrieval evaluation set against the local robotics retrieval service."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CASES = REPO_ROOT / "tests" / "robotics_knowledge" / "retrieval" / "eval_cases_irb360.json"


def _collect_pages(value: Any, pages: set[int]) -> None:
    if isinstance(value, dict):
        for key in ("pdf_page", "page_number", "page"):
            page = value.get(key)
            if isinstance(page, int) and not isinstance(page, bool) and page > 0:
                pages.add(page)
        for child in value.values():
            _collect_pages(child, pages)
    elif isinstance(value, list):
        for child in value:
            _collect_pages(child, pages)


def _collect_sections(value: Any, sections: set[str]) -> None:
    if isinstance(value, dict):
        section_id = value.get("section_id")
        if isinstance(section_id, str) and section_id:
            sections.add(section_id)
        for child in value.values():
            _collect_sections(child, sections)
    elif isinstance(value, list):
        for child in value:
            _collect_sections(child, sections)


def _entry_texts(entry: dict[str, Any]) -> list[str]:
    texts = [entry.get("text") or ""]
    table = entry.get("table")
    if isinstance(table, dict):
        for row in table.get("matched_rows") or []:
            if isinstance(row, dict) and isinstance(row.get("text"), str):
                texts.append(row["text"])
    for chunk in entry.get("linked_chunks") or []:
        if isinstance(chunk, dict) and isinstance(chunk.get("text"), str):
            texts.append(chunk["text"])
    return [text for text in texts if isinstance(text, str)]


def result_matches(entry: dict[str, Any], expect: dict[str, Any]) -> bool:
    if "types" in expect and entry.get("type") not in expect["types"]:
        return False
    pages: set[int] = set()
    sections: set[str] = set()
    _collect_pages(entry.get("occurrences"), pages)
    _collect_sections(entry.get("occurrences"), sections)
    for chunk in entry.get("linked_chunks") or []:
        _collect_pages(chunk, pages)
        _collect_sections(chunk, sections)
    if "sections_any" in expect and not sections.intersection(expect["sections_any"]):
        return False
    if "pages_any" in expect and not pages.intersection(expect["pages_any"]):
        return False
    texts = "\n".join(_entry_texts(entry)).lower()
    if "contains_any" in expect and not any(str(needle).lower() in texts for needle in expect["contains_any"]):
        return False
    if "table_matched_contains" in expect:
        rows = (entry.get("table") or {}).get("matched_rows") or []
        row_text = "\n".join(str(row.get("text", "")) for row in rows if isinstance(row, dict)).lower()
        if str(expect["table_matched_contains"]).lower() not in row_text:
            return False
    if "min_images" in expect and len(entry.get("images") or []) < int(expect["min_images"]):
        return False
    return True


def _flatten_results(payload: dict[str, Any]) -> list[dict[str, Any]]:
    groups = payload.get("results") or {}
    entries: list[dict[str, Any]] = []
    for group in groups.values():
        if isinstance(group, list):
            entries.extend(item for item in group if isinstance(item, dict))
    return entries


def evaluate_case(client: httpx.Client, case: dict[str, Any], default_top_k: int) -> dict[str, Any]:
    request = {
        "query": case["query"],
        "top_k": int(case.get("top_k") or default_top_k),
        "modality": case.get("modality", "text"),
    }
    for key in ("document_id", "section_id", "include_descendants"):
        if key in case:
            request[key] = case[key]
    response = client.post("/search", json=request)
    response.raise_for_status()
    entries = _flatten_results(response.json())
    expect = case.get("expect", {})
    match_rank = None
    for rank, entry in enumerate(entries[: request["top_k"]], 1):
        if result_matches(entry, expect):
            match_rank = rank
            break
    return {
        "id": case["id"],
        "query": case["query"],
        "modality": request["modality"],
        "hit": match_rank is not None,
        "rank": match_rank,
        "returned": len(entries),
        "top_types": [entry.get("type") for entry in entries[: request["top_k"]]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    data = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = data["cases"]
    reports = []
    with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=args.timeout) as client:
        for case in cases:
            try:
                report = evaluate_case(client, case, args.top_k)
            except Exception as exc:
                report = {
                    "id": case["id"],
                    "query": case["query"],
                    "modality": case.get("modality", "text"),
                    "hit": False,
                    "rank": None,
                    "returned": 0,
                    "error": type(exc).__name__,
                }
            reports.append(report)
    total = len(reports)
    hits = sum(1 for report in reports if report["hit"])
    reciprocal = sum(1.0 / report["rank"] for report in reports if report["rank"])
    summary = {
        "cases": total,
        "hits": hits,
        "recall_at_k": round(hits / total, 4) if total else 0.0,
        "mrr_at_k": round(reciprocal / total, 4) if total else 0.0,
        "results": reports,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
