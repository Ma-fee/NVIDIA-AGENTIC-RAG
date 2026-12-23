#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare table parsers with hand-authored grid fixtures; does not update indexes."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from bs4 import Tag
from robotics_knowledge.domain.text import parse_table_cells

from pipelines.robotics.curation.mineru_table_html import MEDIA_SELECTOR
from pipelines.robotics.curation.mineru_table_html import expand_text_grid
from pipelines.robotics.curation.mineru_table_html import single_table

# A label plus a full-width cell provides a review hint, not proof of a notice.
_NOTICE_LABEL = re.compile(r"^(?:(?:danger|warning|caution|notice|note)\b|危险|警告|小心|注意)", re.IGNORECASE)


def candidate_grid(html: str) -> list[list[str]]:
    """Experimental pandas HTML grid; do not infer the first row is a header."""
    return expand_text_grid(single_table(html))


def layout_hints(table: Tag, width: int) -> list[dict[str, Any]]:
    """Audit source HTML rows, not pandas row indices or verified PDF semantics."""
    hints = []
    for index, row in enumerate(table.find_all("tr"), 1):
        cells = row.find_all(["th", "td"], recursive=False)
        if not cells:
            continue
        if row.find_parent("thead") is not None or all(cell.name == "th" for cell in cells):
            kind = "explicit_header"
        elif width < 2 or len(cells) != 1 or cells[0].get("colspan") != str(width):
            continue
        elif cells[0].get("rowspan", "1") != "1":
            continue  # Do not label a cell spanning several rows as a separator.
        else:
            cell = cells[0]
            # Using a separator here also recognizes a label wrapped in markup,
            # e.g. <strong>Caution</strong> followed by a new line.
            text = cell.get_text(" ", strip=True)
            if _NOTICE_LABEL.match(text):
                kind = "notice_candidate"
            elif not text and not cell.select_one(MEDIA_SELECTOR):
                kind = "spacer_candidate"
            else:
                kind = "full_width_review"
        hints.append({"html_row": index, "kind": kind})
    return hints


def evaluate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    results = []
    for case in cases:
        expected = case["grid"]
        baseline = parse_table_cells(case["html"])
        try:
            candidate = candidate_grid(case["html"])
            error = None
        except (ValueError, TypeError) as exc:
            candidate = None
            error = type(exc).__name__
        results.append(
            {
                "id": case["id"],
                "baseline_matches": baseline == expected,
                "candidate_matches": candidate == expected,
                "baseline": baseline,
                "candidate": candidate,
                "candidate_error": error,
            }
        )
    return {
        "scope": "synthetic grid fixtures only; not document-level or retrieval-quality evaluation",
        "cases": len(results),
        "baseline_passed": sum(r["baseline_matches"] for r in results),
        "candidate_passed": sum(r["candidate_matches"] for r in results),
        "results": results,
    }


def compare_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    results = []
    for row in rows:
        baseline = parse_table_cells(row["text"])
        try:
            table = single_table(row["text"])
            candidate = expand_text_grid(table)
            hints = layout_hints(table, max(map(len, candidate), default=0))
            error = None
        except (ValueError, TypeError) as exc:
            candidate = None
            hints = []
            error = type(exc).__name__
        pages = {
            source["pdf_page"]
            for occurrence in row.get("occurrences", [])
            for source in occurrence.get("sources", [])
            if "pdf_page" in source
        }
        results.append(
            {
                "document_id": row["document_id"],
                "content_id": row["content_id"],
                "pdf_pages": sorted(pages),
                "same_grid": candidate == baseline if candidate is not None else None,
                "candidate_error": error,
                "layout_hints": hints,
            }
        )
    return {
        "scope": "sampled table-grid differences and structural review hints; no ground truth or retrieval accuracy",
        "tables": len(results),
        "documents": len({row["document_id"] for row in results}),
        "differences": sum(row["same_grid"] is False for row in results),
        "errors": sum(row["candidate_error"] is not None for row in results),
        "layout_hint_counts": dict(sorted(Counter(h["kind"] for row in results for h in row["layout_hints"]).items())),
        "results": results,
    }


def postgres_sample(per_document: int) -> list[dict[str, Any]]:
    import psycopg
    from psycopg.rows import dict_row
    from robotics_knowledge.infrastructure.config import Settings

    with psycopg.connect(
        Settings.from_env().database_url, options="-c search_path=robotics,public", row_factory=dict_row
    ) as db:
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        return db.execute(
            """SELECT document_id,content_id,text,occurrences FROM (
                 SELECT document_id,content_id,text,occurrences,
                   row_number() OVER (PARTITION BY document_id ORDER BY md5(content_id)) AS n
                 FROM chunks WHERE kind='table'
               ) AS sample WHERE n <= %s ORDER BY document_id,n""",
            (per_document,),
        ).fetchall()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, nargs="?")
    parser.add_argument("--sample-postgres", type=int, metavar="N", help="Read at most N tables per document")
    args = parser.parse_args()
    if (args.fixtures is None) == (args.sample_postgres is None) or (
        args.sample_postgres is not None and not 1 <= args.sample_postgres <= 100
    ):
        parser.error("provide exactly one of fixtures or --sample-postgres N (1–100)")
    try:
        if args.fixtures is not None:
            cases = json.loads(args.fixtures.read_text(encoding="utf-8"))
            if not isinstance(cases, list) or not cases:
                raise ValueError("Fixtures must be a nonempty list")
            result = evaluate(cases)
            status = 1 if result["candidate_passed"] != result["cases"] else 0
        else:
            result = compare_rows(postgres_sample(args.sample_postgres))
            status = 1 if not result["tables"] or result["errors"] else 0
    except Exception as exc:
        # Database exception messages may contain connection details.
        print(json.dumps({"error": type(exc).__name__}))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
