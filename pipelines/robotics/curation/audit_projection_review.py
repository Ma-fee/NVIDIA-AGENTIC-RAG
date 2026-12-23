# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare local staging outcomes with explicitly recorded PDF-review expectations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Annotated
from typing import Literal

from pydantic import Field
from pydantic import PositiveInt
from pydantic import TypeAdapter
from pydantic import model_validator

from pipelines.robotics.curation.stage_table_projection import ReviewCase
from pipelines.robotics.curation.stage_table_projection import stage
from pipelines.robotics.curation.table_projection_contract import CONTENT_ID
from pipelines.robotics.curation.table_projection_contract import Contract
from pipelines.robotics.curation.table_projection_contract import ReviewReason
from pipelines.robotics.curation.table_projection_contract import Source


class TableShape(Contract):
    kind: Literal["table"]
    rows: PositiveInt
    header_rows: list[PositiveInt]
    # Coordinates in the staged table, not the source HTML (row, column, image count).
    image_cells: list[tuple[PositiveInt, PositiveInt, PositiveInt]] = Field(default_factory=list)


class TextShape(Contract):
    kind: Literal["notice", "prose"]
    images: int = Field(default=0, ge=0)


class Expectation(Source):
    content_id: str = Field(pattern=CONTENT_ID)
    finding: str = Field(min_length=1)
    records: list[Annotated[TableShape | TextShape, Field(discriminator="kind")]] = Field(default_factory=list)
    pending_reason: ReviewReason | None = None

    @model_validator(mode="after")
    def check_outcome(self) -> Expectation:
        if bool(self.records) == (self.pending_reason is not None):
            raise ValueError("Review must expect records or one pending reason, not both")
        return self


def _key(case: ReviewCase | Expectation) -> tuple[str, int, str]:
    return case.document_id, case.pdf_page, case.content_id


def _shape(record: dict) -> dict:
    if record["kind"] != "table":
        return {"kind": record["kind"], "images": len(record["images"])}
    return {
        "kind": "table",
        "rows": len(record["rows"]),
        "header_rows": [row["number"] for row in record["rows"] if row["role"] == "header"],
        "image_cells": [
            (row["number"], cell["column"], len(cell["images"]))
            for row in record["rows"]
            for cell in row["cells"]
            if cell["images"]
        ],
    }


def audit(curator_root: Path, plan: list[ReviewCase], expectations: list[Expectation]) -> dict:
    expected = {_key(row): row for row in expectations}
    planned = {_key(case) for case in plan}
    if not plan or len(planned) != len(plan) or len(expected) != len(expectations) or expected.keys() != planned:
        raise ValueError("Review plan and expectations must cover the same unique source cases")

    results = []
    for case in plan:
        check = expected[_key(case)]
        row = check.model_dump()
        try:
            # Stage each case independently so that two chunks on the same PDF page
            # never get credited for one another's records.
            bundle = stage(curator_root, [case])
            records = [_shape(record) for record in bundle["records"]]
            pending = [item["reason"] for item in bundle["pending_reviews"]]
            expected_pending = [check.pending_reason] if check.pending_reason else []
            row.update(
                matches=records == row["records"] and pending == expected_pending,
                staged_records=records,
                pending_reasons=pending,
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            row.update(matches=False, error_type=type(exc).__name__)
        results.append(row)
    return {
        "scope": "reviewed sample only; not automatic classification or PDF text fidelity",
        "cases": len(results),
        "matches": sum(row["matches"] for row in results),
        "expected_pending": sum(row.pending_reason is not None for row in expectations),
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curator_root", type=Path)
    parser.add_argument("review_plan", type=Path)
    parser.add_argument("expectations", type=Path)
    args = parser.parse_args()
    try:
        plan = TypeAdapter(list[ReviewCase]).validate_json(args.review_plan.read_bytes())
        expectations = TypeAdapter(list[Expectation]).validate_json(args.expectations.read_bytes())
        result = audit(args.curator_root, plan, expectations)
    except (OSError, ValueError) as exc:
        print(json.dumps({"error_type": type(exc).__name__}))
        return 2
    print(json.dumps(result, indent=2))
    return int(result["matches"] != result["cases"])


if __name__ == "__main__":
    raise SystemExit(main())
