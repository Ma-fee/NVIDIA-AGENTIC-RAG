# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("bs4")
pytest.importorskip("lxml")

from pipelines.robotics.curation.audit_projection_review import Expectation  # noqa: E402
from pipelines.robotics.curation.audit_projection_review import TableShape  # noqa: E402
from pipelines.robotics.curation.audit_projection_review import audit  # noqa: E402
from pipelines.robotics.curation.audit_projection_review import main  # noqa: E402
from pipelines.robotics.curation.stage_table_projection import ReviewCase  # noqa: E402
from pipelines.robotics.curation.stage_table_projection import ReviewGroup  # noqa: E402
from pipelines.robotics.curation.table_projection_contract import ImageRef  # noqa: E402


@pytest.fixture
def local_review(tmp_path):
    folder = tmp_path / "curated"
    folder.mkdir()
    document = "a" * 64
    page = 3
    html = "<table><tr><td>Heading</td></tr><tr><td>001</td></tr></table>"
    content = "c:" + sha256(("table\0" + html).encode()).hexdigest()[:20]
    (folder / "report.json").write_text(json.dumps({"pdf_sha256": document, "pdf_pages": page}))
    (folder / "chunks.jsonl").write_text(
        json.dumps(
            {"content_id": content, "kind": "table", "text": html, "occurrences": [{"sources": [{"pdf_page": page}]}]}
        )
    )
    key = {"document_id": document, "pdf_page": page, "content_id": content}
    case = ReviewCase(**key, tables=[ReviewGroup(first_row=1, last_row=2, header_rows=[1])])
    expected = Expectation(
        **key, finding="A grid with a header.", records=[TableShape(kind="table", rows=2, header_rows=[1])]
    )
    return tmp_path, case, expected


def test_review_fails_on_wrong_kind_or_silent_deferral(local_review):
    root, case, expected = local_review
    assert audit(root, [case], [expected])["matches"] == 1
    other = case.model_copy(update={"tables": [], "prose_rows": [1, 2]})
    result = audit(root, [other], [expected])
    assert result["matches"] == 0
    assert [row["kind"] for row in result["results"][0]["staged_records"]] == ["prose", "prose"]
    deferred = case.model_copy(update={"defer": "missing_source_structure"})
    pending = Expectation(
        document_id=case.document_id,
        content_id=case.content_id,
        pdf_page=case.pdf_page,
        finding="List structure is missing.",
        pending_reason="missing_source_structure",
    )
    assert audit(root, [deferred], [expected])["matches"] == 0
    assert audit(root, [case], [pending])["matches"] == 0
    assert audit(root, [deferred], [pending])["matches"] == 1
    assert str(root) not in json.dumps(result)
    assert "001" not in json.dumps(result)


def test_review_fails_when_icon_moves_to_another_cell(local_review, monkeypatch):
    root, case, expected = local_review
    expected.records = [TableShape(kind="table", rows=2, header_rows=[1], image_cells=[(2, 1, 1)])]
    projected = {
        "kind": "table",
        "rows": [
            {"number": 1, "role": "header", "cells": [{"column": 1, "images": []}]},
            {
                "number": 2,
                "role": "data",
                "cells": [{"column": 2, "images": [ImageRef(asset_id="img:" + "b" * 20, offset=0).model_dump()]}],
            },
        ],
    }

    def stage_result(*_args):
        return {"records": [projected], "pending_reviews": []}

    monkeypatch.setattr("pipelines.robotics.curation.audit_projection_review.stage", stage_result)
    assert audit(root, [case], [expected])["matches"] == 0
    projected["rows"][1]["cells"][0]["column"] = 1
    assert audit(root, [case], [expected])["matches"] == 1


def test_review_requires_exact_coverage_and_returns_nonzero(local_review, monkeypatch):
    root, case, expected = local_review
    with pytest.raises(ValueError, match="same unique source cases"):
        audit(root, [case], [])
    with pytest.raises(ValueError, match="same unique source cases"):
        audit(root, [case], [expected, expected])
    plan = root / "plan.json"
    facts = root / "expectations.json"
    plan.write_text(json.dumps([case.model_dump()]))
    facts.write_text(json.dumps([expected.model_dump()]))
    monkeypatch.setattr(sys, "argv", ["audit_projection_review", str(root), str(plan), str(facts)])
    assert main() == 0
    facts.write_text(
        json.dumps(
            [expected.model_copy(update={"records": [TableShape(kind="table", rows=1, header_rows=[])]}).model_dump()]
        )
    )
    assert main() == 1


def test_checked_in_expectations_cover_plan():
    fixture = Path(__file__).with_name("quality_fixtures")
    plan = json.loads((fixture / "table_projection_review_plan.json").read_bytes())
    expected = json.loads((fixture / "table_projection_expectations.json").read_bytes())

    def key(row):
        return row["document_id"], row["pdf_page"], row["content_id"]

    assert len({key(row) for row in plan}) == len(plan) == len(expected)
    assert {key(row) for row in plan} == {key(row) for row in expected}
