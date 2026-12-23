# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("bs4")
pytest.importorskip("lxml")

from pipelines.robotics.retrieval.evaluate_table_parsers import candidate_grid  # noqa: E402
from pipelines.robotics.retrieval.evaluate_table_parsers import compare_rows  # noqa: E402
from pipelines.robotics.retrieval.evaluate_table_parsers import evaluate  # noqa: E402


def test_synthetic_grid_cases():
    fixture = Path(__file__).resolve().parents[1] / "curation/quality_fixtures/table_grid_cases.json"
    result = evaluate(json.loads(fixture.read_text()))
    assert result["cases"] == 10
    assert result["candidate_passed"] == result["cases"]
    assert result["baseline_passed"] == 6
    leading_zero = next(row for row in result["results"] if row["id"] == "preserve_leading_zero_codes")
    assert leading_zero["candidate_matches"]


def test_nested_and_multiple_tables_are_rejected_instead_of_silently_flattened():
    with pytest.raises(ValueError):
        candidate_grid("<table><tr><td><table><tr><td>x</td></tr></table></td></tr></table>")
    with pytest.raises(ValueError):
        candidate_grid("<table><tr><td>A</td></tr></table><table><tr><td>B</td></tr></table>")


def test_layout_hints_keep_provenance_and_do_not_treat_first_row_as_header():
    html = """<table>
      <tr><td>Part</td><td>Code</td></tr>
      <tr><td>Warning sensor</td><td>001</td></tr>
      <tr><td colspan="2">&nbsp;</td></tr>
      <tr><td colspan="2"><strong>Caution</strong><br>See the manual.</td></tr>
      <tr><td colspan="2">小心请参阅手册。</td></tr>
      <tr><td colspan="2"><img src="diagram.jpg"></td></tr>
      <tr><td colspan="2">Accessories</td></tr>
      <tr><th colspan="2">Declared header</th></tr>
    </table>"""
    row = {
        "document_id": "document",
        "content_id": "chunk",
        "text": html,
        "occurrences": [{"sources": [{"pdf_page": 3}, {"pdf_page": 2}, {"pdf_page": 3}]}],
    }
    result = compare_rows([row])["results"][0]
    assert result["pdf_pages"] == [2, 3]
    assert result["layout_hints"] == [
        {"html_row": 3, "kind": "spacer_candidate"},
        {"html_row": 4, "kind": "notice_candidate"},
        {"html_row": 5, "kind": "notice_candidate"},
        {"html_row": 6, "kind": "full_width_review"},
        {"html_row": 7, "kind": "full_width_review"},
        {"html_row": 8, "kind": "explicit_header"},
    ]
    assert "See the manual" not in json.dumps(result)
    assert candidate_grid(html)[3] == ["Caution See the manual."] * 2  # no filtering in the shadow audit


def test_partial_spans_and_one_column_values_do_not_generate_notice_hints():
    tables = [
        "<table><tr><td>Caution</td></tr></table>",
        '<table><tr><td rowspan="2">Category</td><td>A</td><td>B</td></tr>'
        '<tr><td colspan="2">Warning threshold</td></tr></table>',
        '<table><tr><td colspan="2" rowspan="2">Notice</td></tr><tr></tr></table>',
    ]
    result = compare_rows([{"text": html, "document_id": "d", "content_id": "c"} for html in tables])
    assert result["errors"] == 0
    assert result["layout_hint_counts"] == {}
