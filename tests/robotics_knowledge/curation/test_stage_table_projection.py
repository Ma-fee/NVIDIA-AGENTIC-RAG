# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from hashlib import sha256

import pytest

pytest.importorskip("pandas")
pytest.importorskip("bs4")
pytest.importorskip("lxml")

from pipelines.robotics.curation.stage_table_projection import ReviewCase  # noqa: E402
from pipelines.robotics.curation.stage_table_projection import ReviewGroup  # noqa: E402
from pipelines.robotics.curation.stage_table_projection import project  # noqa: E402
from pipelines.robotics.curation.stage_table_projection import stage  # noqa: E402


def review(html, groups, **kwargs):
    return ReviewCase(
        document_id="a" * 64,
        content_id="c:" + sha256(("table\0" + html).encode()).hexdigest()[:20],
        pdf_page=2,
        tables=[ReviewGroup(first_row=first, last_row=last, header_rows=headers) for first, last, headers in groups],
        **kwargs,
    )


def test_staging_preserves_spans_and_emits_independent_notice(tmp_path):
    html = (
        '<table><tr><td>Category</td><td>Code</td></tr><tr><td rowspan="2">Kit</td><td>001</td></tr>'
        '<tr><td>002</td></tr><tr><td colspan="2">&nbsp;</td></tr>'
        '<tr><td colspan="2">Notice: see source.</td></tr></table>'
    )
    case = review(html, [(1, 3, [1])], spacer_rows=[4], notice_rows=[5])
    folder = tmp_path / "curated"
    folder.mkdir()
    (folder / "report.json").write_text(json.dumps({"pdf_pages": 3, "pdf_sha256": case.document_id}))
    (folder / "chunks.jsonl").write_text(
        json.dumps(
            {
                "content_id": case.content_id,
                "text": html,
                "kind": "table",
                "occurrences": [{"sources": [{"pdf_page": 2}]}],
            }
        )
    )
    result = stage(tmp_path, [case])
    assert result["staging_only"]
    assert result["counts"] == {"table": 1, "notice": 1}
    table, notice = result["records"]
    assert table["rows"][0]["role"] == "header"
    assert table["rows"][1]["cells"][0] == {"column": 1, "row_span": 2, "column_span": 1, "text": "Kit"}
    assert table["rows"][2]["cells"] == [{"column": 2, "row_span": 1, "column_span": 1, "text": "002"}]
    assert notice["source"] == table["source"] == {"document_id": case.document_id, "pdf_page": 2}
    assert notice["text"] == "Notice: see source."
    assert "<table>" not in json.dumps(result)
    assert stage(tmp_path, [case]) == result
    with pytest.raises(ValueError, match="source reference"):
        stage(tmp_path, [case.model_copy(update={"pdf_page": 3})])


def test_unreviewed_rows_and_nonempty_spacers_prevent_staging():
    html = "<table><tr><td>Data</td></tr><tr><td>Not blank</td></tr></table>"
    with pytest.raises(ValueError, match="every source row exactly once"):
        project(html, review(html, [(1, 1, [])]))
    with pytest.raises(ValueError, match="spacer containing text"):
        project(html, review(html, [(1, 1, [])], spacer_rows=[2]))
    with pytest.raises(ValueError, match="content ID"):
        project(html.replace("Data", "Other"), review(html, [(1, 2, [])]))


def test_staging_rejects_cross_table_spans_and_unresolved_media():
    spanning = '<table><tr><td rowspan="2">A</td><td>B</td></tr><tr><td>C</td></tr></table>'
    with pytest.raises(ValueError, match="spans across"):
        project(spanning, review(spanning, [(1, 1, []), (2, 2, [])]))
    media = '<table><tr><td><img src="diagram.jpg"></td></tr></table>'
    with pytest.raises(ValueError, match="Media requires"):
        project(media, review(media, [(1, 1, [])]))
