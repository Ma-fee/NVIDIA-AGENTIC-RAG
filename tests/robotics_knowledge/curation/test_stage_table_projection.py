# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from hashlib import sha256

import pytest

pytest.importorskip("pandas")
pytest.importorskip("bs4")
pytest.importorskip("lxml")

from PIL import Image  # noqa: E402

from pipelines.robotics.curation.image_identity import pixel_digest  # noqa: E402
from pipelines.robotics.curation.stage_table_projection import ReviewCase  # noqa: E402
from pipelines.robotics.curation.stage_table_projection import ReviewGroup  # noqa: E402
from pipelines.robotics.curation.stage_table_projection import RowRange  # noqa: E402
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
    case = review(html, [(1, 3, [1])], spacer_rows=[4], notices=[RowRange(first_row=5, last_row=5)])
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
    assert table["rows"][1]["cells"][0] == {"column": 1, "row_span": 2, "column_span": 1, "text": "Kit", "images": []}
    assert table["rows"][2]["cells"] == [{"column": 2, "row_span": 1, "column_span": 1, "text": "002", "images": []}]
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


def test_mixed_rows_preserve_images_prose_and_notice_order():
    html = (
        '<table><tr><td colspan="2">警告<img src="icon.png" alt="symbol">紧急</td></tr>'
        '<tr><td colspan="2">See the source.<br>Use <b>00</b>1.</td></tr>'
        "<tr><td>Context</td><td>Body</td></tr>"
        '<tr><td colspan="2"><img src="left.png">图 1<img src="right.png">图 2</td></tr></table>'
    )
    icon, left, right = ("img:" + digit * 20 for digit in "123")
    candidates = {"icon.png": {icon}, "left.png": {left}, "right.png": {right}}
    case = review(
        html,
        [(4, 4, [])],
        notices=[RowRange(first_row=1, last_row=2)],
        prose_rows=[3],
        image_asset_ids=[icon, left, right],
    )
    notice, prose, table = project(html, case, candidates)
    assert notice.kind == "notice"
    assert notice.text == "警告 紧急\nSee the source.\nUse 001."
    assert notice.images[0].model_dump() == {"asset_id": icon, "offset": 2, "alt": "symbol"}
    assert prose.kind == "prose" and prose.text == "Context\nBody"
    cell = table.rows[0].cells[0]
    assert cell.text == "图 1 图 2"
    assert [(ref.asset_id, ref.offset) for ref in cell.images] == [(left, 0), (right, 3)]
    with pytest.raises(ValueError, match="reviewed asset IDs"):
        project(html, case.model_copy(update={"image_asset_ids": [icon, right, left]}), candidates)
    with pytest.raises(ValueError, match="matching asset"):
        project(html, case, {**candidates, "icon.png": {icon, right}})


def test_media_only_spacer_is_not_discarded():
    asset_id = "img:" + "1" * 20
    html = '<table><tr><td>data</td></tr><tr><td><img src="icon.png"></td></tr></table>'
    case = review(html, [(1, 1, [])], spacer_rows=[2], image_asset_ids=[asset_id])
    with pytest.raises(ValueError, match="spacer containing text or images"):
        project(html, case, {"icon.png": {asset_id}})


def test_staging_matches_exact_occurrence_and_pixel_identity(tmp_path):
    html = '<table><tr><td><img src="images/diagram.png"></td></tr></table>'
    part = "pages_0001_0003"
    path = tmp_path / part / "output" / "images" / "diagram.png"
    path.parent.mkdir(parents=True)
    rgb = Image.new("RGB", (4, 4), "red")
    rgb.save(path)
    asset_id = "img:" + pixel_digest(rgb)[:20]
    case = review(html, [(1, 1, [])], image_asset_ids=[asset_id])
    location = {"pdf_page": 2, "part": part, "element_index": 4}
    folder = tmp_path / "curated"
    folder.mkdir()
    (folder / "report.json").write_text(json.dumps({"pdf_pages": 3, "pdf_sha256": case.document_id}))
    chunks = folder / "chunks.jsonl"
    chunk = {"content_id": case.content_id, "text": html, "kind": "table", "occurrences": [{"sources": [location]}]}
    chunks.write_text(json.dumps(chunk))
    assets = folder / "image_assets.jsonl"

    def write_occurrence(**overrides):
        occurrence = {**location, "source": str(path), **overrides}
        assets.write_text(json.dumps({"asset_id": asset_id, "occurrences": [occurrence]}))

    write_occurrence(pdf_page=3)
    missing = stage(tmp_path, [case])
    assert missing["records"] == []
    assert missing["pending_reviews"][0]["reason"] == "image_unresolved"
    write_occurrence()
    result = stage(tmp_path, [case])
    assert result["pending_reviews"] == []
    assert result["records"][0]["rows"][0]["cells"][0]["images"][0]["asset_id"] == asset_id
    assert "diagram.png" not in json.dumps(result)
    Image.new("RGB", (4, 4), "blue").save(path)
    assert stage(tmp_path, [case]) == missing
    chunk["occurrences"].append({"sources": [{**location, "element_index": 5}]})
    chunks.write_text(json.dumps(chunk))
    assert stage(tmp_path, [case])["pending_reviews"][0]["reason"] == "ambiguous_occurrence"
