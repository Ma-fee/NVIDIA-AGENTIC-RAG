# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("pdfplumber")

from pipelines.robotics.retrieval.audit_table_source_layout import _check_mineru  # noqa: E402
from pipelines.robotics.retrieval.audit_table_source_layout import detected_grids  # noqa: E402
from pipelines.robotics.retrieval.audit_table_source_layout import pdf_bbox  # noqa: E402


def test_top_origin_coordinates_with_pdf_offset():
    assert pdf_bbox([250, 500, 750, 1000], (10, 20, 210, 420)) == (60, 220, 160, 420)
    with pytest.raises(ValueError, match="bounding box"):
        pdf_bbox([250, 500, 1001, 1000], (10, 20, 210, 420))


def test_detected_grids_keep_containment_and_ignore_other_regions():
    boxes = [(0, 0, 100, 50), (10, 10, 20, 20), (0, 60, 100, 100), (0, 150, 100, 200)]
    tables = [SimpleNamespace(bbox=box, rows=[None], columns=[None, None]) for box in boxes]
    result = detected_grids(tables, (0, 0, 100, 100))
    assert [entry["contained_by_another_grid"] for entry in result] == [False, True, False]


def test_missing_v2_does_not_invalidate_verified_v1_provenance(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    state = {"source_sha256": "document", "status": "complete", "page_start": 10, "page_end": 11}
    (tmp_path / "state.json").write_text(json.dumps(state))
    source = {"pdf_page": 10, "element_index": 0, "bbox": [0, 0, 100, 100]}
    element = {"type": "table", "page_idx": 0, "bbox": source["bbox"]}
    (output / "test_content_list.json").write_text(json.dumps([element]))
    assert _check_mineru(tmp_path, source, "document") is None
    (output / "test_content_list_v2.json").write_text(json.dumps([[element]]))
    assert _check_mineru(tmp_path, source, "document") == ["table"]
    with pytest.raises(ValueError, match="source reference"):
        _check_mineru(tmp_path, {**source, "bbox": [0, 0, 101, 100]}, "document")
