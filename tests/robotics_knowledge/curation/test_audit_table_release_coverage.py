# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from hashlib import sha256

import pytest

pytest.importorskip("pypdf")
pytest.importorskip("pandas")
pytest.importorskip("bs4")
pytest.importorskip("lxml")

from pypdf import PdfWriter  # noqa: E402

from pipelines.robotics.curation.audit_table_release_coverage import MissingRegionReview  # noqa: E402
from pipelines.robotics.curation.audit_table_release_coverage import audit  # noqa: E402
from pipelines.robotics.curation.stage_table_projection import ReviewCase  # noqa: E402
from pipelines.robotics.curation.stage_table_projection import ReviewGroup  # noqa: E402

_BOX = [12, 50, 350, 180]
_PART = "pages_0001_0002"
_HTML = "<table><tr><td>fixture-body</td></tr></table>"


@pytest.fixture
def local_corpus(tmp_path):
    name = "manual.pdf"
    pdf = tmp_path / "pdf_originals" / "organized" / "manual" / name
    pdf.parent.mkdir(parents=True)
    writer = PdfWriter()
    for _ in range(2):
        writer.add_blank_page(400, 400)
    writer.write(pdf)
    doc = sha256(pdf.read_bytes()).hexdigest()
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "document_index.json").write_text(
        json.dumps([{"sha256": doc, "pages": 2, "pdf_path": "acquisition/" + name}]), encoding="utf-8"
    )
    part = tmp_path / "parsed" / "organized" / "manual" / "manual" / "mineru_vlm_parts" / _PART
    output = part / "output"
    output.mkdir(parents=True)
    (part / "state.json").write_text(
        json.dumps({"status": "complete", "source_sha256": doc, "page_start": 1, "page_end": 2}), encoding="utf-8"
    )
    content_list = output / "manual_content_list.json"
    content_list.write_text(
        json.dumps([{"type": "table", "page_idx": 0, "bbox": _BOX, "table_body": _HTML}]), encoding="utf-8"
    )
    curated = tmp_path / "curator_trials" / "sample"
    curated.mkdir(parents=True)
    (curated / "report.json").write_text(
        json.dumps(
            {"pdf_sha256": doc, "pdf_pages": 2, "document_language": "en", "counts": {"unique_exact_chunks": 1}}
        ),
        encoding="utf-8",
    )
    cid = "c:" + sha256(("table\0" + _HTML).encode()).hexdigest()[:20]
    chunks = curated / "chunks.jsonl"
    chunks.write_text(
        json.dumps(
            {
                "content_id": cid,
                "kind": "table",
                "text": _HTML,
                "occurrences": [{"sources": [{"pdf_page": 1, "part": _PART, "element_index": 0, "bbox": _BOX}]}],
            }
        ),
        encoding="utf-8",
    )
    case = ReviewCase(
        document_id=doc, content_id=cid, pdf_page=1, tables=[ReviewGroup(first_row=1, last_row=1, header_rows=[1])]
    )
    return tmp_path, pdf, content_list, chunks, case


def test_complete_detected_table_coverage_includes_pages_without_tables(local_corpus):
    root, _, _, _, case = local_corpus
    result = audit(root, [case])
    assert result["dispositions"] == {"accepted_review": 1}
    assert result["documents_complete_for_detected_tables"] == 1
    assert result["documents"][0]["pdf_pages"] == 2
    assert "fixture-body" not in json.dumps(result)
    assert str(root) not in json.dumps(result)
    assert audit(root, [])["dispositions"] == {"unreviewed": 1}
    deferred = case.model_copy(update={"defer": "missing_source_structure"})
    assert audit(root, [deferred])["dispositions"] == {"pending_review": 1}


def test_empty_raw_table_body_and_unreviewed_page_block_coverage(local_corpus):
    root, _, raw, _, case = local_corpus
    elements = json.loads(raw.read_bytes())
    elements += [
        {"type": "table", "page_idx": 1, "bbox": _BOX},
        {"type": "table", "page_idx": 1, "bbox": _BOX, "table_body": _HTML},
    ]
    raw.write_text(json.dumps(elements), encoding="utf-8")
    result = audit(root, [case])
    assert result["documents_complete_for_detected_tables"] == 0
    assert result["dispositions"] == {"accepted_review": 1, "missing_curated_source": 2}
    assert result["missing_curated_regions_with_body"] == 1
    assert [r["has_table_body"] for r in result["documents"][0]["missing_curated_regions"]] == [False, True]


@pytest.fixture
def gap_review(local_corpus):
    _, _, raw, _, case = local_corpus
    elements = json.loads(raw.read_bytes())
    elements.append({"type": "table", "page_idx": 1, "bbox": _BOX})
    raw.write_text(json.dumps(elements), encoding="utf-8")
    return MissingRegionReview(
        document_id=case.document_id,
        pdf_page=2,
        part=_PART,
        element_index=1,
        bbox=tuple(_BOX),
        has_table_body=False,
        source_layout="heading_only",
    )


def test_pdf_layout_review_never_clears_a_missing_region(local_corpus, gap_review):
    root, _, _, _, case = local_corpus
    baseline = audit(root, [case])
    result = audit(root, [case], gap_reviews=(gap_review,))
    assert baseline["missing_region_pdf_review"] == {"reviewed": 0, "not_reviewed": 1, "source_layouts": {}}
    assert result["missing_region_pdf_review"] == {
        "reviewed": 1,
        "not_reviewed": 0,
        "source_layouts": {"heading_only": 1},
    }
    assert result["documents"][0]["missing_curated_regions"][0]["pdf_source_layout"] == "heading_only"
    assert result["documents_complete_for_detected_tables"] == 0
    assert result["dispositions"] == baseline["dispositions"]


@pytest.mark.parametrize("update", [{"bbox": (13, 50, 350, 180)}, {"has_table_body": True}, {"pdf_page": 1}])
def test_stale_pdf_gap_review_is_rejected(local_corpus, gap_review, update):
    root, _, _, _, case = local_corpus
    with pytest.raises(ValueError, match="Missing-region|missing-region"):
        audit(root, [case], gap_reviews=(gap_review.model_copy(update=update),))


def test_duplicate_pdf_gap_review_is_rejected(local_corpus, gap_review):
    root, _, _, _, case = local_corpus
    with pytest.raises(ValueError, match="Duplicate missing-region review"):
        audit(root, [case], gap_reviews=(gap_review, gap_review))


def test_pdf_gap_review_cannot_annotate_an_existing_curated_occurrence(local_corpus, gap_review):
    root, _, _, _, case = local_corpus
    with pytest.raises(ValueError, match="does not match the verified inventory"):
        audit(root, [case], gap_reviews=(gap_review.model_copy(update={"pdf_page": 1, "element_index": 0}),))


def test_same_content_on_same_page_needs_occurrence_level_evidence(local_corpus):
    root, _, raw, chunks, case = local_corpus
    elements = json.loads(raw.read_bytes())
    raw.write_text(json.dumps(elements * 2), encoding="utf-8")
    c = json.loads(chunks.read_bytes())
    sources = c["occurrences"][0]["sources"]
    sources.append({**sources[0], "element_index": 1})
    chunks.write_text(json.dumps(c), encoding="utf-8")
    assert audit(root, [])["dispositions"] == {"ambiguous_review_key": 2}
    covered = audit(root, [case])
    assert covered["pending_review_cases"] == 1
    assert covered["dispositions"] == {"pending_review": 2}
    assert covered["documents_complete_for_detected_tables"] == 0


def test_bbox_drift_does_not_count_the_case_as_covered(local_corpus):
    root, _, raw, _, case = local_corpus
    elements = json.loads(raw.read_bytes())
    elements[0]["bbox"] = [13, 50, 350, 180]
    raw.write_text(json.dumps(elements), encoding="utf-8")
    result = audit(root, [case])
    assert result["curated_regions_without_raw_match"] == result["review_cases_without_raw_match"] == 1
    assert result["documents_complete_for_detected_tables"] == 0


@pytest.mark.parametrize("drift", ["pdf", "part"])
def test_source_identity_or_missing_part_fails_even_with_reviewed_tables(local_corpus, drift):
    root, pdf, raw, case_chunks, case = local_corpus
    if drift == "pdf":
        with pdf.open("ab") as stream:
            stream.write(b"\n% hash changed")
    else:
        raw.unlink()
    result = audit(root, [case])
    assert result["document_inventory_errors"] == 1
    assert result["documents_complete_for_detected_tables"] == 0
    assert case_chunks.is_file()
