# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from pipelines.robotics.curation.audit_curated_quality import audit_document
from pipelines.robotics.curation.audit_curated_quality import audit_root


def make_document(root: Path, name: str = "document") -> Path:
    doc = root / name
    doc.mkdir()
    report = {
        "pdf_sha256": "a" * 64,
        "pdf_pages": 2,
        "document_language": "en",
        "counts": {
            "section_nodes": 1,
            "unique_exact_blocks": 1,
            "unique_exact_chunks": 1,
            "exact_pixel_unique_assets": 1,
            "visual_asset_groups": 1,
        },
    }
    (doc / "report.json").write_text(json.dumps(report))
    (doc / "navigation.json").write_text(
        json.dumps([{"id": "front", "title": "Front", "parent_id": None, "pages": [1]}])
    )
    files = {
        "blocks.jsonl": {
            "block_id": "b",
            "type": "text",
            "text": "a",
            "occurrences": [{"section_id": "front", "source": {"pdf_page": 1}}],
        },
        "chunks.jsonl": {
            "content_id": "c",
            "kind": "text",
            "text": "a",
            "occurrences": [{"section_id": "front", "sources": [{"pdf_page": 1}]}],
        },
        "image_assets.jsonl": {
            "asset_id": "i",
            "size": [1, 2],
            "source": "image.jpg",
            "occurrences": [{"section_id": "front", "pdf_page": 1}],
        },
        "image_groups.jsonl": {
            "group_id": "g",
            "representative": "image.jpg",
            "member_asset_ids": ["i"],
            "occurrences": [{"section_id": "front", "pdf_page": 1}],
        },
    }
    for filename, row in files.items():
        (doc / filename).write_text(json.dumps(row) + "\n")
    return doc


def test_valid_document_and_duplicate_document_ids(tmp_path):
    doc = make_document(tmp_path)
    assert audit_document(doc)["issues"] == []
    make_document(tmp_path, "other")
    result = audit_root(tmp_path)
    assert result["documents_checked"] == 2
    assert result["duplicate_document_ids"] == ["a" * 64]


def test_exact_images_do_not_require_groups(tmp_path):
    doc = make_document(tmp_path)
    path = doc / "report.json"
    report = json.loads(path.read_bytes())
    report["counts"].pop("visual_asset_groups")
    path.write_text(json.dumps(report))
    (doc / "image_groups.jsonl").unlink()
    assert audit_document(doc)["issues"] == []


def test_cycle_missing_sources_and_out_of_range_pages(tmp_path):
    doc = make_document(tmp_path)
    (doc / "navigation.json").write_text(
        json.dumps([{"id": "front", "title": "Front", "parent_id": "front", "pages": [3, 1]}])
    )
    chunk = {"content_id": "c", "kind": "text", "text": "a", "occurrences": [{"section_id": "missing", "sources": []}]}
    (doc / "chunks.jsonl").write_text(json.dumps(chunk))
    codes = {x["code"] for x in audit_document(doc)["issues"]}
    assert {
        "parent_cycle",
        "section_pages_unsorted",
        "page_out_of_range",
        "missing_occurrence_section",
        "missing_chunk_sources",
    } <= codes


def test_missing_malformed_and_missing_report_are_reported(tmp_path):
    doc = make_document(tmp_path)
    (doc / "image_assets.jsonl").unlink()
    (doc / "blocks.jsonl").write_text("{bad json\n")
    codes = {x["code"] for x in audit_document(doc)["issues"]}
    assert {"unreadable_artifact", "count_mismatch", "missing_group_member"} <= codes
    (doc / "report.json").unlink()
    result = audit_root(tmp_path)
    assert result["documents_checked"] == 1
    assert result["issue_counts"]["invalid_report"] == 1
