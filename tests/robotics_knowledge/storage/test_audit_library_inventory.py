# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pipelines.robotics.storage.audit_library_inventory import COUNT_KEYS
from pipelines.robotics.storage.audit_library_inventory import compare_inventory


def inventory():
    document = {
        "id": "abc",
        "source_object_key": "documents/abc/source/document.pdf",
        "curation_status": "curated",
        "page_count": 2,
        "language": "en",
    }
    counts = {table: {"abc": 1} for table in COUNT_KEYS}
    report = {
        "pdf_sha256": "abc",
        "pdf_pages": 2,
        "document_language": "en",
        "counts": dict.fromkeys(COUNT_KEYS.values(), 1),
    }
    objects = {document["source_object_key"], "library/images/one.jpg"}
    objects.update(
        "documents/abc/curated/" + name
        for name in (
            "report.json",
            "navigation.json",
            "blocks.jsonl",
            "chunks.jsonl",
            "image_assets.jsonl",
            "image_groups.jsonl",
            "cleaned.md",
        )
    )
    return [document], counts, [report], objects, {"library/images/one.jpg"}


def test_consistent_inventory():
    assert compare_inventory(*inventory())["issues"] == []


def test_inventory_without_optional_image_groups():
    documents, counts, reports, objects, images = inventory()
    counts.pop("image_groups")
    reports[0]["counts"].pop("visual_asset_groups")
    objects.remove("documents/abc/curated/image_groups.jsonl")
    assert compare_inventory(documents, counts, reports, objects, images)["issues"] == []


def test_missing_and_orphaned_items_are_reviewed_without_mutation():
    documents, counts, reports, objects, images = inventory()
    reports[0]["document_language"] = "zh"
    counts["chunks"]["abc"] = 2
    objects.remove("documents/abc/curated/chunks.jsonl")
    objects.add("library/images/orphan.jpg")
    images.add("library/images/missing.jpg")
    before = set(objects)
    result = compare_inventory(documents, counts, reports, objects, images)
    assert set(result["issue_counts"]) == {
        "language_mismatch_review",
        "row_count_mismatch",
        "missing_curated_object",
        "missing_image_object",
        "unreferenced_canonical_image_review",
    }
    assert objects == before


def test_duplicate_and_missing_reports():
    documents, counts, reports, objects, images = inventory()
    reports.append(dict(reports[0]))
    assert compare_inventory(documents, counts, reports, objects, images)["issue_counts"]["duplicate_report"] == 1
    assert compare_inventory(documents, counts, [], objects, images)["issue_counts"]["missing_curated_report"] == 1
