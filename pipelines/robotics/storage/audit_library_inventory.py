#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only inventory comparison across curated reports, PostgreSQL and S3."""

from __future__ import annotations

import json
import sys
from collections import Counter
from typing import Any

import psycopg
from psycopg.rows import dict_row
from robotics_knowledge.infrastructure.config import Settings
from robotics_knowledge.infrastructure.s3 import S3ObjectStore

COUNT_KEYS = {
    "sections": "section_nodes",
    "blocks": "unique_exact_blocks",
    "chunks": "unique_exact_chunks",
    "image_assets": "exact_pixel_unique_assets",
    "image_groups": "visual_asset_groups",
}


def compare_inventory(
    documents: list[dict[str, Any]],
    counts: dict[str, dict[str, int]],
    reports: list[dict[str, Any]],
    object_keys: set[str],
    image_keys: set[str],
) -> dict[str, Any]:
    """Compare snapshots; no content hash or semantic correctness is inferred."""
    issues: list[dict[str, Any]] = []
    docs = {d["id"]: d for d in documents}
    report_counts = Counter(r["pdf_sha256"] for r in reports)
    report_by_id = {r["pdf_sha256"]: r for r in reports}

    def add(code: str, document_id: str | None = None, detail: Any = None) -> None:
        issues.append({"code": code, "document_id": document_id, "detail": detail})

    for document_id, count in report_counts.items():
        if count > 1:
            add("duplicate_report", document_id, count)
        if document_id not in docs:
            add("report_without_document", document_id)
    for doc in documents:
        doc_id = doc["id"]
        if doc["source_object_key"] not in object_keys:
            add("missing_source_object", doc_id)
        if doc["curation_status"] != "curated":
            continue
        report = report_by_id.get(doc_id)
        if not report:
            add("missing_curated_report", doc_id)
            continue
        if doc["page_count"] != report.get("pdf_pages"):
            add("page_count_mismatch", doc_id, {"database": doc["page_count"], "report": report.get("pdf_pages")})
        if doc["language"] != report.get("document_language"):
            add(
                "language_mismatch_review",
                doc_id,
                {"database": doc["language"], "report": report.get("document_language")},
            )
        for table, key in COUNT_KEYS.items():
            actual = counts.get(table, {}).get(doc_id, 0)
            expected = report.get("counts", {}).get(key, 0 if table == "image_groups" else None)
            if expected != actual:
                add("row_count_mismatch", doc_id, {"table": table, "database": actual, "report": expected})
        prefix = f"documents/{doc_id}/curated/"
        names = ["report.json", "navigation.json", "blocks.jsonl", "chunks.jsonl", "image_assets.jsonl", "cleaned.md"]
        if "visual_asset_groups" in report.get("counts", {}):
            names.append("image_groups.jsonl")
        for name in names:
            if prefix + name not in object_keys:
                add("missing_curated_object", doc_id, name)
    for key in sorted(image_keys - object_keys):
        add("missing_image_object", detail=key)
    canonical_keys = {key for key in object_keys if key.startswith("library/images/")}
    for key in sorted(canonical_keys - image_keys):
        add("unreferenced_canonical_image_review", detail=key)
    return {
        "scope": "inventory only; no object-content hashes, source fidelity or semantic accuracy",
        "database_documents": len(documents),
        "local_reports": len(reports),
        "s3_objects": len(object_keys),
        "database_image_keys": len(image_keys),
        "issue_counts": dict(sorted(Counter(i["code"] for i in issues).items())),
        "issues": issues,
    }


def main() -> int:
    try:
        settings = Settings.from_env()
        report_files = sorted((settings.data_root / "curator_trials").glob("*/report.json"))
        reports = [json.loads(path.read_text(encoding="utf-8")) for path in report_files]
        with psycopg.connect(
            settings.database_url, options="-c search_path=robotics,public", row_factory=dict_row
        ) as db:
            db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            documents = db.execute(
                "select id, source_object_key, page_count, language, curation_status from documents"
            ).fetchall()
            counts = {}
            for table in COUNT_KEYS:
                rows = db.execute(f"select document_id, count(*) as n from {table} group by document_id").fetchall()
                counts[table] = {row["document_id"]: row["n"] for row in rows}
            image_keys = {
                row["key"]
                for row in db.execute(
                    "select source_object_key as key from image_assets "
                    "union select representative_object_key as key from image_groups"
                )
                if row["key"]
            }
        store = S3ObjectStore(settings)
        pages = store.client.get_paginator("list_objects_v2").paginate(Bucket=store.bucket)
        object_keys = {item["Key"] for page in pages for item in page.get("Contents", [])}
        result = compare_inventory(documents, counts, reports, object_keys, image_keys)
    except (Exception, KeyboardInterrupt) as exc:
        # Do not print exception text: connection URLs and service errors can contain secrets.
        print(f"Inventory audit failed: {type(exc).__name__}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result["issues"] or not documents else 0


if __name__ == "__main__":
    raise SystemExit(main())
