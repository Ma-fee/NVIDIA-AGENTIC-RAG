# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Orchestrate archival and catalog updates for the local robotics library."""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from pathlib import Path

from robotics_knowledge.application.library_sync.curation_records import build_curation_records
from robotics_knowledge.application.library_sync.curation_records import source_key_resolver
from robotics_knowledge.application.library_sync.curation_records import to_document
from robotics_knowledge.application.library_sync.discovery import compute_parse_status
from robotics_knowledge.application.library_sync.discovery import discover_candidates
from robotics_knowledge.application.library_sync.discovery import discover_documents
from robotics_knowledge.application.library_sync.object_uploads import upload_candidate
from robotics_knowledge.domain.ports import LibraryCatalog
from robotics_knowledge.domain.ports import ObjectStore

LOG = logging.getLogger("robotics_knowledge.sync")
EXCLUDED_ARTIFACT_TYPES = {
    "result_zip",
    "full_html",
    "full_docx",
    "full_tex",
    "model_json",
    "layout_json",
    "content_list_v2_json",
    "part_input_pdf",
}


def sync_library(
    root: Path,
    document_id: str | None = None,
    catalog: LibraryCatalog | None = None,
    objects: ObjectStore | None = None,
    dry_run: bool = False,
    workers: int = 8,
    limit: int = 0,
) -> dict:
    root = root.resolve()
    docs, by_folder = discover_documents(root)
    if document_id and document_id not in docs:
        raise ValueError("--document-id does not match a source PDF")
    candidates, path_to_key, parts_by_doc, sample_docs = discover_candidates(root, docs, by_folder)
    curated = []
    files = []
    for item in candidates:
        if "__curation__" in item:
            entry = item["__curation__"]
            if document_id and entry["document_id"] != document_id:
                continue
            curated_dir = None
            curated_root = root / "curator_trials"
            if curated_root.exists():
                for candidate in sorted(curated_root.iterdir()):
                    if not candidate.is_dir() or not (candidate / "report.json").exists():
                        continue
                    try:
                        if (
                            json.loads((candidate / "report.json").read_text(encoding="utf-8")).get("pdf_sha256")
                            == entry["document_id"]
                        ):
                            curated_dir = candidate
                            break
                    except (OSError, ValueError):
                        continue
            if curated_dir:
                curated.append({"document_id": entry["document_id"], "curated_dir": curated_dir})
        elif item["artifact_type"] not in EXCLUDED_ARTIFACT_TYPES:
            if document_id and item["document_id"] != document_id:
                continue
            files.append(item)
    if limit:
        files = files[:limit]
    docs_scope = {document_id: docs[document_id]} if document_id else docs
    parts_scope = {document_id: parts_by_doc.get(document_id, [])} if document_id else parts_by_doc
    LOG.info(
        "discovered %d documents, %d file artifacts, %d curated documents",
        len(docs_scope),
        len(files),
        len(curated),
    )
    if dry_run:
        by_type = {}
        total = 0
        for item in files:
            by_type[item["artifact_type"]] = by_type.get(item["artifact_type"], 0) + 1
            total += item["path"].stat().st_size
        return {
            "documents": len(docs_scope),
            "files": len(files),
            "bytes": total,
            "by_type": by_type,
            "curated": len(curated),
        }

    if catalog is None or objects is None:
        raise ValueError("catalog and objects are required when not in dry-run mode")
    catalog.apply_migrations()
    for doc in docs_scope.values():
        catalog.upsert_document(to_document(doc))
    LOG.info("upserted %d documents", len(docs_scope))

    objects.ensure_bucket()
    uploaded = skipped = 0
    total_bytes = 0
    start = time.monotonic()
    aliases: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(upload_candidate, item, objects) for item in files]
        for idx, future in enumerate(as_completed(futures), 1):
            row = future.result()
            if row["skipped"]:
                skipped += 1
            else:
                uploaded += 1
            if row.get("canonical_key"):
                aliases[row["object_key"]] = row["canonical_key"]
            total_bytes += row["size_bytes"]
            if idx % 1000 == 0:
                LOG.info("files %d/%d bytes=%d elapsed=%.1fs", idx, len(files), total_bytes, time.monotonic() - start)
    LOG.info("object sync complete uploaded=%d skipped=%d", uploaded, skipped)

    for doc in docs_scope.values():
        status = compute_parse_status(doc, parts_scope.get(doc["id"], []), sample_docs)
        catalog.update_parse_status(doc["id"], status)
    for entry in curated:
        doc_id = entry["document_id"]
        resolve_source = source_key_resolver(path_to_key, doc_id, aliases)
        records = build_curation_records(doc_id, entry["curated_dir"], resolve_source)
        catalog.replace_curation(doc_id, *records)
    stats = {
        "documents": len(docs_scope),
        "files": len(files),
        "uploaded": uploaded,
        "skipped": skipped,
        "bytes": total_bytes,
        "curated": len(curated),
    }
    LOG.info("sync complete: %s", json.dumps(stats))
    return stats
