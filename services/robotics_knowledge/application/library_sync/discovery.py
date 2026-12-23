# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Discover local library artifacts and derive parse status."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from robotics_knowledge.application.library_sync.local_files import sha256_file
from robotics_knowledge.domain.artifacts import artifact_type_for
from robotics_knowledge.domain.artifacts import curated_type

LOG = logging.getLogger("robotics_knowledge.sync")


def discover_documents(root: Path):
    metadata_path = root / "metadata" / "document_index.json"
    metadata = []
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    by_sha = {row.get("sha256"): row for row in metadata if row.get("sha256")}
    by_folder = {}
    docs = {}
    for pdf in sorted((root / "pdf_originals").rglob("*.pdf")):
        rel = pdf.relative_to(root / "pdf_originals")
        sha = sha256_file(pdf)
        meta = by_sha.get(sha, {})
        category = rel.parts[0] if len(rel.parts) > 1 else ""
        category = re.sub(r"^\d+_", "", category)
        doc = {
            "id": sha,
            "code": meta.get("document_id") or rel.stem.split("__", 1)[0],
            "title": meta.get("title") or pdf.stem,
            "category": category,
            "language": meta.get("language"),
            "page_count": meta.get("pages"),
            "revision": meta.get("revision"),
            "source_filename": pdf.name,
            "source_object_key": f"documents/{sha}/source/{pdf.name}",
            "metadata": {
                "source_url": meta.get("source_url"),
                "latest_url": meta.get("latest_url"),
                "download_url": meta.get("download_url"),
                "published_date": meta.get("published_date"),
                "downloaded_at": meta.get("downloaded_at"),
                "verified_at": meta.get("verified_at"),
                **{key: meta[key] for key in ("requested_document_id", "requested_language") if key in meta},
                "models": meta.get("models") or "",
                "robotware": meta.get("robotware") or "",
            },
            "local_pdf": pdf,
        }
        docs[sha] = doc
        by_folder[str(rel.parent)] = sha
        if doc["code"]:
            by_folder[f"code:{doc['code']}"] = sha
        if pdf.stem:
            by_folder[f"stem:{pdf.stem}"] = sha
    return docs, by_folder


def resolve_doc_from_path(path_parts, by_folder, docs):
    for i in range(len(path_parts)):
        key = str(Path(*path_parts[i:]))
        if key in by_folder:
            return by_folder[key]
    for part in path_parts:
        if f"code:{part.split('__', 1)[0]}" in by_folder:
            return by_folder[f"code:{part.split('__', 1)[0]}"]
        if f"stem:{part}" in by_folder:
            return by_folder[f"stem:{part}"]
    return None


def discover_candidates(root: Path, docs, by_folder):
    candidates = []
    path_to_key = {}
    sample_docs = set()
    parts_by_doc = {}

    for pdf in docs.values():
        candidates.append(
            {
                "document_id": pdf["id"],
                "part_label": None,
                "artifact_type": "original_pdf",
                "logical_path": pdf["source_filename"],
                "object_key": pdf["source_object_key"],
                "path": pdf["local_pdf"],
            }
        )

    parsed_root = root / "parsed"
    if parsed_root.exists():
        for parts_root in sorted(parsed_root.rglob("mineru_vlm_parts")):
            parts_parts = parts_root.relative_to(parsed_root).parts
            doc_id = None
            part_dirs = sorted(p for p in parts_root.iterdir() if p.is_dir())
            for part_dir in part_dirs:
                state_file = part_dir / "state.json"
                if state_file.exists():
                    try:
                        state = json.loads(state_file.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    candidate = state.get("source_sha256")
                    if candidate in docs:
                        doc_id = candidate
                        break
            if doc_id is None:
                doc_id = resolve_doc_from_path(parts_parts[:-1], by_folder, docs)
            if doc_id is None:
                LOG.warning("Cannot map parsed parts directory to a document: %s", parts_root)
                continue
            for part_dir in part_dirs:
                label = part_dir.name
                state_file = part_dir / "state.json"
                if state_file.exists():
                    try:
                        state = json.loads(state_file.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        state = {}
                    parts_by_doc.setdefault(doc_id, []).append(
                        {
                            "part_label": label,
                            "page_start": state.get("page_start"),
                            "page_end": state.get("page_end"),
                            "status": state.get("status", "unknown"),
                            "batch_id": state.get("batch_id"),
                            "source_sha256": state.get("source_sha256"),
                            "boxes_generated": state.get("boxes_generated"),
                            "state": state,
                        }
                    )
                for file_path in sorted(p for p in part_dir.rglob("*") if p.is_file()):
                    rel = file_path.relative_to(part_dir).as_posix()
                    if rel.startswith("output/images/"):
                        key = f"documents/{doc_id}/parsed/{label}/{rel}"
                    else:
                        key = f"documents/{doc_id}/parsed/{label}/{rel}"
                    path_to_key[str(file_path)] = key
                    path_to_key[str(file_path.resolve())] = key
                    candidates.append(
                        {
                            "document_id": doc_id,
                            "part_label": label,
                            "artifact_type": artifact_type_for(file_path.name, rel),
                            "logical_path": rel,
                            "object_key": key,
                            "path": file_path,
                        }
                    )

        for sample_root in sorted(parsed_root.rglob("mineru_vlm")):
            if "mineru_vlm_parts" in sample_root.parts:
                continue
            sample_parts = sample_root.relative_to(parsed_root).parts
            doc_id = resolve_doc_from_path(sample_parts[:-1], by_folder, docs)
            if doc_id is None:
                LOG.warning("Cannot map sample directory to a document: %s", sample_root)
                continue
            sample_docs.add(doc_id)
            for file_path in sorted(p for p in sample_root.rglob("*") if p.is_file()):
                rel = file_path.relative_to(sample_root).as_posix()
                key = f"documents/{doc_id}/sample/mineru_vlm/{rel}"
                path_to_key[str(file_path)] = key
                path_to_key[str(file_path.resolve())] = key
                candidates.append(
                    {
                        "document_id": doc_id,
                        "part_label": "sample",
                        "artifact_type": artifact_type_for(file_path.name, rel),
                        "logical_path": rel,
                        "object_key": key,
                        "path": file_path,
                    }
                )

    curated_root = root / "curator_trials"
    if curated_root.exists():
        for curated in sorted(p for p in curated_root.iterdir() if p.is_dir()):
            report_file = curated / "report.json"
            doc_id = None
            report = {}
            if report_file.exists():
                try:
                    report = json.loads(report_file.read_text(encoding="utf-8"))
                    if report.get("pdf_sha256") in docs:
                        doc_id = report["pdf_sha256"]
                except (OSError, ValueError):
                    pass
            if doc_id is None:
                LOG.warning("Cannot map curated directory to a document: %s", curated)
                continue
            for file_path in sorted(p for p in curated.rglob("*") if p.is_file()):
                rel = file_path.relative_to(curated).as_posix()
                candidates.append(
                    {
                        "document_id": doc_id,
                        "part_label": None,
                        "artifact_type": curated_type(file_path.name),
                        "logical_path": rel,
                        "object_key": f"documents/{doc_id}/curated/{rel}",
                        "path": file_path,
                    }
                )
                if file_path.name == "report.json":
                    pass
            yield_doc_curation = {"document_id": doc_id, "report": report}
            candidates.append({"__curation__": yield_doc_curation})

    meta_root = root / "metadata"
    if meta_root.exists():
        for file_path in sorted(p for p in meta_root.rglob("*") if p.is_file()):
            rel = file_path.relative_to(meta_root).as_posix()
            candidates.append(
                {
                    "document_id": None,
                    "part_label": None,
                    "artifact_type": "library_metadata",
                    "logical_path": f"metadata/{rel}",
                    "object_key": f"library/metadata/{rel}",
                    "path": file_path,
                }
            )

    return candidates, path_to_key, parts_by_doc, sample_docs


def compute_parse_status(doc: dict, parts, sample_docs) -> str:
    if parts:
        by_range = sorted((p["page_start"], p["page_end"], p["status"]) for p in parts if p["page_start"])
        total = doc.get("page_count") or 0
        complete = bool(by_range) and all(s == "complete" for _, _, s in by_range)
        if total and by_range:
            covered = 0
            for start, end, _ in by_range:
                if start == covered + 1:
                    covered = end
            complete = complete and covered >= total
        if complete:
            return "complete"
        return "submitted" if all(s == "submitted" for _, _, s in by_range) else "partial"
    if doc["id"] in sample_docs:
        return "complete"
    return "not_started"
