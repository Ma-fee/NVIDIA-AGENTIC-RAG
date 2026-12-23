# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Application use case: archive local robotics library files and import curated tables.

The application layer depends only on the domain ports. PostgreSQL and S3
implementations are injected by the CLI/composition entrypoint.
"""

from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from pathlib import Path

from robotics_knowledge.domain.models import Block
from robotics_knowledge.domain.models import Chunk
from robotics_knowledge.domain.models import Document
from robotics_knowledge.domain.models import ImageAsset
from robotics_knowledge.domain.models import ImageGroup
from robotics_knowledge.domain.models import Section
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def safe_rel(path: Path) -> str:
    return path.as_posix().lstrip("/")


def artifact_type_for(name: str, rel: str) -> str:
    leaf = name.lower()
    if rel == "state.json":
        return "parse_state"
    if rel == "input.pdf":
        return "part_input_pdf"
    if rel == "result.zip":
        return "result_zip"
    if rel.startswith("output/images/"):
        return "image"
    if leaf == "full.md":
        return "full_markdown"
    if leaf == "layout.json":
        return "layout_json"
    if leaf.endswith("_content_list_v2.json"):
        return "content_list_v2_json"
    if leaf.endswith("_content_list.json"):
        return "content_list_json"
    if leaf.endswith("_model.json"):
        return "model_json"
    if leaf.endswith("_origin.pdf"):
        return "origin_pdf"
    if leaf == "layout_boxes.pdf":
        return "layout_boxes_pdf"
    if leaf == "full.docx":
        return "full_docx"
    if leaf == "full.html":
        return "full_html"
    if leaf == "full.tex":
        return "full_tex"
    return "parsed_other"


def curated_type(name: str) -> str:
    return "curated_" + name.replace(".", "_").replace("-", "_")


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


def upload_candidate(item, objects: ObjectStore):
    path = item["path"]
    key = item["object_key"]
    size = path.stat().st_size
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    skipped = objects.has_object_with_size(key, size)
    if not skipped:
        objects.upload_file(key, path, content_type)
    canonical_key = None
    content_sha256 = None
    if item["artifact_type"] == "image":
        content_sha256 = sha256_file(path)
        canonical_key = f"library/images/{content_sha256}{path.suffix.lower()}"
        if not objects.has_object_with_size(canonical_key, size):
            objects.upload_file(canonical_key, path, content_type)
    return {
        **item,
        "size_bytes": size,
        "skipped": skipped,
        "content_type": content_type,
        "canonical_key": canonical_key,
        "content_sha256": content_sha256,
    }


def to_document(doc: dict) -> Document:
    return Document(
        id=doc["id"],
        code=doc.get("code"),
        title=doc["title"],
        category=doc["category"],
        language=doc.get("language"),
        page_count=doc.get("page_count"),
        revision=doc.get("revision"),
        source_filename=doc["source_filename"],
        source_object_key=doc["source_object_key"],
        metadata=doc.get("metadata") or {},
        parse_status=doc.get("parse_status", "not_started"),
        curation_status=doc.get("curation_status", "not_curated"),
    )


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


def source_key_resolver(path_to_key, doc_id, aliases: dict[str, str] | None = None):
    known = set(path_to_key.values())
    aliases = aliases or {}

    def resolve(raw):
        if not raw:
            return None
        resolved = None
        if raw in path_to_key:
            resolved = path_to_key[raw]
        else:
            value = str(raw).replace("\\", "/")
            if "mineru_vlm_parts/" in value:
                tail = value.split("mineru_vlm_parts/", 1)[1]
                part, sep, rest = tail.partition("/")
                if sep:
                    candidate = f"documents/{doc_id}/parsed/{part}/{rest}"
                    if candidate in known:
                        resolved = candidate
            if resolved is None and "mineru_vlm/" in value:
                rest = value.split("mineru_vlm/", 1)[1]
                candidate = f"documents/{doc_id}/sample/mineru_vlm/{rest}"
                if candidate in known:
                    resolved = candidate
            if resolved is None:
                basename = value.rsplit("/", 1)[-1]
                matches = [k for k in known if k.startswith(f"documents/{doc_id}/") and k.endswith("/" + basename)]
                if len(matches) == 1:
                    resolved = matches[0]
        if resolved is None:
            return None
        return aliases.get(resolved, resolved)

    return resolve


def build_curation_records(doc_id: str, curated_dir: Path, resolve_source):
    sections = []
    nav_path = curated_dir / "navigation.json"
    navigation = json.loads(nav_path.read_text(encoding="utf-8")) if nav_path.exists() else []
    for ordinal, row in enumerate(navigation):
        sections.append(
            Section(
                section_id=row["id"],
                ordinal=ordinal,
                number=row.get("number"),
                title=row.get("title", ""),
                parent_id=row.get("parent_id"),
                pages=row.get("pages", []),
                subheadings=row.get("subheadings", []),
            )
        )
    chunks = []
    chunks_path = curated_dir / "chunks.jsonl"
    if chunks_path.exists():
        for row in read_jsonl(chunks_path):
            chunks.append(
                Chunk(
                    content_id=row["content_id"],
                    kind=row["kind"],
                    text=row["text"],
                    occurrences=row.get("occurrences", []),
                )
            )
    blocks = []
    blocks_path = curated_dir / "blocks.jsonl"
    if blocks_path.exists():
        for row in read_jsonl(blocks_path):
            blocks.append(
                Block(
                    block_id=row["block_id"],
                    block_type=row.get("type", "text"),
                    text=row["text"],
                    occurrences=row.get("occurrences", []),
                )
            )
    image_assets = []
    assets_path = curated_dir / "image_assets.jsonl"
    if assets_path.exists():
        for row in read_jsonl(assets_path):
            occs = []
            for occ in row.get("occurrences", []):
                occ = dict(occ)
                if "source" in occ:
                    occ["source_object_key"] = resolve_source(occ.pop("source"))
                occs.append(occ)
            raw_source = row.get("source")
            source_key = resolve_source(raw_source)
            if row.get("source") and source_key is None:
                raise ValueError(f"Cannot resolve image source for {doc_id}: {row.get('source')}")
            source_name = None
            if raw_source:
                source_name = str(raw_source).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
            content_sha256 = row.get("content_sha256")
            if not content_sha256 and source_key:
                match = re.match(r"^library/images/([0-9a-f]{64})[.]", source_key)
                if match:
                    content_sha256 = match.group(1)
            image_assets.append(
                ImageAsset(
                    asset_id=row["asset_id"],
                    size=row.get("size", []),
                    source_object_key=source_key,
                    occurrences=occs,
                    content_sha256=content_sha256,
                    source_name=source_name,
                )
            )
    image_groups = []
    groups_path = curated_dir / "image_groups.jsonl"
    if groups_path.exists():
        for row in read_jsonl(groups_path):
            occs = []
            for occ in row.get("occurrences", []):
                occ = dict(occ)
                if "source" in occ:
                    occ["source_object_key"] = resolve_source(occ.pop("source"))
                occs.append(occ)
            representative_key = resolve_source(row.get("representative"))
            if row.get("representative") and representative_key is None:
                raise ValueError(f"Cannot resolve group image for {doc_id}: {row.get('representative')}")
            image_groups.append(
                ImageGroup(
                    group_id=row["group_id"],
                    representative_object_key=representative_key,
                    member_asset_ids=row.get("member_asset_ids", []),
                    occurrences=occs,
                )
            )
    return sections, blocks, chunks, image_assets, image_groups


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
