# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read curated files into catalog records and resolve stored object references."""

from __future__ import annotations

import json
import re
from pathlib import Path

from robotics_knowledge.application.library_sync.local_files import read_jsonl
from robotics_knowledge.domain.models import Block
from robotics_knowledge.domain.models import Chunk
from robotics_knowledge.domain.models import Document
from robotics_knowledge.domain.models import ImageAsset
from robotics_knowledge.domain.models import ImageGroup
from robotics_knowledge.domain.models import Section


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
