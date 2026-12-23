# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Assemble cited search results from rows and document metadata, without I/O."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import unquote

from robotics_knowledge.domain.index_identity import SEARCHABLE_CHUNK_KINDS
from robotics_knowledge.domain.index_identity import index_item_id
from robotics_knowledge.domain.models import Chunk
from robotics_knowledge.domain.models import Document
from robotics_knowledge.domain.models import ImageAsset
from robotics_knowledge.domain.provenance import extract_pages
from robotics_knowledge.domain.provenance import extract_section_ids
from robotics_knowledge.domain.text import table_evidence_layout

_IMAGE_REF_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)|<img[^>]+src=[\"']([^\"']+)[\"']", re.IGNORECASE)
_MD_IMAGE_RE = re.compile(r"(!\[[^\]]*\]\()([^)]+)(\))")
_HTML_IMAGE_RE = re.compile(r"(<img\b[^>]*?\bsrc=([\"']))([^\"']+)(\2)", re.IGNORECASE)


def image_ref_basenames(text: str) -> list[str]:
    """Extract unique image basenames referenced by Markdown or HTML image tags."""
    names: list[str] = []
    for match in _IMAGE_REF_RE.finditer(text):
        raw = (match.group(1) or match.group(2) or "").strip().strip("<>")
        if not raw:
            continue
        path = unquote(raw.split("?", 1)[0].split("#", 1)[0]).rstrip("/")
        name = path.rsplit("/", 1)[-1]
        if name and name not in names:
            names.append(name)
    return names


@dataclass(frozen=True)
class DocumentRelations:
    chunks: list[Chunk]
    image_by_filename: dict[str, ImageAsset]
    image_by_key: dict[str, ImageAsset]
    chunks_by_asset: dict[str, list[Chunk]]

    @classmethod
    def build(cls, chunks: list[Chunk], images: list[ImageAsset]) -> DocumentRelations:
        chunks = [chunk for chunk in chunks if chunk.kind in SEARCHABLE_CHUNK_KINDS]
        image_by_filename: dict[str, ImageAsset] = {}
        image_by_key: dict[str, ImageAsset] = {}
        for asset in images:
            name = unquote(PurePosixPath(asset.source_object_key).name)
            image_by_filename.setdefault(name, asset)
            if asset.source_name:
                image_by_filename.setdefault(unquote(asset.source_name), asset)
            image_by_key[asset.source_object_key] = asset
        chunks_by_asset: dict[str, list[Chunk]] = {}
        seen_chunk_ids: dict[str, set[str]] = {}
        for chunk in chunks:
            for name in image_ref_basenames(chunk.text):
                asset = image_by_filename.get(name)
                if not asset:
                    continue
                bucket = chunks_by_asset.setdefault(asset.asset_id, [])
                seen = seen_chunk_ids.setdefault(asset.asset_id, set())
                chunk_key = f"{chunk.kind}:{chunk.content_id}"
                if chunk_key not in seen:
                    seen.add(chunk_key)
                    bucket.append(chunk)
        return cls(chunks, image_by_filename, image_by_key, chunks_by_asset)


def table_payload(text: str, matched_rows: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    row_count, requires_html_context, headers = table_evidence_layout(text)
    if not row_count and not requires_html_context:
        return None
    return {
        "row_count": row_count,
        "headers": headers,
        "requires_html_context": requires_html_context,
        "matched_rows": matched_rows or [],
    }


def _linked_chunk_payload(chunk: Chunk) -> dict[str, Any]:
    text = chunk.text
    if len(text) > 1500:
        text = text[:1497] + "..."
    return {
        "content_id": chunk.content_id,
        "type": chunk.kind,
        "text": text,
        "pages": extract_pages(chunk.occurrences),
        "section_ids": extract_section_ids(chunk.occurrences),
    }


def _linked_chunks_for_image(row: dict[str, Any], relations: DocumentRelations) -> list[dict[str, Any]]:
    image_key = row.get("image_key")
    asset = relations.image_by_key.get(image_key) if image_key else None
    chunks = relations.chunks
    linked: list[Chunk] = []
    if asset:
        linked = list(relations.chunks_by_asset.get(asset.asset_id, []))
    occurrences = asset.occurrences if asset else row.get("occurrences", [])
    if not linked:
        section_ids = set(extract_section_ids(occurrences))
        if section_ids:
            linked = [chunk for chunk in chunks if section_ids & set(extract_section_ids(chunk.occurrences))]
    if not linked:
        pages = set(extract_pages(occurrences))
        if pages:
            linked = [chunk for chunk in chunks if pages & set(extract_pages(chunk.occurrences))]
    return [_linked_chunk_payload(chunk) for chunk in linked[:3]]


class EvidenceAssembler:
    def __init__(self, public_base_url: str):
        self.public_base_url = public_base_url.rstrip("/")

    def _image_url(self, item_id: str) -> str:
        return f"{self.public_base_url}/images/{item_id}"

    def _linked_image_payload(
        self, doc: Document, asset: ImageAsset, ref: str, chunk_pages: set[int]
    ) -> dict[str, Any]:
        item_id = index_item_id(doc.id, "image", asset.asset_id)
        # A deduplicated asset can also occur in unrelated parts of the PDF.
        pages = sorted(chunk_pages.intersection(extract_pages(asset.occurrences)))
        return {
            "asset_id": asset.asset_id,
            "item_id": item_id,
            "image_url": self._image_url(item_id),
            "source_filename": doc.source_filename,
            "page": pages[0] if len(pages) == 1 else None,
            "pages": pages,
            "occurrences": asset.occurrences,
            "ref": ref,
        }

    def _rewrite_image_refs(self, text: str, doc: Document, relations: DocumentRelations) -> str:
        by_filename = relations.image_by_filename
        if not by_filename:
            return text

        def rewrite_url(raw_url: str) -> str:
            raw_url = raw_url.strip()
            if not raw_url:
                return raw_url
            path = unquote(raw_url.split("?", 1)[0].split("#", 1)[0]).rstrip("/")
            name = path.rsplit("/", 1)[-1]
            asset = by_filename.get(name)
            if not asset:
                return raw_url
            return self._image_url(index_item_id(doc.id, "image", asset.asset_id))

        def replace_md(match: re.Match) -> str:
            return f"{match.group(1)}{rewrite_url(match.group(2))}{match.group(3)}"

        def replace_html(match: re.Match) -> str:
            return f"{match.group(1)}{rewrite_url(match.group(3))}{match.group(4)}"

        text = _MD_IMAGE_RE.sub(replace_md, text)
        return _HTML_IMAGE_RE.sub(replace_html, text)

    def _linked_images_for_text(
        self, doc: Document, text: str, occurrences: list[dict[str, Any]], relations: DocumentRelations
    ) -> list[dict[str, Any]]:
        linked: list[dict[str, Any]] = []
        chunk_pages = set(extract_pages(occurrences))
        seen_assets: set[str] = set()
        by_filename = relations.image_by_filename
        for name in image_ref_basenames(text):
            asset = by_filename.get(name)
            if not asset or asset.asset_id in seen_assets:
                continue
            seen_assets.add(asset.asset_id)
            linked.append(self._linked_image_payload(doc, asset, name, chunk_pages))
        return linked

    def assemble(
        self,
        row: dict[str, Any],
        doc: Document,
        relations: DocumentRelations,
        *,
        score: float,
        section_ids: set[str] | None,
        lexical_info: dict[str, Any] | None,
        dense_score: float | None,
    ) -> dict[str, Any]:
        item_id = row["id"]
        occurrences = row["occurrences"]
        if section_ids is not None:
            occurrences = [o for o in occurrences if o.get("section_id") in section_ids]
        entry: dict[str, Any] = {
            "id": item_id,
            "document_id": row["document_id"],
            "document_title": doc.title,
            "source_filename": doc.source_filename,
            "type": row["kind"],
            "text": row["text"],
            "score": score,
            "occurrences": occurrences,
            "image_url": self._image_url(item_id) if row["kind"] == "image" else None,
        }
        if dense_score is not None:
            entry["dense_score"] = dense_score
        if lexical_info is not None:
            entry["lexical_score"] = lexical_info["score"]
        if row["kind"] == "image":
            entry["linked_chunks"] = _linked_chunks_for_image(row, relations)
        else:
            entry["text"] = self._rewrite_image_refs(row["text"], doc, relations)
            entry["images"] = self._linked_images_for_text(doc, row["text"], occurrences, relations)
            if row["kind"] == "table":
                table = table_payload(row["text"], lexical_info["rows"] if lexical_info else None)
                if table:
                    entry["table"] = table
        return entry
