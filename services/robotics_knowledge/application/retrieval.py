# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import re
import uuid
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import unquote

from robotics_knowledge.domain.errors import ConflictError
from robotics_knowledge.domain.errors import EmbeddingNotConfiguredError
from robotics_knowledge.domain.errors import EmbeddingProviderError
from robotics_knowledge.domain.errors import NotFoundError
from robotics_knowledge.domain.errors import ValidationError
from robotics_knowledge.domain.models import Document
from robotics_knowledge.domain.models import RetrievalOptions
from robotics_knowledge.domain.ports import EmbeddingModel
from robotics_knowledge.domain.ports import IndexCatalog
from robotics_knowledge.domain.ports import LibraryCatalog
from robotics_knowledge.domain.ports import ObjectStore
from robotics_knowledge.domain.ports import VectorIndex
from robotics_knowledge.domain.text import parse_table_cells

LOG = logging.getLogger("robotics_retrieval")
_IMAGE_REF_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)|<img[^>]+src=[\"']([^\"']+)[\"']", re.IGNORECASE)
_MD_IMAGE_RE = re.compile(r"(!\[[^\]]*\]\()([^)]+)(\))")
_HTML_IMAGE_RE = re.compile(r"(<img\b[^>]*?\bsrc=([\"']))([^\"']+)(\2)", re.IGNORECASE)

# Reciprocal Rank Fusion constant; higher k dampens rank differences.
_RRF_K = 60


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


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


def _extract_pages(value: Any) -> list[int]:
    pages: set[int] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key in ("pdf_page", "page_number", "page"):
                page = node.get(key)
                if isinstance(page, int) and not isinstance(page, bool) and page > 0:
                    pages.add(page)
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(value)
    return sorted(pages)


def _extract_section_ids(value: Any) -> list[str]:
    section_ids: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            section_id = node.get("section_id")
            if isinstance(section_id, str) and section_id.strip() and section_id.strip() not in section_ids:
                section_ids.append(section_id.strip())
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(value)
    return section_ids


class RetrievalService:
    """Application layer for robotics document ingestion and retrieval."""

    def __init__(
        self,
        options: RetrievalOptions,
        catalog: LibraryCatalog,
        objects: ObjectStore,
        embedder: EmbeddingModel,
        index: IndexCatalog,
        vectors: VectorIndex,
    ):
        self.options = options
        self.catalog = catalog
        self.objects = objects
        self.embedder = embedder
        self.index = index
        self.vectors = vectors
        self.active: asyncio.Task | None = None

    @property
    def embedding_configured(self) -> bool:
        return self.options.embedding_configured

    @property
    def active_ingestion(self) -> bool:
        return bool(self.active and not self.active.done())

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "embedding_configured": self.embedding_configured,
            "model": self.options.model,
            "active_ingestion": self.active_ingestion,
            "storage": "postgresql+s3",
            "security": "local only; no authentication",
        }

    async def list_documents(self) -> list[dict[str, Any]]:
        statuses = await asyncio.to_thread(self.index.index_statuses)
        docs = await asyncio.to_thread(self.catalog.documents, True)
        return [
            {
                "id": doc.id,
                "title": doc.title,
                "category": doc.category,
                "language": doc.language,
                "pages": doc.page_count,
                "status": statuses.get(doc.id, "not_indexed"),
            }
            for doc in docs
        ]

    async def _require_document(self, document_id: str) -> Document:
        doc = await asyncio.to_thread(self.catalog.document, document_id, True)
        if not doc:
            raise NotFoundError("Curated document not found")
        return doc

    @staticmethod
    def _section(section) -> dict[str, Any]:
        return {
            "id": section.section_id,
            "number": section.number,
            "title": section.title,
            "parent_id": section.parent_id,
            "pages": section.pages,
            "subheadings": section.subheadings,
        }

    async def list_sections(self, document_id: str) -> list[dict[str, Any]]:
        await self._require_document(document_id)
        rows = await asyncio.to_thread(self.catalog.sections, document_id)
        return [self._section(row) for row in rows]

    async def get_section(self, document_id: str, section_id: str) -> dict[str, Any]:
        nodes = await self.list_sections(document_id)
        for node in nodes:
            if node["id"] == section_id:
                return {**node, "children": [n for n in nodes if n.get("parent_id") == section_id]}
        raise NotFoundError("Section not found")

    async def start_ingestion(self, document_id: str) -> dict[str, Any]:
        if not self.embedding_configured:
            raise EmbeddingNotConfiguredError("SILICONFLOW_API_KEY is not configured")
        if self.active_ingestion:
            raise ConflictError("An ingestion is already running")
        doc = await self._require_document(document_id)
        if self.active_ingestion:
            raise ConflictError("An ingestion is already running")
        job_id = uuid.uuid4().hex
        await asyncio.to_thread(self.index.create_job, job_id, doc.id)
        self.active = asyncio.create_task(self._ingest(job_id, doc))
        return {"job_id": job_id, "status": "queued"}

    async def job_status(self, job_id: str) -> dict[str, Any]:
        row = await asyncio.to_thread(self.index.job, job_id)
        if not row:
            raise NotFoundError("Job not found")
        return row

    def _items(self, doc: Document):
        section_titles = {section.section_id: section.title for section in self.catalog.sections(doc.id)}
        for chunk in self.catalog.chunks(doc.id):
            if chunk.kind not in ("text", "table") or not chunk.text.strip():
                continue
            contexts: list[str] = []
            for section_id in _extract_section_ids(chunk.occurrences):
                title = section_titles.get(section_id)
                if title and title not in contexts:
                    contexts.append(title)
            for occurrence in chunk.occurrences:
                subheading = occurrence.get("subheading")
                if isinstance(subheading, str) and subheading.strip() and subheading.strip() not in contexts:
                    contexts.append(subheading.strip())
            item_id = digest(f"{doc.id}:{chunk.kind}:{chunk.content_id}".encode())
            yield {
                "id": item_id,
                "document_id": doc.id,
                "kind": chunk.kind,
                "text": chunk.text,
                "occurrences": chunk.occurrences,
                "image_key": None,
                "lexical_context": " ".join(contexts),
                "fingerprint": digest((self.options.model + "\0" + chunk.text).encode()),
            }
        # Exact pixel deduplication only. Near-icon groups are unreviewed and are not merged.
        for image in self.catalog.image_assets(doc.id):
            key = image.source_object_key
            identity = self.objects.object_identity(key)
            item_id = digest(f"{doc.id}:image:{image.asset_id}".encode())
            yield {
                "id": item_id,
                "document_id": doc.id,
                "kind": "image",
                "text": "",
                "occurrences": image.occurrences,
                "image_key": key,
                "fingerprint": digest((self.options.model + "\0" + identity).encode()),
            }

    def _put_item(self, item: dict[str, Any], vector: list[float] | None, generation: str) -> None:
        if vector is not None:
            self.vectors.upsert(
                item["kind"],
                item["id"],
                item["text"],
                vector,
                {"item_id": item["id"], "source_document_id": item["document_id"], "kind": item["kind"]},
            )
        self.index.put_item(item, generation)

    async def _ingest(self, job_id: str, doc: Document) -> None:
        queue: asyncio.Queue = asyncio.Queue(maxsize=self.options.queue_size)
        generation = job_id
        await asyncio.to_thread(self.index.update_job, job_id, status="running")
        await asyncio.to_thread(self.index.set_index_status, doc.id, "indexing", None)
        try:
            errors: list[str] = []

            async def producer():
                # Catalog/object work stays off the event loop; at most queue_size + workers items are retained.
                iterator = self._items(doc)
                sentinel = object()
                while True:
                    item = await asyncio.to_thread(next, iterator, sentinel)
                    if item is sentinel:
                        break
                    await asyncio.to_thread(self.index.increment_total, job_id)
                    await queue.put(item)
                for _ in range(self.options.workers):
                    await queue.put(None)

            async def worker():
                while True:
                    item = await queue.get()
                    try:
                        if item is None:
                            return
                        old = await asyncio.to_thread(self.index.item_fingerprint, item["id"])
                        exists = old == item["fingerprint"]
                        if exists and await asyncio.to_thread(self.vectors.exists, item["kind"], item["id"]):
                            if item["kind"] == "image":
                                cached = await asyncio.to_thread(
                                    self.index.cached_vector, item["fingerprint"], item["kind"]
                                )
                                if cached is None:
                                    existing_vector = await asyncio.to_thread(
                                        self.vectors.get_vector, item["kind"], item["id"]
                                    )
                                    if existing_vector is not None:
                                        await asyncio.to_thread(
                                            self.index.put_cached_vector,
                                            item["fingerprint"],
                                            item["kind"],
                                            existing_vector,
                                        )
                            await asyncio.to_thread(self._put_item, item, None, generation)
                            await asyncio.to_thread(self.index.progress, job_id, "skipped")
                            continue
                        cached_vector = await asyncio.to_thread(
                            self.index.cached_vector, item["fingerprint"], item["kind"]
                        )
                        if cached_vector is not None:
                            await asyncio.to_thread(self._put_item, item, cached_vector, generation)
                            await asyncio.to_thread(self.index.progress, job_id, "reused")
                            continue
                        if item["kind"] == "image":
                            raw = await asyncio.to_thread(self.objects.read_bytes, item["image_key"])
                            mime = self.objects.content_type(item["image_key"])
                            content: Any = {"image": f"data:{mime};base64,{base64.b64encode(raw).decode()}"}
                        else:
                            content = item["text"]
                        vector = await self.embedder.embed(content)
                        await asyncio.to_thread(self.index.put_cached_vector, item["fingerprint"], item["kind"], vector)
                        await asyncio.to_thread(self._put_item, item, vector, generation)
                        await asyncio.to_thread(self.index.progress, job_id, "embedded")
                    except Exception as exc:
                        # No request body or exception details in logs/status: they may contain secrets or data.
                        if isinstance(exc, EmbeddingProviderError):
                            reason = str(exc)
                        elif isinstance(exc, RuntimeError) and str(exc) == "Image object is unavailable":
                            reason = str(exc)
                        else:
                            reason = type(exc).__name__
                        LOG.warning("Ingestion item failed: %s", reason)
                        errors.append(reason)
                        await asyncio.to_thread(self.index.progress, job_id, "failed")
                    finally:
                        queue.task_done()

            async with asyncio.TaskGroup() as group:
                group.create_task(producer())
                for _ in range(self.options.workers):
                    group.create_task(worker())
            if errors:
                await asyncio.to_thread(self.index.set_index_status, doc.id, "partial", errors[0])
                await asyncio.to_thread(
                    self.index.update_job,
                    job_id,
                    status="failed",
                    error=f"{len(errors)} items failed; first: {errors[0]}",
                )
                return
            stale = await asyncio.to_thread(self.index.delete_stale_items, doc.id, generation)
            for kind in ("text", "image"):
                ids = [row["id"] for row in stale if (row["kind"] == "image") == (kind == "image")]
                if ids:
                    await asyncio.to_thread(self.vectors.delete, kind, ids)
            await asyncio.to_thread(self.index.set_index_status, doc.id, "ready", None)
            await asyncio.to_thread(self.index.update_job, job_id, status="complete")
        except asyncio.CancelledError:
            await asyncio.to_thread(self.index.set_index_status, doc.id, "partial", "Service stopped")
            await asyncio.to_thread(self.index.update_job, job_id, status="interrupted", error="Service stopped")
            raise
        except Exception as exc:
            LOG.warning("Ingestion failed: %s", type(exc).__name__)
            await asyncio.to_thread(self.index.set_index_status, doc.id, "partial", type(exc).__name__)
            await asyncio.to_thread(
                self.index.update_job,
                job_id,
                status="failed",
                error="Ingestion failed; check input storage and service logs",
            )

    def _query(self, kind: str, vector: list[float], top_k: int, document_id: str | None, section_ids: set[str] | None):
        if document_id:
            document_ids = [document_id]
        else:
            document_ids = self.index.ready_document_ids()
            if not document_ids:
                return []
        item_ids = None
        if section_ids is not None:
            item_ids = [
                row["id"]
                for row in self.index.items(document_id)
                if any(o.get("section_id") in section_ids for o in row["occurrences"])
            ]
            if not item_ids:
                return []
        return self.vectors.query(kind, vector, top_k, document_ids, item_ids)

    def _document_relations(self, document_id: str) -> dict[str, Any]:
        chunks = self.catalog.chunks(document_id)
        images = self.catalog.image_assets(document_id)
        image_by_filename: dict[str, Any] = {}
        image_by_key: dict[str, Any] = {}
        for asset in images:
            name = unquote(PurePosixPath(asset.source_object_key).name)
            image_by_filename.setdefault(name, asset)
            if asset.source_name:
                image_by_filename.setdefault(unquote(asset.source_name), asset)
            image_by_key[asset.source_object_key] = asset
        chunks_by_asset: dict[str, list[Any]] = {}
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
        return {
            "chunks": chunks,
            "images": images,
            "image_by_filename": image_by_filename,
            "image_by_key": image_by_key,
            "chunks_by_asset": chunks_by_asset,
        }

    def _image_url(self, item_id: str) -> str:
        base = self.options.public_base_url.rstrip("/")
        return f"{base}/images/{item_id}" if base else f"/images/{item_id}"

    def _linked_image_payload(self, doc: Document, asset, ref: str | None = None) -> dict[str, Any]:
        item_id = digest(f"{doc.id}:image:{asset.asset_id}".encode())
        pages = _extract_pages(asset.occurrences)
        payload = {
            "asset_id": asset.asset_id,
            "item_id": item_id,
            "image_url": self._image_url(item_id),
            "source_filename": doc.source_filename,
            "page": pages[0] if pages else None,
            "pages": pages,
            "occurrences": asset.occurrences,
        }
        if ref:
            payload["ref"] = ref
        return payload

    def _rewrite_image_refs(self, text: str, doc: Document, relations: dict[str, Any]) -> str:
        by_filename = relations["image_by_filename"]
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
            return self._image_url(digest(f"{doc.id}:image:{asset.asset_id}".encode()))

        def replace_md(match: re.Match) -> str:
            return f"{match.group(1)}{rewrite_url(match.group(2))}{match.group(3)}"

        def replace_html(match: re.Match) -> str:
            return f"{match.group(1)}{rewrite_url(match.group(3))}{match.group(4)}"

        text = _MD_IMAGE_RE.sub(replace_md, text)
        return _HTML_IMAGE_RE.sub(replace_html, text)

    @staticmethod
    def _table_payload(text: str, matched_rows: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
        cells = parse_table_cells(text)
        if not cells:
            return None
        return {
            "row_count": len(cells),
            "headers": cells[0][:20],
            "matched_rows": matched_rows or [],
        }

    def _linked_images_for_text(self, doc: Document, text: str, relations: dict[str, Any]) -> list[dict[str, Any]]:
        linked: list[dict[str, Any]] = []
        seen_assets: set[str] = set()
        by_filename = relations["image_by_filename"]
        for name in image_ref_basenames(text):
            asset = by_filename.get(name)
            if not asset or asset.asset_id in seen_assets:
                continue
            seen_assets.add(asset.asset_id)
            linked.append(self._linked_image_payload(doc, asset, ref=name))
        return linked

    @staticmethod
    def _linked_chunk_payload(chunk) -> dict[str, Any]:
        text = chunk.text
        if len(text) > 1500:
            text = text[:1497] + "..."
        return {
            "content_id": chunk.content_id,
            "type": chunk.kind,
            "text": text,
            "pages": _extract_pages(chunk.occurrences),
            "section_ids": _extract_section_ids(chunk.occurrences),
        }

    def _linked_chunks_for_image(
        self, doc: Document, row: dict[str, Any], relations: dict[str, Any]
    ) -> list[dict[str, Any]]:
        image_key = row.get("image_key")
        asset = relations["image_by_key"].get(image_key) if image_key else None
        chunks = relations["chunks"]
        linked: list[Any] = []
        if asset:
            linked = list(relations["chunks_by_asset"].get(asset.asset_id, []))
        occurrences = asset.occurrences if asset else row.get("occurrences", [])
        if not linked:
            section_ids = set(_extract_section_ids(occurrences))
            if section_ids:
                linked = [chunk for chunk in chunks if section_ids & set(_extract_section_ids(chunk.occurrences))]
        if not linked:
            pages = set(_extract_pages(occurrences))
            if pages:
                linked = [chunk for chunk in chunks if pages & set(_extract_pages(chunk.occurrences))]
        return [self._linked_chunk_payload(chunk) for chunk in linked[:3]]

    async def search(
        self,
        query: str,
        top_k: int = 5,
        modality: str = "both",
        document_id: str | None = None,
        section_id: str | None = None,
        include_descendants: bool = True,
    ) -> dict[str, Any]:
        if not query.strip():
            raise ValidationError("Query cannot be blank")
        if section_id and not document_id:
            raise ValidationError("section_id requires document_id")
        section_ids = None
        if document_id:
            await self._require_document(document_id)
            status = await asyncio.to_thread(self.index.index_status, document_id)
            if status != "ready":
                raise ConflictError("Document index is not complete")
            if section_id:
                nodes = await asyncio.to_thread(self.catalog.sections, document_id)
                node_ids = {n.section_id for n in nodes}
                if section_id not in node_ids:
                    raise NotFoundError("Section not found")
                section_ids = {section_id}
                if include_descendants:
                    while True:
                        expanded = section_ids | {n.section_id for n in nodes if n.parent_id in section_ids}
                        if expanded == section_ids:
                            break
                        section_ids = expanded
        if not self.embedding_configured:
            raise EmbeddingNotConfiguredError("SILICONFLOW_API_KEY is not configured")
        ready = set(await asyncio.to_thread(self.index.ready_document_ids))
        vector = await self.embedder.embed(query)
        kinds = ["text", "image"] if modality == "both" else [modality]
        groups = await asyncio.gather(
            *(asyncio.to_thread(self._query, k, vector, top_k, document_id, section_ids) for k in kinds)
        )
        dense_by_kind = dict(zip(kinds, groups))

        section_item_ids: set[str] | None = None
        if section_ids is not None:
            section_item_ids = {
                row["id"]
                for row in await asyncio.to_thread(self.index.items, document_id)
                if any(o.get("section_id") in section_ids for o in row["occurrences"])
            }

        lexical_by_item: dict[str, dict[str, Any]] = {}
        if "text" in kinds:
            lexical_documents = [document_id] if document_id else sorted(ready)
            if lexical_documents:
                hits = await asyncio.to_thread(
                    self.index.lexical_search,
                    query,
                    max(top_k * 5, 20),
                    lexical_documents,
                    section_item_ids,
                )
                for rank, hit in enumerate(hits, 1):
                    if hit["document_id"] not in ready:
                        continue
                    item_id = hit["item_id"]
                    if section_item_ids is not None and item_id not in section_item_ids:
                        continue
                    record = lexical_by_item.setdefault(
                        item_id,
                        {"rank": rank, "score": float(hit["score"]), "rows": []},
                    )
                    record["score"] = max(record["score"], float(hit["score"]))
                    if hit["kind"] == "table_row" and hit.get("row_index") is not None:
                        row_index = hit["row_index"]
                        if not any(row["row_index"] == row_index for row in record["rows"]):
                            record["rows"].append({"row_index": row_index, "text": hit["text"]})

        documents: dict[str, Document | None] = {}
        relations_by_document: dict[str, dict[str, Any]] = {}
        result: dict[str, list[dict[str, Any]]] = {}

        async def document_context(doc_id: str) -> tuple[Document | None, dict[str, Any]]:
            if doc_id not in documents:
                documents[doc_id] = await asyncio.to_thread(self.catalog.document, doc_id, True)
            if doc_id not in relations_by_document:
                relations_by_document[doc_id] = await asyncio.to_thread(self._document_relations, doc_id)
            return documents[doc_id], relations_by_document[doc_id]

        async def build_entry(
            item_id: str,
            *,
            score: float,
            lexical_info: dict[str, Any] | None = None,
            dense_score: float | None = None,
        ) -> dict[str, Any] | None:
            row = await asyncio.to_thread(self.index.item, item_id)
            if not row or row["document_id"] not in ready:
                return None
            doc, relations = await document_context(row["document_id"])
            if not doc:
                return None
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
                entry["linked_chunks"] = self._linked_chunks_for_image(doc, row, relations)
            else:
                entry["text"] = self._rewrite_image_refs(row["text"], doc, relations)
                entry["images"] = self._linked_images_for_text(doc, row["text"], relations)
                if row["kind"] == "table":
                    table_meta = self._table_payload(row["text"], lexical_info["rows"] if lexical_info else None)
                    if table_meta:
                        entry["table"] = table_meta
            return entry

        for kind in kinds:
            if kind == "text":
                dense_pairs = dense_by_kind.get("text", [])
                dense_rank = {item_id: rank for rank, (item_id, _score) in enumerate(dense_pairs, 1)}
                dense_scores = {item_id: float(score) for item_id, score in dense_pairs}
                candidate_ids = list(dense_rank)
                for item_id in lexical_by_item:
                    if item_id not in dense_rank:
                        candidate_ids.append(item_id)
                fused: list[tuple[str, float]] = []
                for item_id in candidate_ids:
                    d_rank = dense_rank.get(item_id)
                    l_info = lexical_by_item.get(item_id)
                    score = 0.0
                    if d_rank is not None:
                        score += 1.0 / (_RRF_K + d_rank)
                    if l_info is not None:
                        score += 1.5 / (_RRF_K + l_info["rank"])
                    fused.append((item_id, score))
                fused.sort(key=lambda pair: pair[1], reverse=True)
                entries = []
                for item_id, score in fused[:top_k]:
                    entry = await build_entry(
                        item_id,
                        score=score,
                        lexical_info=lexical_by_item.get(item_id),
                        dense_score=dense_scores.get(item_id),
                    )
                    if entry:
                        entries.append(entry)
                result[kind] = entries
            else:
                entries = []
                for item_id, score in dense_by_kind.get(kind, [])[:top_k]:
                    entry = await build_entry(item_id, score=float(score), dense_score=float(score))
                    if entry:
                        entries.append(entry)
                result[kind] = entries
        return {"results": result, "model": self.options.model}

    async def get_image(self, item_id: str) -> tuple[bytes, str]:
        row = await asyncio.to_thread(self.index.item, item_id)
        if not row or row["kind"] != "image":
            raise NotFoundError("Image not found")
        status = await asyncio.to_thread(self.index.index_status, row["document_id"])
        if status != "ready":
            raise NotFoundError("Image not found")
        try:
            content = await asyncio.to_thread(self.objects.read_bytes, row["image_key"])
        except RuntimeError:
            raise NotFoundError("Image not found") from None
        return content, self.objects.content_type(row["image_key"])

    async def shutdown(self) -> None:
        if self.active and not self.active.done():
            self.active.cancel()
            try:
                await self.active
            except asyncio.CancelledError:
                pass
