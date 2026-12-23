# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import base64
import logging
import uuid
from collections.abc import Iterator
from typing import Any

from robotics_knowledge.application.retrieval.documents import require_curated_document
from robotics_knowledge.domain.errors import ConflictError
from robotics_knowledge.domain.errors import EmbeddingNotConfiguredError
from robotics_knowledge.domain.errors import EmbeddingProviderError
from robotics_knowledge.domain.errors import NotFoundError
from robotics_knowledge.domain.index_identity import SEARCHABLE_CHUNK_KINDS
from robotics_knowledge.domain.index_identity import digest
from robotics_knowledge.domain.index_identity import index_item_id
from robotics_knowledge.domain.models import Document
from robotics_knowledge.domain.models import RetrievalOptions
from robotics_knowledge.domain.ports import EmbeddingModel
from robotics_knowledge.domain.ports import IndexCatalog
from robotics_knowledge.domain.ports import LibraryCatalog
from robotics_knowledge.domain.ports import ObjectStore
from robotics_knowledge.domain.ports import VectorIndex
from robotics_knowledge.domain.provenance import extract_section_ids

LOG = logging.getLogger("robotics_retrieval")


class IndexIngestion:
    """Own the local ingestion task and its persisted job lifecycle."""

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
        self._active: asyncio.Task[None] | None = None

    @property
    def active(self) -> bool:
        return bool(self._active and not self._active.done())

    async def start(self, document_id: str) -> dict[str, Any]:
        if not self.options.embedding_configured:
            raise EmbeddingNotConfiguredError("SILICONFLOW_API_KEY is not configured")
        if self.active:
            raise ConflictError("An ingestion is already running")
        doc = await require_curated_document(self.catalog, document_id)
        if self.active:
            raise ConflictError("An ingestion is already running")
        job_id = uuid.uuid4().hex
        await asyncio.to_thread(self.index.create_job, job_id, doc.id)
        self._active = asyncio.create_task(self._ingest(job_id, doc))
        return {"job_id": job_id, "status": "queued"}

    async def job_status(self, job_id: str) -> dict[str, Any]:
        row = await asyncio.to_thread(self.index.job, job_id)
        if not row:
            raise NotFoundError("Job not found")
        return row

    async def shutdown(self) -> None:
        if self._active and not self._active.done():
            self._active.cancel()
            try:
                await self._active
            except asyncio.CancelledError:
                pass

    def _items(self, doc: Document) -> Iterator[dict[str, Any]]:
        section_titles = {section.section_id: section.title for section in self.catalog.sections(doc.id)}
        for chunk in self.catalog.chunks(doc.id):
            if chunk.kind not in SEARCHABLE_CHUNK_KINDS or not chunk.text.strip():
                continue
            contexts: list[str] = []
            for section_id in extract_section_ids(chunk.occurrences):
                title = section_titles.get(section_id)
                if title and title not in contexts:
                    contexts.append(title)
            for occurrence in chunk.occurrences:
                subheading = occurrence.get("subheading")
                if isinstance(subheading, str) and subheading.strip() and subheading.strip() not in contexts:
                    contexts.append(subheading.strip())
            item_id = index_item_id(doc.id, chunk.kind, chunk.content_id)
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
            item_id = index_item_id(doc.id, "image", image.asset_id)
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
