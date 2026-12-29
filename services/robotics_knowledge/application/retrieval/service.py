# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from typing import Any

from robotics_knowledge.application.retrieval.documents import require_curated_document
from robotics_knowledge.application.retrieval.evidence import DocumentRelations
from robotics_knowledge.application.retrieval.evidence import EvidenceAssembler
from robotics_knowledge.application.retrieval.ingestion import IndexIngestion
from robotics_knowledge.domain.errors import ConflictError
from robotics_knowledge.domain.errors import EmbeddingNotConfiguredError
from robotics_knowledge.domain.errors import NotFoundError
from robotics_knowledge.domain.errors import ValidationError
from robotics_knowledge.domain.models import Document
from robotics_knowledge.domain.models import RetrievalOptions
from robotics_knowledge.domain.ports import EmbeddingModel
from robotics_knowledge.domain.ports import IndexCatalog
from robotics_knowledge.domain.ports import LibraryCatalog
from robotics_knowledge.domain.ports import ObjectStore
from robotics_knowledge.domain.ports import VectorIndex
from robotics_knowledge.domain.provenance import extract_pages
from robotics_knowledge.domain.provenance import extract_section_ids

# Reciprocal Rank Fusion constant; higher k dampens rank differences.
_RRF_K = 60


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
        self.evidence = EvidenceAssembler(options.public_base_url)
        self._ingestion = IndexIngestion(options, catalog, objects, embedder, index, vectors)

    @property
    def embedding_configured(self) -> bool:
        return self.options.embedding_configured

    @property
    def active_ingestion(self) -> bool:
        return self._ingestion.active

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
        await require_curated_document(self.catalog, document_id)
        rows = await asyncio.to_thread(self.catalog.sections, document_id)
        return [self._section(row) for row in rows]

    async def get_section(self, document_id: str, section_id: str) -> dict[str, Any]:
        nodes = await self.list_sections(document_id)
        for node in nodes:
            if node["id"] == section_id:
                return {**node, "children": [n for n in nodes if n.get("parent_id") == section_id]}
        raise NotFoundError("Section not found")

    async def start_ingestion(self, document_id: str) -> dict[str, Any]:
        return await self._ingestion.start(document_id)

    async def job_status(self, job_id: str) -> dict[str, Any]:
        return await self._ingestion.job_status(job_id)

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

    def _document_relations(self, document_id: str) -> DocumentRelations:
        return DocumentRelations.build(self.catalog.chunks(document_id), self.catalog.image_assets(document_id))

    async def search(
        self,
        query: str,
        top_k: int = 5,
        modality: str = "both",
        document_id: str | None = None,
        section_id: str | None = None,
        include_descendants: bool = True,
        ranking: str = "hybrid",
        exclude_chunk_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        if ranking not in {"bm25", "dense", "hybrid"}:
            raise ValidationError("ranking must be bm25, dense, or hybrid")
        if not query.strip():
            raise ValidationError("Query cannot be blank")
        if section_id and not document_id:
            raise ValidationError("section_id requires document_id")
        section_ids = None
        if document_id:
            await require_curated_document(self.catalog, document_id)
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
        kinds = ["text", "image"] if modality == "both" else [modality]
        excluded = exclude_chunk_ids or set()
        candidate_k = top_k + len(excluded)
        needs_dense = modality != "text" or ranking in {"dense", "hybrid"}
        if needs_dense and not self.embedding_configured:
            raise EmbeddingNotConfiguredError("SILICONFLOW_API_KEY is not configured")
        ready = set(await asyncio.to_thread(self.index.ready_document_ids))
        dense_by_kind: dict[str, list[tuple[str, float]]] = {}
        if needs_dense:
            vector = await self.embedder.embed(query)
            groups = await asyncio.gather(
                *(asyncio.to_thread(self._query, k, vector, candidate_k, document_id, section_ids) for k in kinds)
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
        if "text" in kinds and ranking in {"bm25", "hybrid"}:
            lexical_documents = [document_id] if document_id else sorted(ready)
            if lexical_documents:
                hits = await asyncio.to_thread(
                    self.index.lexical_search,
                    query,
                    max(candidate_k * 5, 20),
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
        relations_by_document: dict[str, DocumentRelations] = {}
        result: dict[str, list[dict[str, Any]]] = {}

        async def document_context(doc_id: str) -> tuple[Document | None, DocumentRelations]:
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
            return self.evidence.assemble(
                row,
                doc,
                relations,
                score=score,
                section_ids=section_ids,
                lexical_info=lexical_info,
                dense_score=dense_score,
            )

        for kind in kinds:
            if kind == "text":
                dense_pairs = [pair for pair in dense_by_kind.get("text", []) if pair[0] not in excluded]
                dense_rank = {item_id: rank for rank, (item_id, _score) in enumerate(dense_pairs, 1)}
                dense_scores = {item_id: float(score) for item_id, score in dense_pairs}
                if ranking == "bm25":
                    ranked = [
                        (item_id, info["score"]) for item_id, info in lexical_by_item.items() if item_id not in excluded
                    ]
                    ranked.sort(key=lambda pair: pair[1], reverse=True)
                elif ranking == "dense":
                    ranked = [(item_id, score) for item_id, score in dense_pairs]
                else:
                    candidate_ids = list(dense_rank)
                    candidate_ids.extend(item_id for item_id in lexical_by_item if item_id not in dense_rank)
                    candidate_ids = [item_id for item_id in candidate_ids if item_id not in excluded]
                    ranked = []
                    for item_id in candidate_ids:
                        d_rank = dense_rank.get(item_id)
                        l_info = lexical_by_item.get(item_id)
                        score = 0.0
                        if d_rank is not None:
                            score += 1.0 / (_RRF_K + d_rank)
                        if l_info is not None:
                            score += 1.5 / (_RRF_K + l_info["rank"])
                        ranked.append((item_id, score))
                    ranked.sort(key=lambda pair: pair[1], reverse=True)
                entries = []
                for item_id, score in ranked[:top_k]:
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

    async def chunk_search(
        self,
        query: str,
        top_k: int = 8,
        document_id: str | None = None,
        section_id: str | None = None,
        include_descendants: bool = True,
        ranking: str = "hybrid",
        exclude_chunk_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Return ranked text/table chunks with stable identities.

        This endpoint exposes only curated indexed chunks and their stable identities. It does
        not expose source files, parsed artifacts, or object-store keys.
        """
        payload = await self.search(
            query=query,
            top_k=top_k,
            modality="text",
            document_id=document_id,
            section_id=section_id,
            include_descendants=include_descendants,
            ranking=ranking,
            exclude_chunk_ids=exclude_chunk_ids,
        )
        entries = payload.get("results", {}).get("text", [])
        chunks: list[dict[str, Any]] = []
        chunk_ids: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            item_id = entry.get("id")
            entry_document_id = entry.get("document_id")
            if not isinstance(item_id, str) or not isinstance(entry_document_id, str):
                continue
            if item_id in chunk_ids or (exclude_chunk_ids and item_id in exclude_chunk_ids):
                continue
            kind = str(entry.get("type") or "text")
            if kind not in {"text", "table"}:
                continue
            occurrences = entry.get("occurrences", [])
            chunks.append(
                {
                    "id": item_id,
                    "document_id": entry_document_id,
                    "kind": kind,
                    "text": entry.get("text", ""),
                    "pages": extract_pages(occurrences),
                    "section_ids": extract_section_ids(occurrences),
                }
            )
            chunk_ids.add(item_id)
        return {"chunks": chunks, "model": payload.get("model"), "ranking": ranking}

    async def section_chunks(
        self,
        document_id: str,
        section_id: str,
        offset: int = 0,
        limit: int = 20,
        include_descendants: bool = True,
    ) -> dict[str, Any]:
        """Read section chunks in PDF/TOC order, without relevance ranking."""
        await require_curated_document(self.catalog, document_id)
        if await asyncio.to_thread(self.index.index_status, document_id) != "ready":
            raise ConflictError("Document index is not complete")
        sections = await asyncio.to_thread(self.catalog.sections, document_id)
        by_id = {section.section_id: section for section in sections}
        if section_id not in by_id:
            raise NotFoundError("Section not found")
        selected = {section_id}
        if include_descendants:
            while True:
                expanded = selected | {section.section_id for section in sections if section.parent_id in selected}
                if expanded == selected:
                    break
                selected = expanded
        rows = await asyncio.to_thread(self.index.items, document_id)
        chunks = []
        for row in rows:
            if row["kind"] not in {"text", "table"}:
                continue
            occurrences = row.get("occurrences", [])
            matched = [item for item in occurrences if isinstance(item, dict) and item.get("section_id") in selected]
            if not matched:
                continue
            pages = extract_pages(matched)
            section_ids = list(dict.fromkeys(item["section_id"] for item in matched))
            chunks.append(
                {
                    "id": row["id"],
                    "document_id": document_id,
                    "kind": row["kind"],
                    "text": row["text"],
                    "pages": pages,
                    "section_ids": section_ids,
                }
            )
        chunks.sort(
            key=lambda chunk: (
                min(chunk["pages"], default=10**9),
                min((by_id[section].ordinal for section in chunk["section_ids"] if section in by_id), default=10**9),
                chunk["id"],
            )
        )
        total = len(chunks)
        page = chunks[offset : offset + limit]
        return {
            "chunks": page,
            "total": total,
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(page) < total,
        }

    async def chunk_sample(self, limit: int = 20) -> dict[str, Any]:
        """Return a small random sample of curated indexed text/table chunks."""
        ready = await asyncio.to_thread(self.index.ready_document_ids)
        rows = await asyncio.to_thread(self.index.random_items, limit, ready)
        chunks: list[dict[str, Any]] = []
        for row in rows:
            chunks.append(
                {
                    "id": row["id"],
                    "document_id": row["document_id"],
                    "kind": row["kind"],
                    "text": row["text"],
                    "pages": extract_pages(row.get("occurrences", [])),
                }
            )
        return {"chunks": chunks, "model": self.options.model}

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
        await self._ingestion.shutdown()
        # Close every owned resource that advertises a lifecycle method. This
        # keeps the application usable with both local and production adapters.
        seen: set[int] = set()
        for resource in (self.vectors, self.index, self.catalog, self.objects, self.embedder):
            if id(resource) in seen:
                continue
            seen.add(id(resource))
            close = getattr(resource, "close", None)
            if close is not None:
                result = close()
                if hasattr(result, "__await__"):
                    await result
