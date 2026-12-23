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
    ) -> dict[str, Any]:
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
        await self._ingestion.shutdown()
