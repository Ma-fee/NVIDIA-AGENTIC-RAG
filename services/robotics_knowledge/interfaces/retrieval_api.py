# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FastAPI HTTP adapter for the local robotics retrieval service."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.responses import Response
from pydantic import BaseModel
from pydantic import Field

from robotics_knowledge.application.retrieval import RetrievalService
from robotics_knowledge.domain.errors import ConflictError
from robotics_knowledge.domain.errors import EmbeddingNotConfiguredError
from robotics_knowledge.domain.errors import EmbeddingProviderError
from robotics_knowledge.domain.errors import NotFoundError
from robotics_knowledge.domain.errors import ValidationError
from robotics_knowledge.domain.models import RetrievalOptions
from robotics_knowledge.infrastructure.config import Settings
from robotics_knowledge.infrastructure.embeddings import SiliconFlowEmbedder
from robotics_knowledge.infrastructure.local_index import ChromaVectorIndex
from robotics_knowledge.infrastructure.local_index import SqliteIndexCatalog
from robotics_knowledge.infrastructure.postgres import PostgresCatalog
from robotics_knowledge.infrastructure.s3 import S3ObjectStore


class IngestionRequest(BaseModel):
    document_id: str = Field(min_length=64, max_length=64)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10000)
    top_k: int = Field(default=5, ge=1, le=50)
    modality: Literal["text", "image", "both"] = "both"
    document_id: str | None = None
    section_id: str | None = None
    include_descendants: bool = True
    ranking: Literal["bm25", "dense", "hybrid"] = "hybrid"


class ChunkSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10000)
    top_k: int = Field(default=8, ge=1, le=50)
    document_id: str | None = None
    section_id: str | None = None
    include_descendants: bool = True
    ranking: Literal["bm25", "dense", "hybrid"] = "hybrid"
    exclude_chunk_ids: list[str] = Field(default_factory=list, max_length=1000)


class ChunkSectionRequest(BaseModel):
    document_id: str = Field(min_length=64, max_length=64)
    section_id: str = Field(min_length=1, max_length=256)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=20, ge=1, le=100)
    include_descendants: bool = True


class ChunkSampleRequest(BaseModel):
    limit: int = Field(default=20, ge=1, le=100)


def _error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": message})


def create_app(settings: Settings | None = None, transport=None, catalog=None, objects=None):
    resolved = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
            embedder = SiliconFlowEmbedder(resolved, client)
            index = SqliteIndexCatalog(resolved.index_dir / "catalog.sqlite3")
            vectors = ChromaVectorIndex(resolved.index_dir / "chroma", resolved.embed_model)
            app.state.service = RetrievalService(
                options=RetrievalOptions(
                    model=resolved.embed_model,
                    workers=resolved.embed_concurrency,
                    queue_size=resolved.queue_size,
                    embedding_configured=resolved.embedding_configured,
                    public_base_url=resolved.public_base_url,
                ),
                catalog=catalog or PostgresCatalog(resolved.database_url),
                objects=objects or S3ObjectStore(resolved),
                embedder=embedder,
                index=index,
                vectors=vectors,
            )
            yield
            await app.state.service.shutdown()

    app = FastAPI(title="Local robotics retrieval", lifespan=lifespan)
    app.add_exception_handler(NotFoundError, lambda _request, exc: _error(404, str(exc)))
    app.add_exception_handler(ConflictError, lambda _request, exc: _error(409, str(exc)))
    app.add_exception_handler(ValidationError, lambda _request, exc: _error(422, str(exc)))
    app.add_exception_handler(EmbeddingNotConfiguredError, lambda _request, exc: _error(503, str(exc)))
    app.add_exception_handler(EmbeddingProviderError, lambda _request, exc: _error(502, str(exc)))

    @app.get("/health")
    async def health():
        return app.state.service.health()

    @app.get("/documents")
    async def documents():
        return await app.state.service.list_documents()

    @app.get("/documents/{document_id}/sections")
    async def sections(document_id: str):
        return await app.state.service.list_sections(document_id)

    @app.get("/documents/{document_id}/sections/{section_id}")
    async def section(document_id: str, section_id: str):
        return await app.state.service.get_section(document_id, section_id)

    @app.post("/ingestions", status_code=202)
    async def start_ingestion(request: IngestionRequest):
        return await app.state.service.start_ingestion(request.document_id)

    @app.get("/ingestions/{job_id}")
    async def job(job_id: str):
        return await app.state.service.job_status(job_id)

    @app.post("/search")
    async def search(request: SearchRequest):
        return await app.state.service.search(
            query=request.query,
            top_k=request.top_k,
            modality=request.modality,
            document_id=request.document_id,
            section_id=request.section_id,
            include_descendants=request.include_descendants,
            ranking=request.ranking,
        )

    @app.post("/chunk-search")
    async def chunk_search(request: ChunkSearchRequest):
        return await app.state.service.chunk_search(
            query=request.query,
            top_k=request.top_k,
            document_id=request.document_id,
            section_id=request.section_id,
            include_descendants=request.include_descendants,
            ranking=request.ranking,
            exclude_chunk_ids=set(request.exclude_chunk_ids),
        )

    @app.post("/section-chunks")
    async def section_chunks(request: ChunkSectionRequest):
        return await app.state.service.section_chunks(
            document_id=request.document_id,
            section_id=request.section_id,
            offset=request.offset,
            limit=request.limit,
            include_descendants=request.include_descendants,
        )

    @app.post("/chunk-sample")
    async def chunk_sample(request: ChunkSampleRequest):
        return await app.state.service.chunk_sample(limit=request.limit)

    @app.get("/images/{item_id}")
    async def image(item_id: str):
        content, media_type = await app.state.service.get_image(item_id)
        return Response(content=content, media_type=media_type)

    return app
