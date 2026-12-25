# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Register chunk-native ABB retrieval tools as a NAT function group."""

import os

from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator

from nat.builder.builder import Builder
from nat.builder.function import FunctionGroup
from nat.cli.register_workflow import register_function_group
from nat.data_models.function import FunctionGroupBaseConfig

from .agent_tools import RoboticsChunkToolsClient
from .register import DEFAULT_RETRIEVAL_URL


class RoboticsChunkToolsConfig(FunctionGroupBaseConfig, name="robotics_chunk_tools"):
    """Shared settings for chunk-native robotics search tools."""

    retrieval_url: str = Field(
        default_factory=lambda: os.environ.get("ROBOTICS_RETRIEVAL_URL") or DEFAULT_RETRIEVAL_URL,
        description="Local robotics retrieval service base URL.",
    )
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_content_chars: int = Field(default=12000, ge=100)
    default_top_k: int = Field(default=8, ge=1, le=50)
    section_page_size: int = Field(default=12, ge=1, le=100)

    @field_validator("retrieval_url")
    @classmethod
    def _validate_retrieval_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("retrieval_url must use http:// or https://")
        return value


class ChunkSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10000)
    top_k: int | None = Field(default=None, ge=1, le=50)


class DeduplicatedChunkSearchRequest(ChunkSearchRequest):
    seen_chunk_ids: list[str] = Field(default_factory=list, max_length=1000)


class SectionListRequest(BaseModel):
    document_id: str = Field(min_length=64, max_length=64)


class SectionReadRequest(BaseModel):
    document_id: str = Field(min_length=64, max_length=64)
    section_id: str = Field(min_length=1, max_length=256)
    offset: int = Field(default=0, ge=0)
    limit: int | None = Field(default=None, ge=1, le=100)
    include_descendants: bool = True


@register_function_group(config_type=RoboticsChunkToolsConfig)
async def robotics_chunk_tools(config: RoboticsChunkToolsConfig, _builder: Builder):
    """Expose ranker-specific chunk search, TOC navigation, bounded section reading, and dedup search."""
    client = RoboticsChunkToolsClient(
        config.retrieval_url,
        timeout_seconds=config.timeout_seconds,
        max_content_chars=config.max_content_chars,
    )
    group = FunctionGroup(config=config)

    def add_search(name: str, ranking: str, description: str) -> None:
        async def search(request: ChunkSearchRequest) -> str:
            """Return ranked ABB text/table chunks with stable IDs and page metadata."""
            return await client.search(request.query, request.top_k or config.default_top_k, ranking)

        group.add_function(name, search, input_schema=ChunkSearchRequest, description=description)

    add_search("search_chunks_bm25", "bm25", "Rank ABB text/table chunks with lexical BM25 search.")
    add_search("search_chunks_dense", "dense", "Rank ABB text/table chunks with dense vector search.")
    add_search("search_chunks_hybrid", "hybrid", "Rank ABB text/table chunks with BM25 and dense RRF fusion.")

    async def search_chunks_deduplicated(request: DeduplicatedChunkSearchRequest) -> str:
        """Search with hybrid ranking while excluding chunks already seen in this research trajectory."""
        return await client.search(
            request.query,
            request.top_k or config.default_top_k,
            "hybrid",
            seen_chunk_ids=request.seen_chunk_ids,
        )

    group.add_function(
        "search_chunks_deduplicated",
        search_chunks_deduplicated,
        input_schema=DeduplicatedChunkSearchRequest,
        description="Hybrid chunk search that excludes the seen_chunk_ids supplied by the current trajectory.",
    )

    async def search_chunks_fetch(request: ChunkSearchRequest) -> str:
        """Search candidate chunks and return their documents' TOCs for section selection."""
        return await client.search_fetch(request.query, request.top_k or config.default_top_k, "hybrid")

    group.add_function(
        "search_chunks_fetch",
        search_chunks_fetch,
        input_schema=ChunkSearchRequest,
        description="Search chunks, inspect candidate documents and TOCs, then read a chosen section.",
    )

    async def list_sections(request: SectionListRequest) -> str:
        """List a candidate document's TOC; use it for navigation, not as evidence."""
        return await client.list_sections(request.document_id)

    group.add_function(
        "list_sections",
        list_sections,
        input_schema=SectionListRequest,
        description="List the table of contents for a candidate ABB manual.",
    )

    async def read_section_chunks(request: SectionReadRequest) -> str:
        """Read one selected TOC section's chunks in page order, with pagination and no ranking."""
        return await client.read_section(
            request.document_id,
            request.section_id,
            request.offset,
            request.limit or config.section_page_size,
            request.include_descendants,
        )

    group.add_function(
        "read_section_chunks",
        read_section_chunks,
        input_schema=SectionReadRequest,
        description="Read chunks from one selected TOC section in page order; paginate with offset/has_more.",
    )
    yield group
