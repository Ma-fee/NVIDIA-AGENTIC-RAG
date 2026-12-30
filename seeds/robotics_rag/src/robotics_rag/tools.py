# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrieval tool definitions and execution router for the Robotics RAG Target Seed."""

import json
from typing import Any

from .config import TargetSettings
from .retriever import CorpusRetriever

EVIDENCE_TOOLS = frozenset({"search_chunks", "read_section_chunks"})

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_chunks",
            "description": "Search indexed manual text and table chunks by BM25 or hybrid ranking.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Technical keywords, part numbers, or question terms."},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 25, "default": 8},
                    "document_id": {"type": "string", "description": "Optional document_id filter."},
                    "exclude_chunk_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional chunk IDs already inspected.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_sections",
            "description": "List table-of-contents sections for a document_id (navigation only, not evidence).",
            "parameters": {
                "type": "object",
                "properties": {
                    "document_id": {"type": "string", "description": "Document ID from a retrieved chunk."},
                },
                "required": ["document_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_section_chunks",
            "description": "Read ordered text and table chunks within a document section.",
            "parameters": {
                "type": "object",
                "properties": {
                    "document_id": {"type": "string"},
                    "section_id": {"type": "string"},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 30, "default": 12},
                    "include_descendants": {"type": "boolean", "default": True},
                },
                "required": ["document_id", "section_id"],
            },
        },
    },
]


async def dispatch_tool(
    retriever: CorpusRetriever,
    settings: TargetSettings,
    name: str,
    arguments: dict[str, Any],
) -> tuple[str, list[str]]:
    """Execute one retrieval tool and return (json_payload, observed_chunk_ids)."""
    if name == "search_chunks":
        query = str(arguments.get("query") or "").strip()
        if not query:
            raise ValueError("query must be non-empty")
        top_k = int(arguments.get("top_k") or settings.default_top_k)
        doc_id = arguments.get("document_id") or None
        excluded = [str(item) for item in (arguments.get("exclude_chunk_ids") or []) if isinstance(item, str)]
        payload = await retriever.search_chunks(
            query, top_k=max(1, min(top_k, 25)), document_id=doc_id, exclude_chunk_ids=excluded
        )
        observed = [chunk["id"] for chunk in payload.get("chunks", []) if chunk.get("id")]
        return json.dumps(payload, ensure_ascii=False), observed

    if name == "list_sections":
        doc_id = str(arguments.get("document_id") or "").strip()
        sections = retriever.list_sections(doc_id)
        return json.dumps({"document_id": doc_id, "sections": sections}, ensure_ascii=False), []

    if name == "read_section_chunks":
        doc_id = str(arguments.get("document_id") or "").strip()
        sec_id = str(arguments.get("section_id") or "").strip()
        offset = int(arguments.get("offset") or 0)
        limit = int(arguments.get("limit") or settings.section_page_size)
        include_desc = bool(arguments.get("include_descendants", True))
        payload = retriever.read_section_chunks(
            doc_id, sec_id, offset=offset, limit=limit, include_descendants=include_desc
        )
        observed = [chunk["id"] for chunk in payload.get("chunks", []) if chunk.get("id")]
        return json.dumps(payload, ensure_ascii=False), observed

    raise ValueError(f"unknown tool: {name}")
