# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chunk search and bounded TOC reading tools for ABB robotics agents."""

from __future__ import annotations

import json
from typing import Any

import httpx


class RoboticsChunkToolsClient:
    """Call the chunk-oriented robotics retrieval service."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 30.0,
        max_content_chars: int = 12000,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_content_chars = max_content_chars
        self.transport = transport

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds, follow_redirects=False, transport=self.transport
            ) as client:
                response = await client.post(f"{self.base_url}{path}", json=payload)
        except httpx.TimeoutException as exc:
            raise RuntimeError("robotics retrieval timed out") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError("robotics retrieval service is unavailable") from exc
        if response.status_code != 200:
            raise RuntimeError(f"robotics retrieval failed with HTTP {response.status_code}")
        try:
            value = response.json()
        except ValueError as exc:
            raise RuntimeError("robotics retrieval returned invalid JSON") from exc
        if not isinstance(value, dict) or not isinstance(value.get("chunks"), list):
            raise RuntimeError("robotics retrieval returned an invalid response")
        return value

    def _chunks(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        chunks = []
        for row in payload["chunks"]:
            if not isinstance(row, dict):
                continue
            chunk_id, text = row.get("id"), row.get("text")
            if not isinstance(chunk_id, str) or not isinstance(text, str) or not text.strip():
                continue
            chunk = {
                "id": chunk_id,
                "document_id": row.get("document_id"),
                "kind": row.get("kind", "text"),
                "pages": row.get("pages", []),
                "text": text[: self.max_content_chars],
            }
            if "section_ids" in row:
                chunk["section_ids"] = row["section_ids"]
            chunks.append(chunk)
        return chunks

    async def search(self, query: str, top_k: int, ranking: str, seen_chunk_ids: list[str] | None = None) -> str:
        if not query.strip():
            return "Error: chunk search query must not be empty."
        try:
            payload = await self._post(
                "/chunk-search",
                {
                    "query": query,
                    "top_k": top_k,
                    "ranking": ranking,
                    "exclude_chunk_ids": seen_chunk_ids or [],
                },
            )
            chunks = self._chunks(payload)
            return json.dumps(
                {"operation": "search", "ranking": ranking, "query": query, "chunks": chunks},
                ensure_ascii=False,
            )
        except RuntimeError as exc:
            return f"Error: {exc}"

    async def search_fetch(self, query: str, top_k: int, ranking: str) -> str:
        if not query.strip():
            return "Error: chunk search query must not be empty."
        try:
            payload = await self._post("/chunk-search", {"query": query, "top_k": top_k, "ranking": ranking})
            chunks = self._chunks(payload)
            document_ids = list(dict.fromkeys(chunk["document_id"] for chunk in chunks if chunk.get("document_id")))
            toc = []
            for document_id in document_ids:
                result = await self.list_sections(document_id)
                try:
                    parsed = json.loads(result)
                except json.JSONDecodeError:
                    parsed = {"error": result}
                toc.append(parsed)
            return json.dumps(
                {
                    "operation": "search_with_toc",
                    "ranking": ranking,
                    "query": query,
                    "chunks": chunks,
                    "candidate_documents": document_ids,
                    "table_of_contents": toc,
                    "next_step": "Choose a document and section, then call read_section_chunks with offset/limit.",
                },
                ensure_ascii=False,
            )
        except RuntimeError as exc:
            return f"Error: {exc}"

    async def list_sections(self, document_id: str) -> str:
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds, follow_redirects=False, transport=self.transport
            ) as client:
                response = await client.get(f"{self.base_url}/documents/{document_id}/sections")
        except httpx.TimeoutException:
            return "Error: robotics retrieval timed out."
        except httpx.HTTPError:
            return "Error: robotics retrieval service is unavailable."
        if response.status_code != 200:
            return f"Error: robotics retrieval failed with HTTP {response.status_code}."
        try:
            sections = response.json()
        except ValueError:
            return "Error: robotics retrieval returned invalid JSON."
        if not isinstance(sections, list):
            return "Error: robotics retrieval returned an invalid section list."
        return json.dumps({"document_id": document_id, "sections": sections}, ensure_ascii=False)

    async def read_section(
        self, document_id: str, section_id: str, offset: int = 0, limit: int = 20, include_descendants: bool = True
    ) -> str:
        try:
            payload = await self._post(
                "/section-chunks",
                {
                    "document_id": document_id,
                    "section_id": section_id,
                    "offset": offset,
                    "limit": limit,
                    "include_descendants": include_descendants,
                },
            )
            chunks = self._chunks(payload)
            return json.dumps(
                {
                    "operation": "read_section",
                    "document_id": document_id,
                    "section_id": section_id,
                    "chunks": chunks,
                    "total": payload.get("total"),
                    "offset": payload.get("offset"),
                    "limit": payload.get("limit"),
                    "has_more": payload.get("has_more"),
                },
                ensure_ascii=False,
            )
        except RuntimeError as exc:
            return f"Error: {exc}"
