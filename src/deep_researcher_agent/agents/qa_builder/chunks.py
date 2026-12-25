# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Client for the restricted structured chunk retrieval endpoints."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from .runtime import get_session


class ChunkSearchClient:
    """Call only the retrieval service's curated chunk endpoints."""

    def __init__(
        self,
        base_url: str,
        timeout_seconds: float,
        max_content_chars: int,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_content_chars = max_content_chars
        self.transport = transport

    async def _get(self, path: str) -> Any:
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds, follow_redirects=False, transport=self.transport
            ) as client:
                response = await client.get(f"{self.base_url}{path}")
        except httpx.TimeoutException as exc:
            raise RuntimeError("chunk retrieval timed out") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError("chunk retrieval service is unavailable") from exc
        if response.status_code != 200:
            raise RuntimeError(f"chunk retrieval failed with HTTP {response.status_code}")
        try:
            return response.json()
        except ValueError as exc:
            raise RuntimeError("chunk retrieval returned invalid JSON") from exc

    async def list_documents(self) -> str:
        """Return indexed document metadata for choosing a table of contents."""
        try:
            rows = await self._get("/documents")
            if not isinstance(rows, list):
                raise RuntimeError("chunk retrieval returned an invalid document list")
            documents = [
                {key: row.get(key) for key in ("id", "title", "category", "language", "pages")}
                for row in rows
                if isinstance(row, dict) and row.get("status") == "ready" and isinstance(row.get("id"), str)
            ]
            return json.dumps({"documents": documents}, ensure_ascii=False)
        except RuntimeError as exc:
            return f"Error: {exc}"

    async def list_sections(self, document_id: str) -> str:
        """Return section navigation metadata for an indexed document."""
        if not re.fullmatch(r"[A-Za-z0-9_-]+", document_id):
            return "Error: invalid document ID."
        try:
            rows = await self._get(f"/documents/{document_id}/sections")
            if not isinstance(rows, list):
                raise RuntimeError("chunk retrieval returned an invalid section list")
            sections = [
                {key: row.get(key) for key in ("id", "number", "title", "parent_id", "pages", "subheadings")}
                for row in rows
                if isinstance(row, dict) and isinstance(row.get("id"), str)
            ]
            return json.dumps({"document_id": document_id, "sections": sections}, ensure_ascii=False)
        except RuntimeError as exc:
            return f"Error: {exc}"

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds, follow_redirects=False, transport=self.transport
            ) as client:
                response = await client.post(f"{self.base_url}{path}", json=payload)
        except httpx.TimeoutException as exc:
            raise RuntimeError("chunk retrieval timed out") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError("chunk retrieval service is unavailable") from exc
        if response.status_code != 200:
            raise RuntimeError(f"chunk retrieval failed with HTTP {response.status_code}")
        try:
            result = response.json()
        except ValueError as exc:
            raise RuntimeError("chunk retrieval returned invalid JSON") from exc
        if not isinstance(result, dict) or not isinstance(result.get("chunks"), list):
            raise RuntimeError("chunk retrieval returned an invalid response")
        return result

    @staticmethod
    def _clean_chunks(payload: dict[str, Any], max_content_chars: int) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        for raw in payload["chunks"]:
            if not isinstance(raw, dict):
                continue
            chunk_id = raw.get("id")
            text = raw.get("text")
            if not isinstance(chunk_id, str) or not chunk_id or not isinstance(text, str) or not text.strip():
                continue
            item = {
                "id": chunk_id,
                "document_id": raw.get("document_id"),
                "kind": raw.get("kind", "text"),
                "pages": raw.get("pages", []),
                "text": text[:max_content_chars],
            }
            chunks.append(item)
        return chunks

    async def search(
        self,
        query: str,
        top_k: int,
        document_id: str | None = None,
        section_id: str | None = None,
        include_descendants: bool = True,
        ranking: str = "hybrid",
        exclude_chunk_ids: list[str] | None = None,
    ) -> str:
        query = query.strip()
        if not query:
            return "Error: chunk search query must not be empty."
        if section_id and not document_id:
            return "Error: section_id requires document_id."
        try:
            payload = await self._post(
                "/chunk-search",
                {
                    "query": query,
                    "top_k": top_k,
                    "document_id": document_id,
                    "section_id": section_id,
                    "include_descendants": include_descendants,
                    "ranking": ranking,
                    "exclude_chunk_ids": exclude_chunk_ids or [],
                },
            )
            chunks = self._clean_chunks(payload, self.max_content_chars)
            get_session().record_chunks(chunks)
            return json.dumps(
                {"operation": "search", "query": query, "ranking": ranking, "chunks": chunks},
                ensure_ascii=False,
            )
        except RuntimeError as exc:
            return f"Error: {exc}"

    async def read_section(
        self,
        document_id: str,
        section_id: str,
        offset: int = 0,
        limit: int = 12,
        include_descendants: bool = True,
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
            chunks = self._clean_chunks(payload, self.max_content_chars)
            get_session().record_chunks(chunks)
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


def _json_result(operation: str, query: str | None, chunks: list[dict[str, Any]]) -> str:
    result: dict[str, Any] = {"operation": operation, "chunks": chunks}
    if query is not None:
        result["query"] = query
    return json.dumps(result, ensure_ascii=False)
