# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NAT-independent client for the local robotics retrieval HTTP service."""

from __future__ import annotations

from typing import Any
from urllib.parse import urljoin

import httpx


def _extract_pages(occurrences: Any) -> list[int]:
    """Collect positive PDF page numbers from nested occurrence metadata."""
    pages: set[int] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key in ("pdf_page", "page_number", "page"):
                page = value.get(key)
                if isinstance(page, int) and not isinstance(page, bool) and page > 0:
                    pages.add(page)
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(occurrences)
    return sorted(pages)


def _extract_section_ids(occurrences: Any) -> list[str]:
    """Collect unique section identifiers from occurrence metadata."""
    section_ids: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            section_id = value.get("section_id")
            if isinstance(section_id, str) and section_id.strip() and section_id not in section_ids:
                section_ids.append(section_id.strip())
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(occurrences)
    return section_ids


def _source_filename(item: dict[str, Any]) -> str:
    filename = item.get("source_filename") or item.get("document_title") or "unknown.pdf"
    if not isinstance(filename, str) or not filename.strip():
        filename = "unknown.pdf"
    filename = filename.strip()
    return filename if "." in filename.rsplit("/", 1)[-1] else f"{filename}.pdf"


def _flatten_results(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        raise ValueError("Search response must be an object")
    groups = payload.get("results")
    if not isinstance(groups, dict):
        raise ValueError("Search response is missing results")
    entries: list[dict[str, Any]] = []
    for group in groups.values():
        if not isinstance(group, list):
            continue
        for entry in group:
            if isinstance(entry, dict):
                entries.append(entry)
    return entries


def _absolute_url(url: str, base_url: str | None) -> str:
    if base_url and url.startswith("/"):
        return urljoin(base_url.rstrip("/") + "/", url)
    return url


def render_results(
    entries: list[dict[str, Any]],
    *,
    max_content_chars: int,
    base_url: str | None = None,
) -> str:
    """Format retrieval entries using the knowledge-layer citation contract."""
    if not entries:
        return "No relevant robotics library documents found."

    lines = [f"Found {len(entries)} relevant document(s):\n"]
    for index, entry in enumerate(entries, 1):
        filename = _source_filename(entry)
        pages = _extract_pages(entry.get("occurrences"))
        # A chunk may span pages or occur in multiple places. Its metadata does
        # not map individual sentences to pages, so do not assert a single page.
        page = pages[0] if len(pages) == 1 else None
        citation = f"{filename}, p.{page}" if page is not None else filename
        content_type = str(entry.get("type") or "text")
        section_ids = _extract_section_ids(entry.get("occurrences"))

        lines.append(f"--- Result {index} ---")
        lines.append(f"Source: {filename}")
        if page is not None:
            lines.append(f"Page: {page}")
        elif pages:
            lines.append(f"Pages (verify the relevant passage): {', '.join(map(str, pages))}")
        lines.append(f"Citation: {citation}")
        lines.append(f"Content Type: {content_type}")
        if section_ids:
            lines.append(f"Section: {', '.join(section_ids[:3])}")
        score = entry.get("score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            lines.append(f"Relevance Score: {float(score):.4f}")
        linked_images = entry.get("images")
        if isinstance(linked_images, list):
            for image in linked_images[:5]:
                if not isinstance(image, dict):
                    continue
                image_url = image.get("image_url")
                if not isinstance(image_url, str) or not image_url:
                    continue
                image_page = image.get("page")
                suffix = f" (p.{image_page})" if isinstance(image_page, int) else ""
                lines.append(f"Image: {_absolute_url(image_url, base_url)}{suffix}")
        table = entry.get("table")
        if isinstance(table, dict):
            row_count = table.get("row_count")
            if isinstance(row_count, int):
                lines.append(f"Table Rows: {row_count}")
            matched_rows = table.get("matched_rows")
            if table.get("requires_html_context") is True:
                lines.append("Table layout: use the original HTML; flattened row hints omit layout context.")
            elif isinstance(matched_rows, list) and matched_rows:
                headers = table.get("headers")
                if isinstance(headers, list) and headers and all(isinstance(header, str) for header in headers):
                    lines.append(f"Table Column Headers: {' | '.join(headers)}")
                lines.append("Matched Table Rows:")
                for row in matched_rows[:3]:
                    if not isinstance(row, dict):
                        continue
                    row_text = row.get("text")
                    if isinstance(row_text, str) and row_text.strip():
                        snippet = " ".join(row_text.split())
                        if len(snippet) > 300:
                            snippet = snippet[:297] + "..."
                        lines.append(f"- row {row.get('row_index')}: {snippet}")
        lines.append("")

        content = entry.get("text")
        if not isinstance(content, str) or not content.strip():
            snippets: list[str] = []
            linked_chunks = entry.get("linked_chunks")
            if isinstance(linked_chunks, list):
                for chunk in linked_chunks[:3]:
                    if not isinstance(chunk, dict):
                        continue
                    text = chunk.get("text")
                    if not isinstance(text, str) or not text.strip():
                        continue
                    normalized = " ".join(text.split())
                    if len(normalized) > 600:
                        normalized = normalized[:597] + "..."
                    snippets.append(f"- {normalized}")
            content = (
                "Related text:\n" + "\n".join(snippets) if snippets else "[No text content available for this result]"
            )
        if len(content) > max_content_chars:
            if content_type == "table" and "<table" in content.lower():
                content = "[Table HTML omitted because it exceeds the output limit; verify the cited PDF.]"
            else:
                content = content[: max_content_chars - 3] + "..."
        lines.append(content)
        lines.append("")

    return "\n".join(lines)


class RoboticsKnowledgeSearchClient:
    """Call the local robotics retrieval service and format citable results."""

    def __init__(
        self,
        base_url: str,
        *,
        top_k: int = 5,
        modality: str = "text",
        timeout_seconds: float = 30.0,
        max_content_chars: int = 4000,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.top_k = top_k
        self.modality = modality
        self.timeout_seconds = timeout_seconds
        self.max_content_chars = max_content_chars
        self.transport = transport

    async def search(self, query: str) -> str:
        """Search the local robotics library and return citable excerpts."""
        query = query.strip()
        if not query:
            return "Error: Robotics knowledge search query must not be empty."

        payload = {"query": query, "top_k": self.top_k, "modality": self.modality}
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                transport=self.transport,
                follow_redirects=False,
            ) as client:
                response = await client.post(f"{self.base_url}/search", json=payload)
        except httpx.TimeoutException:
            return "Error: Robotics knowledge search timed out."
        except httpx.HTTPError:
            return "Error: Robotics knowledge search service is unavailable."

        if response.status_code != 200:
            return f"Error: Robotics knowledge search failed with HTTP {response.status_code}."

        try:
            entries = _flatten_results(response.json())
        except (ValueError, TypeError):
            return "Error: Robotics knowledge search returned an invalid response."

        if not entries:
            return f"No relevant robotics library documents found for query: '{query}'"
        return render_results(entries, max_content_chars=self.max_content_chars, base_url=self.base_url)
