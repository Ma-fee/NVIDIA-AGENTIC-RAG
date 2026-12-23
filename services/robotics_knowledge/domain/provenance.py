# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read PDF page and section identifiers from stored occurrence metadata."""

from typing import Any


def extract_pages(value: Any) -> list[int]:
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


def extract_section_ids(value: Any) -> list[str]:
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
