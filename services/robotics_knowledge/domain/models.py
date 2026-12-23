# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import Any


@dataclass
class Document:
    id: str
    code: str | None
    title: str
    category: str
    language: str | None
    page_count: int | None
    revision: str | None
    source_filename: str
    source_object_key: str
    metadata: dict[str, Any] = field(default_factory=dict)
    parse_status: str = "not_started"
    curation_status: str = "not_curated"


@dataclass
class Section:
    section_id: str
    ordinal: int
    number: str | None
    title: str
    parent_id: str | None
    pages: list[int] = field(default_factory=list)
    subheadings: list[str] = field(default_factory=list)


@dataclass
class Block:
    block_id: str
    block_type: str
    text: str
    occurrences: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Chunk:
    content_id: str
    kind: str
    text: str
    occurrences: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ImageAsset:
    asset_id: str
    size: list[int]
    source_object_key: str
    occurrences: list[dict[str, Any]] = field(default_factory=list)
    content_sha256: str | None = None
    source_name: str | None = None


@dataclass
class ImageGroup:
    group_id: str
    representative_object_key: str
    member_asset_ids: list[str] = field(default_factory=list)
    occurrences: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class RetrievalOptions:
    model: str
    workers: int
    queue_size: int
    embedding_configured: bool
    public_base_url: str = ""
