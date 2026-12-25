# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path
from typing import Any
from typing import Protocol

from robotics_knowledge.domain.models import Block
from robotics_knowledge.domain.models import Chunk
from robotics_knowledge.domain.models import Document
from robotics_knowledge.domain.models import ImageAsset
from robotics_knowledge.domain.models import ImageGroup
from robotics_knowledge.domain.models import Section


class LibraryCatalog(Protocol):
    """Structured library storage contract."""

    def apply_migrations(self) -> None: ...

    def upsert_document(self, document: Document) -> None: ...

    def update_parse_status(self, document_id: str, status: str) -> None: ...

    def replace_curation(
        self,
        document_id: str,
        sections: list[Section],
        blocks: list[Block],
        chunks: list[Chunk],
        image_assets: list[ImageAsset],
        image_groups: list[ImageGroup],
    ) -> None: ...

    def documents(self, curated_only: bool = True) -> list[Document]: ...

    def document(self, document_id: str, curated_only: bool = True) -> Document | None: ...

    def sections(self, document_id: str) -> list[Section]: ...

    def chunks(self, document_id: str) -> list[Chunk]: ...

    def image_assets(self, document_id: str) -> list[ImageAsset]: ...


class ObjectStore(Protocol):
    """Object storage contract for source, parsed and image files."""

    def ensure_bucket(self) -> None: ...

    def has_object_with_size(self, key: str, size: int) -> bool: ...

    def upload_file(self, key: str, path: Path, content_type: str) -> None: ...

    def object_identity(self, key: str) -> str: ...

    def read_bytes(self, key: str) -> bytes: ...

    def content_type(self, key: str) -> str: ...


class EmbeddingModel(Protocol):
    async def embed(self, content: Any) -> list[float]: ...


class IndexCatalog(Protocol):
    """Local index/job state contract."""

    def index_status(self, document_id: str) -> str: ...

    def index_statuses(self) -> dict[str, str]: ...

    def set_index_status(self, document_id: str, status: str, error: str | None = None) -> None: ...

    def create_job(self, job_id: str, document_id: str) -> None: ...

    def job(self, job_id: str) -> dict[str, Any] | None: ...

    def update_job(self, job_id: str, **values: Any) -> None: ...

    def increment_total(self, job_id: str) -> None: ...

    def progress(self, job_id: str, outcome: str) -> None: ...

    def item(self, item_id: str) -> dict[str, Any] | None: ...

    def item_fingerprint(self, item_id: str) -> str | None: ...

    def put_item(self, item: dict[str, Any], generation: str) -> None: ...

    def items(self, document_id: str) -> list[dict[str, Any]]: ...

    def random_items(self, limit: int, document_ids: list[str]) -> list[dict[str, Any]]: ...

    def delete_stale_items(self, document_id: str, generation: str) -> list[dict[str, Any]]: ...

    def ready_document_ids(self) -> list[str]: ...

    def lexical_search(
        self,
        query: str,
        top_k: int,
        document_ids: list[str],
        item_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]: ...

    def cached_vector(self, fingerprint: str, kind: str) -> list[float] | None: ...

    def put_cached_vector(self, fingerprint: str, kind: str, vector: list[float]) -> None: ...


class VectorIndex(Protocol):
    """Vector storage contract."""

    def exists(self, kind: str, item_id: str) -> bool: ...

    def get_vector(self, kind: str, item_id: str) -> list[float] | None: ...

    def upsert(self, kind: str, item_id: str, text: str, vector: list[float], metadata: dict[str, Any]) -> None: ...

    def delete(self, kind: str, item_ids: list[str]) -> None: ...

    def query(
        self,
        kind: str,
        vector: list[float],
        top_k: int,
        document_ids: list[str] | None,
        item_ids: list[str] | None,
    ) -> list[tuple[str, float]]: ...
