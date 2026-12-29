# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only catalog adapter for a frozen local retrieval index."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from contextlib import contextmanager
from pathlib import Path

from robotics_knowledge.domain.models import Block
from robotics_knowledge.domain.models import Chunk
from robotics_knowledge.domain.models import Document
from robotics_knowledge.domain.models import ImageAsset
from robotics_knowledge.domain.models import ImageGroup
from robotics_knowledge.domain.models import Section


class LocalCatalog:
    """Expose indexed chunks and their section metadata without PostgreSQL or object storage."""

    def __init__(self, path: Path):
        self.path = path
        if not path.is_file():
            raise RuntimeError("local catalog snapshot is unavailable")
        metadata = path.parent / "documents.json"
        self.metadata = json.loads(metadata.read_text()) if metadata.is_file() else {}

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(f"{self.path.resolve().as_uri()}?immutable=1", uri=True, timeout=30)) as db:
            db.row_factory = sqlite3.Row
            with db:
                yield db

    def ready_document_ids(self) -> list[str]:
        with self.connect() as db:
            return [
                row[0]
                for row in db.execute("SELECT document_id FROM index_status WHERE status='ready' ORDER BY document_id")
            ]

    def _items(self, document_id: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT id,document_id,kind,text,occurrences,image_key FROM items WHERE document_id=?", (document_id,)
            ).fetchall()
        return [{**dict(row), "occurrences": json.loads(row["occurrences"])} for row in rows]

    def documents(self, curated_only: bool = True) -> list[Document]:
        del curated_only
        return [self.document(identifier, False) for identifier in self.ready_document_ids()]

    def document(self, document_id: str, curated_only: bool = True) -> Document | None:
        if curated_only:
            with self.connect() as db:
                if not db.execute(
                    "SELECT 1 FROM index_status WHERE document_id=? AND status='ready'", (document_id,)
                ).fetchone():
                    return None
        metadata = self.metadata.get(document_id, {})
        return Document(
            id=document_id,
            code=None,
            title=metadata.get("title", document_id),
            category=metadata.get("category", "robotics"),
            language=metadata.get("language"),
            page_count=metadata.get("pages"),
            revision=None,
            source_filename=metadata.get("source_filename", "frozen-index"),
            source_object_key="",
            curation_status="curated",
        )

    def sections(self, document_id: str) -> list[Section]:
        found: dict[str, Section] = {}
        for item in self._items(document_id):
            occurrence_data = item["occurrences"]
            occurrences = occurrence_data if isinstance(occurrence_data, list) else [occurrence_data]
            for occurrence in occurrences:
                if not isinstance(occurrence, dict):
                    continue
                sources = occurrence.get("sources", [])
                sources = sources if isinstance(sources, list) else []
                primary = occurrence.get("primary")
                src = occurrence.get("section_id")
                if isinstance(src, str) and src:
                    title = occurrence.get("subheading") or src
                    section = found.setdefault(
                        src,
                        Section(
                            src,
                            len(found),
                            src.removeprefix("sec:"),
                            title,
                            src.rsplit(".", 1)[0] if "." in src else None,
                        ),
                    )
                    pages = [occurrence.get("pdf_page")]
                    if isinstance(primary, dict):
                        pages.append(primary.get("pdf_page"))
                    for item_source in sources:
                        if isinstance(item_source, dict):
                            pages.append(item_source.get("pdf_page"))
                    section.pages = sorted(
                        {page for page in section.pages if isinstance(page, int)}
                        | {page for page in pages if isinstance(page, int)}
                    )
                nested = [*sources, *([primary] if isinstance(primary, dict) else [])]
                for source in nested:
                    if not isinstance(source, dict):
                        continue
                    section_id = source.get("section_id")
                    if not isinstance(section_id, str) or not section_id:
                        continue
                    section = found.setdefault(
                        section_id,
                        Section(
                            section_id,
                            len(found),
                            section_id.removeprefix("sec:"),
                            source.get("subheading") or section_id,
                            section_id.rsplit(".", 1)[0] if "." in section_id else None,
                        ),
                    )
                    page = source.get("pdf_page")
                    if isinstance(page, int):
                        section.pages = sorted(set(section.pages) | {page})
        return list(found.values())

    def chunks(self, document_id: str) -> list[Chunk]:
        return [
            Chunk(content_id=item["id"], kind=item["kind"], text=item["text"], occurrences=item["occurrences"])
            for item in self._items(document_id)
        ]

    def image_assets(self, document_id: str) -> list[ImageAsset]:
        return []

    def image_groups(self, document_id: str) -> list[ImageGroup]:
        return []

    def blocks(self, document_id: str) -> list[Block]:
        return []
