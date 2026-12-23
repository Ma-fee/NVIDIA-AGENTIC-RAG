# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from robotics_knowledge.domain.models import Block
from robotics_knowledge.domain.models import Chunk
from robotics_knowledge.domain.models import Document
from robotics_knowledge.domain.models import ImageAsset
from robotics_knowledge.domain.models import ImageGroup
from robotics_knowledge.domain.models import Section

MIGRATIONS_DIR = Path(__file__).with_name("migrations")


class PostgresCatalog:
    """PostgreSQL implementation of the structured library catalog."""

    def __init__(self, dsn: str):
        if not dsn:
            raise RuntimeError("ROBOTICS_DATABASE_URL is not configured")
        self.dsn = dsn

    def connect(self):
        return psycopg.connect(self.dsn, options="-c search_path=robotics,public", row_factory=dict_row)

    def apply_migrations(self) -> None:
        with self.connect() as db:
            with db.cursor() as cur:
                for migration in sorted(MIGRATIONS_DIR.glob("*.sql")):
                    cur.execute(migration.read_text(encoding="utf-8"))
            db.commit()

    def upsert_document(self, document: Document) -> None:
        with self.connect() as db:
            with db.cursor() as cur:
                cur.execute(
                    """INSERT INTO documents
                       (id, code, title, category, language, page_count, revision,
                        source_filename, source_object_key, metadata)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb)
                       ON CONFLICT (id) DO UPDATE SET
                         code=EXCLUDED.code, title=EXCLUDED.title, category=EXCLUDED.category,
                         language=EXCLUDED.language, page_count=EXCLUDED.page_count,
                         revision=EXCLUDED.revision, source_filename=EXCLUDED.source_filename,
                         source_object_key=EXCLUDED.source_object_key,
                         metadata=EXCLUDED.metadata, updated_at=now()""",
                    (
                        document.id,
                        document.code,
                        document.title,
                        document.category,
                        document.language,
                        document.page_count,
                        document.revision,
                        document.source_filename,
                        document.source_object_key,
                        json.dumps(document.metadata, ensure_ascii=False),
                    ),
                )
            db.commit()

    def update_parse_status(self, document_id: str, status: str) -> None:
        with self.connect() as db:
            with db.cursor() as cur:
                cur.execute(
                    "UPDATE documents SET parse_status=%s, updated_at=now() WHERE id=%s",
                    (status, document_id),
                )
            db.commit()

    def replace_curation(
        self,
        document_id: str,
        sections: list[Section],
        blocks: list[Block],
        chunks: list[Chunk],
        image_assets: list[ImageAsset],
        image_groups: list[ImageGroup],
    ) -> None:
        with self.connect() as db:
            with db.cursor() as cur:
                for table in ("sections", "blocks", "chunks", "image_assets", "image_groups"):
                    cur.execute(f"DELETE FROM {table} WHERE document_id=%s", (document_id,))
                cur.executemany(
                    """INSERT INTO sections
                       (document_id, section_id, ordinal, number, title, parent_id, pages, subheadings)
                       VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb)""",
                    [
                        (
                            document_id,
                            row.section_id,
                            row.ordinal,
                            row.number,
                            row.title,
                            row.parent_id,
                            json.dumps(row.pages, ensure_ascii=False),
                            json.dumps(row.subheadings, ensure_ascii=False),
                        )
                        for row in sections
                    ],
                )
                cur.executemany(
                    """INSERT INTO blocks (document_id, block_id, block_type, text, occurrences)
                       VALUES (%s,%s,%s,%s,%s::jsonb)""",
                    [
                        (
                            document_id,
                            row.block_id,
                            row.block_type,
                            row.text,
                            json.dumps(row.occurrences, ensure_ascii=False),
                        )
                        for row in blocks
                    ],
                )
                cur.executemany(
                    """INSERT INTO chunks (document_id, content_id, kind, text, occurrences)
                       VALUES (%s,%s,%s,%s,%s::jsonb)""",
                    [
                        (
                            document_id,
                            row.content_id,
                            row.kind,
                            row.text,
                            json.dumps(row.occurrences, ensure_ascii=False),
                        )
                        for row in chunks
                    ],
                )
                cur.executemany(
                    """INSERT INTO image_assets
                       (document_id, asset_id, size, source_object_key, occurrences, content_sha256, source_name)
                       VALUES (%s,%s,%s::jsonb,%s,%s::jsonb,%s,%s)""",
                    [
                        (
                            document_id,
                            row.asset_id,
                            json.dumps(row.size, ensure_ascii=False),
                            row.source_object_key,
                            json.dumps(row.occurrences, ensure_ascii=False),
                            row.content_sha256,
                            row.source_name,
                        )
                        for row in image_assets
                    ],
                )
                cur.executemany(
                    """INSERT INTO image_groups
                       (document_id, group_id, representative_object_key, member_asset_ids, occurrences)
                       VALUES (%s,%s,%s,%s::jsonb,%s::jsonb)""",
                    [
                        (
                            document_id,
                            row.group_id,
                            row.representative_object_key,
                            json.dumps(row.member_asset_ids, ensure_ascii=False),
                            json.dumps(row.occurrences, ensure_ascii=False),
                        )
                        for row in image_groups
                    ],
                )
                cur.execute(
                    "UPDATE documents SET curation_status='curated', updated_at=now() WHERE id=%s",
                    (document_id,),
                )
            db.commit()

    @staticmethod
    def _document(row: dict) -> Document:
        return Document(
            id=row["id"],
            code=row["code"],
            title=row["title"],
            category=row["category"],
            language=row["language"],
            page_count=row["page_count"],
            revision=row["revision"],
            source_filename=row["source_filename"],
            source_object_key=row["source_object_key"],
            metadata=row["metadata"] or {},
            parse_status=row["parse_status"],
            curation_status=row["curation_status"],
        )

    def documents(self, curated_only: bool = True) -> list[Document]:
        where = " WHERE curation_status='curated'" if curated_only else ""
        with self.connect() as db:
            with db.cursor() as cur:
                cur.execute(f"SELECT * FROM documents{where} ORDER BY id")
                return [self._document(row) for row in cur.fetchall()]

    def document(self, document_id: str, curated_only: bool = True) -> Document | None:
        clause = " AND curation_status='curated'" if curated_only else ""
        with self.connect() as db:
            with db.cursor() as cur:
                cur.execute(f"SELECT * FROM documents WHERE id=%s{clause}", (document_id,))
                row = cur.fetchone()
                return self._document(row) if row else None

    def sections(self, document_id: str) -> list[Section]:
        with self.connect() as db:
            with db.cursor() as cur:
                cur.execute(
                    "SELECT section_id, ordinal, number, title, parent_id, pages, subheadings "
                    "FROM sections WHERE document_id=%s ORDER BY ordinal",
                    (document_id,),
                )
                return [Section(**row) for row in cur.fetchall()]

    def chunks(self, document_id: str) -> list[Chunk]:
        with self.connect() as db:
            with db.cursor() as cur:
                cur.execute(
                    "SELECT content_id, kind, text, occurrences FROM chunks WHERE document_id=%s ORDER BY content_id",
                    (document_id,),
                )
                return [Chunk(**row) for row in cur.fetchall()]

    def image_assets(self, document_id: str) -> list[ImageAsset]:
        with self.connect() as db:
            with db.cursor() as cur:
                cur.execute(
                    "SELECT asset_id, size, source_object_key, occurrences, content_sha256, source_name "
                    "FROM image_assets WHERE document_id=%s ORDER BY asset_id",
                    (document_id,),
                )
                return [ImageAsset(**row) for row in cur.fetchall()]
