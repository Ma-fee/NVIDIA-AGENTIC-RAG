# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
from collections import Counter
from contextlib import closing
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import chromadb
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import FilterOperator
from llama_index.core.vector_stores import MetadataFilter
from llama_index.core.vector_stores import MetadataFilters
from llama_index.core.vector_stores import VectorStoreQuery
from llama_index.vector_stores.chroma import ChromaVectorStore

from robotics_knowledge.domain.text import parse_table_rows
from robotics_knowledge.domain.text import tokenize

_TAG_RE = re.compile(r"<[^>]+>")


class SqliteIndexCatalog:
    """Local SQLite state for ingestion jobs, index status, fingerprints and lexical search."""

    def __init__(self, path: Path, *, read_only: bool = False):
        self.path = path
        self.read_only = read_only
        if read_only:
            if not path.is_file():
                raise RuntimeError("local index snapshot is unavailable")
            with self.connect() as db:
                db.execute("SELECT 1 FROM index_status LIMIT 1").fetchone()
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS index_status (
                    document_id TEXT PRIMARY KEY, status TEXT NOT NULL, error TEXT, updated REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS items (
                    id TEXT PRIMARY KEY, document_id TEXT NOT NULL, kind TEXT NOT NULL,
                    text TEXT NOT NULL, occurrences TEXT NOT NULL, image_key TEXT,
                    fingerprint TEXT NOT NULL, generation TEXT NOT NULL,
                    lexical_context TEXT
                );
                CREATE INDEX IF NOT EXISTS items_document ON items(document_id);
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, document_id TEXT NOT NULL, status TEXT NOT NULL,
                    total INTEGER NOT NULL DEFAULT 0, processed INTEGER NOT NULL DEFAULT 0,
                    embedded INTEGER NOT NULL DEFAULT 0, skipped INTEGER NOT NULL DEFAULT 0,
                    failed INTEGER NOT NULL DEFAULT 0, reused INTEGER NOT NULL DEFAULT 0,
                    error TEXT, created REAL NOT NULL, updated REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS lexical_docs (
                    item_id TEXT PRIMARY KEY, document_id TEXT NOT NULL, kind TEXT NOT NULL,
                    parent_id TEXT, row_index INTEGER, text TEXT NOT NULL, length INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS lexical_docs_document ON lexical_docs(document_id, kind);
                CREATE INDEX IF NOT EXISTS lexical_docs_parent ON lexical_docs(parent_id);
                CREATE TABLE IF NOT EXISTS lexical_postings (
                    term TEXT NOT NULL, item_id TEXT NOT NULL, tf INTEGER NOT NULL,
                    PRIMARY KEY (term, item_id)
                );
                CREATE INDEX IF NOT EXISTS lexical_postings_item ON lexical_postings(item_id);
                CREATE TABLE IF NOT EXISTS vector_cache (
                    fingerprint TEXT PRIMARY KEY, kind TEXT NOT NULL, vector TEXT NOT NULL
                );
                UPDATE jobs SET status='interrupted', error='Service restarted', updated=strftime('%s','now')
                    WHERE status IN ('queued','running');
                UPDATE index_status SET status='partial', error='Service restarted', updated=strftime('%s','now')
                    WHERE status='indexing';
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(jobs)").fetchall()}
            if "reused" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN reused INTEGER NOT NULL DEFAULT 0")
            item_columns = {row[1] for row in db.execute("PRAGMA table_info(items)").fetchall()}
            if "lexical_context" not in item_columns:
                db.execute("ALTER TABLE items ADD COLUMN lexical_context TEXT")
            db.commit()
        self._backfill_lexical()

    @contextmanager
    def connect(self):
        with closing(
            sqlite3.connect(
                f"{self.path.resolve().as_uri()}?immutable=1" if self.read_only else str(self.path),
                uri=self.read_only,
                timeout=30,
            )
        ) as db:
            db.row_factory = sqlite3.Row
            with db:
                yield db

    def execute(self, sql: str, args: tuple = ()) -> int:
        with self.connect() as db:
            return db.execute(sql, args).rowcount

    def all(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        with self.connect() as db:
            return [dict(row) for row in db.execute(sql, args)]

    def one(self, sql: str, args: tuple = ()) -> dict[str, Any] | None:
        rows = self.all(sql, args)
        return rows[0] if rows else None

    def index_status(self, document_id: str) -> str:
        row = self.one("SELECT status FROM index_status WHERE document_id=?", (document_id,))
        return row["status"] if row else "not_indexed"

    def index_statuses(self) -> dict[str, str]:
        return {row["document_id"]: row["status"] for row in self.all("SELECT document_id, status FROM index_status")}

    def set_index_status(self, document_id: str, status: str, error: str | None = None) -> None:
        self.execute(
            "INSERT INTO index_status (document_id,status,error,updated) VALUES (?,?,?,?) "
            "ON CONFLICT(document_id) DO UPDATE SET status=excluded.status, error=excluded.error, "
            "updated=excluded.updated",
            (document_id, status, error, time.time()),
        )

    def create_job(self, job_id: str, document_id: str) -> None:
        now = time.time()
        self.execute(
            "INSERT INTO jobs (id,document_id,status,created,updated) VALUES (?,?,?,?,?)",
            (job_id, document_id, "queued", now, now),
        )

    def job(self, job_id: str) -> dict[str, Any] | None:
        return self.one("SELECT * FROM jobs WHERE id=?", (job_id,))

    def update_job(self, job_id: str, **values: Any) -> None:
        values["updated"] = time.time()
        sql = ", ".join(f"{key}=?" for key in values)
        self.execute(f"UPDATE jobs SET {sql} WHERE id=?", (*values.values(), job_id))

    def increment_total(self, job_id: str) -> None:
        self.execute("UPDATE jobs SET total=total+1, updated=? WHERE id=?", (time.time(), job_id))

    def progress(self, job_id: str, outcome: str) -> None:
        if outcome not in {"embedded", "skipped", "reused", "failed"}:
            raise ValueError("Invalid outcome")
        self.execute(
            f"UPDATE jobs SET processed=processed+1, {outcome}={outcome}+1, updated=? WHERE id=?",
            (time.time(), job_id),
        )

    def item(self, item_id: str) -> dict[str, Any] | None:
        row = self.one(
            "SELECT id, document_id, kind, text, occurrences, image_key, fingerprint FROM items WHERE id=?",
            (item_id,),
        )
        return self._item(row) if row else None

    def item_fingerprint(self, item_id: str) -> str | None:
        row = self.one("SELECT fingerprint FROM items WHERE id=?", (item_id,))
        return row["fingerprint"] if row else None

    @staticmethod
    def _delete_lexical(db, item_id: str) -> None:
        rows = db.execute(
            "SELECT item_id FROM lexical_docs WHERE item_id=? OR parent_id=?",
            (item_id, item_id),
        ).fetchall()
        for row in rows:
            db.execute("DELETE FROM lexical_postings WHERE item_id=?", (row["item_id"],))
        db.execute("DELETE FROM lexical_docs WHERE item_id=? OR parent_id=?", (item_id, item_id))

    @classmethod
    def _add_lexical_doc(
        cls,
        db,
        *,
        lexical_id: str,
        document_id: str,
        kind: str,
        text: str,
        parent_id: str | None = None,
        row_index: int | None = None,
    ) -> None:
        tokens = tokenize(text)
        if not tokens:
            return
        counts = Counter(tokens)
        db.execute(
            "INSERT OR REPLACE INTO lexical_docs "
            "(item_id,document_id,kind,parent_id,row_index,text,length) VALUES (?,?,?,?,?,?,?)",
            (lexical_id, document_id, kind, parent_id, row_index, text, len(tokens)),
        )
        db.executemany(
            "INSERT INTO lexical_postings (term,item_id,tf) VALUES (?,?,?)",
            [(term, lexical_id, tf) for term, tf in counts.items()],
        )

    @classmethod
    def _index_lexical(
        cls, db, item_id: str, document_id: str, kind: str, text: str, lexical_context: str | None = None
    ) -> None:
        if kind not in {"text", "table"}:
            return
        cls._delete_lexical(db, item_id)
        index_text = " ".join(parse_table_rows(text)) if kind == "table" else text
        if kind == "table" and not index_text.strip():
            index_text = " ".join(_TAG_RE.sub(" ", text).split())
        if lexical_context:
            index_text = f"{lexical_context}\n{index_text}".strip()
        cls._add_lexical_doc(
            db,
            lexical_id=item_id,
            document_id=document_id,
            kind=kind,
            text=index_text,
        )
        if kind == "table":
            for row_index, row_text in enumerate(parse_table_rows(text)):
                cls._add_lexical_doc(
                    db,
                    lexical_id=f"{item_id}:row:{row_index}",
                    document_id=document_id,
                    kind="table_row",
                    parent_id=item_id,
                    row_index=row_index,
                    text=row_text,
                )

    def _backfill_lexical(self) -> None:
        with self.connect() as db:
            missing = db.execute(
                """SELECT i.id, i.document_id, i.kind, i.text, i.lexical_context
                   FROM items i
                   WHERE i.kind IN ('text','table')
                     AND NOT EXISTS (
                       SELECT 1 FROM lexical_docs d
                       WHERE d.item_id=i.id AND d.parent_id IS NULL
                     )"""
            ).fetchall()
            for row in missing:
                self._index_lexical(
                    db,
                    row["id"],
                    row["document_id"],
                    row["kind"],
                    row["text"],
                    row["lexical_context"],
                )
            tables = db.execute(
                """SELECT i.id, i.document_id, i.kind, i.text, i.lexical_context
                   FROM items i
                   WHERE i.kind='table'
                     AND NOT EXISTS (SELECT 1 FROM lexical_docs d WHERE d.parent_id=i.id)"""
            ).fetchall()
            for row in tables:
                rows = parse_table_rows(row["text"])
                if rows:
                    self._index_lexical(
                        db,
                        row["id"],
                        row["document_id"],
                        row["kind"],
                        row["text"],
                        row["lexical_context"],
                    )
            db.commit()

    def put_item(self, item: dict[str, Any], generation: str) -> None:
        with self.connect() as db:
            db.execute(
                """INSERT OR REPLACE INTO items
                   (id, document_id, kind, text, occurrences, image_key, fingerprint, generation, lexical_context)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    item["id"],
                    item["document_id"],
                    item["kind"],
                    item["text"],
                    json.dumps(item["occurrences"], ensure_ascii=False),
                    item.get("image_key"),
                    item["fingerprint"],
                    generation,
                    item.get("lexical_context"),
                ),
            )
            if item["kind"] in {"text", "table"}:
                self._index_lexical(
                    db,
                    item["id"],
                    item["document_id"],
                    item["kind"],
                    item["text"],
                    item.get("lexical_context"),
                )
            db.commit()

    @staticmethod
    def _item(row: dict[str, Any]) -> dict[str, Any]:
        item = dict(row)
        item["occurrences"] = json.loads(item["occurrences"])
        return item

    def items(self, document_id: str) -> list[dict[str, Any]]:
        return [
            self._item(row)
            for row in self.all(
                "SELECT id, document_id, kind, text, occurrences, image_key FROM items WHERE document_id=?",
                (document_id,),
            )
        ]

    def random_items(self, limit: int, document_ids: list[str]) -> list[dict[str, Any]]:
        if limit < 1 or not document_ids:
            return []
        placeholders = ",".join("?" for _ in document_ids)
        return [
            self._item(row)
            for row in self.all(
                f"SELECT id, document_id, kind, text, occurrences, image_key FROM items "
                f"WHERE kind IN ('text', 'table') AND document_id IN ({placeholders}) "
                "ORDER BY random() LIMIT ?",
                (*document_ids, limit),
            )
        ]

    def delete_stale_items(self, document_id: str, generation: str) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = [
                dict(row)
                for row in db.execute(
                    "SELECT id, kind FROM items WHERE document_id=? AND generation<>?",
                    (document_id, generation),
                ).fetchall()
            ]
            for row in rows:
                self._delete_lexical(db, row["id"])
                db.execute("DELETE FROM items WHERE id=?", (row["id"],))
            db.commit()
        return rows

    def ready_document_ids(self) -> list[str]:
        return [row["document_id"] for row in self.all("SELECT document_id FROM index_status WHERE status='ready'")]

    def lexical_search(
        self,
        query: str,
        top_k: int,
        document_ids: list[str],
        item_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not document_ids or top_k < 1:
            return []
        terms = list(dict.fromkeys(tokenize(query)))[:64]
        if not terms:
            return []
        docs_ph = ",".join("?" for _ in document_ids)
        stats = self.one(
            f"SELECT COUNT(*) AS n, AVG(length) AS avg_len FROM lexical_docs "
            f"WHERE document_id IN ({docs_ph}) AND kind IN ('text','table','table_row')",
            tuple(document_ids),
        )
        if not stats or not stats["n"] or not stats["avg_len"]:
            return []
        terms_ph = ",".join("?" for _ in terms)
        rows = self.all(
            f"""SELECT p.term, p.item_id AS lexical_id, p.tf,
                       d.document_id, d.kind, d.parent_id, d.row_index, d.text, d.length
                FROM lexical_postings p
                JOIN lexical_docs d ON d.item_id = p.item_id
                WHERE p.term IN ({terms_ph}) AND d.document_id IN ({docs_ph})""",
            (*terms, *document_ids),
        )
        allowed = set(item_ids) if item_ids is not None else None
        candidates: dict[str, dict[str, Any]] = {}
        for row in rows:
            if row["kind"] in {"text", "table"}:
                if allowed is not None and row["lexical_id"] not in allowed:
                    continue
            elif allowed is not None and row["parent_id"] not in allowed:
                continue
            entry = candidates.setdefault(
                row["lexical_id"],
                {
                    "meta": row,
                    "tf": {},
                },
            )
            entry["tf"][row["term"]] = row["tf"]
        df_by_term: Counter[str] = Counter()
        for entry in candidates.values():
            for term in entry["tf"]:
                df_by_term[term] += 1
        n_docs = float(stats["n"])
        avg_len = float(stats["avg_len"]) or 1.0
        k1 = 1.2
        b = 0.75
        needle = " ".join(query.lower().split())
        scored: list[dict[str, Any]] = []
        for lexical_id, entry in candidates.items():
            meta = entry["meta"]
            length = float(meta["length"]) or 1.0
            score = 0.0
            for term, tf in entry["tf"].items():
                df = df_by_term[term]
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * length / avg_len)
                score += idf * tf * (k1 + 1.0) / denom
            text = meta["text"]
            if len(needle) >= 2 and needle in text.lower():
                score += 4.0
            scored.append(
                {
                    "id": lexical_id,
                    "item_id": meta["parent_id"] if meta["kind"] == "table_row" else lexical_id,
                    "parent_id": meta["parent_id"],
                    "row_index": meta["row_index"],
                    "kind": meta["kind"],
                    "document_id": meta["document_id"],
                    "text": text,
                    "score": score,
                }
            )
        scored.sort(key=lambda row: row["score"], reverse=True)
        selected: list[dict[str, Any]] = []
        rows_per_parent: Counter[str] = Counter()
        for row in scored:
            if row["kind"] == "table_row":
                if rows_per_parent[row["parent_id"]] >= 3:
                    continue
                rows_per_parent[row["parent_id"]] += 1
            selected.append(row)
            if len(selected) >= top_k:
                break
        return selected

    def cached_vector(self, fingerprint: str, kind: str) -> list[float] | None:
        row = self.one("SELECT vector FROM vector_cache WHERE fingerprint=? AND kind=?", (fingerprint, kind))
        if not row:
            return None
        try:
            vector = json.loads(row["vector"])
        except (TypeError, ValueError):
            return None
        return vector if isinstance(vector, list) else None

    def put_cached_vector(self, fingerprint: str, kind: str, vector: list[float]) -> None:
        self.execute(
            "INSERT OR REPLACE INTO vector_cache (fingerprint,kind,vector) VALUES (?,?,?)",
            (fingerprint, kind, json.dumps(vector)),
        )


class ChromaVectorIndex:
    """Chroma-backed vector storage with separate text/image collections."""

    def __init__(self, path: Path, model: str, *, existing: bool = False):
        if existing and not (path / "chroma.sqlite3").is_file():
            raise RuntimeError("Frozen Chroma index is unavailable")
        path.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.lock = threading.RLock()
        self.chroma = chromadb.PersistentClient(path=str(path))
        self.stores: dict[str, ChromaVectorStore] = {}
        for name in ("text", "image"):
            if existing:
                collection = self.chroma.get_collection(f"robotics_{name}")
            else:
                collection = self.chroma.get_or_create_collection(
                    f"robotics_{name}", metadata={"hnsw:space": "cosine", "embedding_model": model}
                )
            if (collection.metadata or {}).get("embedding_model") != model:
                raise RuntimeError("Existing collection uses a different embedding model; use a new ROBOTICS_INDEX_DIR")
            self.stores[name] = ChromaVectorStore(chroma_collection=collection)

    @staticmethod
    def _store_name(kind: str) -> str:
        return "image" if kind == "image" else "text"

    def exists(self, kind: str, item_id: str) -> bool:
        with self.lock:
            return bool(self.stores[self._store_name(kind)]._collection.get(ids=[item_id], include=[])["ids"])

    def get_vector(self, kind: str, item_id: str) -> list[float] | None:
        with self.lock:
            result = self.stores[self._store_name(kind)]._collection.get(ids=[item_id], include=["embeddings"])
        embeddings = result.get("embeddings")
        if embeddings is None or len(embeddings) == 0:
            return None
        embedding = embeddings[0]
        try:
            return [float(value) for value in embedding]
        except (TypeError, ValueError):
            return None

    def upsert(self, kind: str, item_id: str, text: str, vector: list[float], metadata: dict[str, Any]) -> None:
        store_name = self._store_name(kind)
        with self.lock:
            store = self.stores[store_name]
            # ChromaVectorStore.add uses add, not upsert. Delete first for changed embeddings.
            store.delete_nodes([item_id])
            node = TextNode(id_=item_id, text=text, embedding=vector, metadata=metadata)
            store.add([node])

    def delete(self, kind: str, item_ids: list[str]) -> None:
        if not item_ids:
            return
        with self.lock:
            self.stores[self._store_name(kind)].delete_nodes(item_ids)

    def query(
        self,
        kind: str,
        vector: list[float],
        top_k: int,
        document_ids: list[str] | None,
        item_ids: list[str] | None,
    ) -> list[tuple[str, float]]:
        filters = []
        if document_ids:
            filters.append(MetadataFilter(key="source_document_id", value=document_ids, operator=FilterOperator.IN))
        if item_ids is not None:
            if not item_ids:
                return []
            filters.append(MetadataFilter(key="item_id", value=item_ids, operator=FilterOperator.IN))
        query = VectorStoreQuery(
            query_embedding=vector,
            similarity_top_k=top_k,
            filters=MetadataFilters(filters=filters) if filters else None,
        )
        with self.lock:
            result = self.stores[self._store_name(kind)].query(query)
        return list(zip(result.ids or [], result.similarities or []))
