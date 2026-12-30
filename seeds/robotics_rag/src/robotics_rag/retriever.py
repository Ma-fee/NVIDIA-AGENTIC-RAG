# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-process read-only SQLite BM25, TOC/section navigation, and optional Chroma hybrid retriever."""

import json
import math
import re
import shutil
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*|[\u3400-\u9fff]+", re.UNICODE)
_CODE_SPLIT_RE = re.compile(r"[-_./]+")
_TAG_RE = re.compile(r"<[^>]+>")
_RRF_K = 60


def tokenize(text: str) -> list[str]:
    """Tokenize technical part numbers/words and CJK unigrams/bigrams."""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        token = match.group(0)
        if token[0].isascii():
            tokens.append(token)
            if any(sep in token for sep in "-_./"):
                for part in _CODE_SPLIT_RE.split(token):
                    if len(part) >= 2 and part != token:
                        tokens.append(part)
        else:
            tokens.extend(token)
            if len(token) >= 2:
                tokens.extend(token[i : i + 2] for i in range(len(token) - 1))
    return tokens


class _SimpleTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[str] = []
        self._cells: list[str] | None = None
        self._buf: list[str] | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        del attrs
        t = tag.lower()
        if t == "tr":
            self._finish_row()
            self._cells = []
        elif t in {"td", "th"}:
            self._finish_cell()
            if self._cells is None:
                self._cells = []
            self._buf = []
        elif t == "br" and self._buf is not None:
            self._buf.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"td", "th"}:
            self._finish_cell()
        elif t == "tr":
            self._finish_row()

    def handle_data(self, data: str) -> None:
        if self._buf is not None:
            self._buf.append(data)

    def _finish_cell(self) -> None:
        if self._buf is not None:
            if self._cells is None:
                self._cells = []
            self._cells.append(" ".join("".join(self._buf).split()))
            self._buf = None

    def _finish_row(self) -> None:
        self._finish_cell()
        if self._cells and any(self._cells):
            self.rows.append(" | ".join(self._cells))
        self._cells = None


def flatten_text(text: str, kind: str) -> str:
    if kind == "table" and "<table" in text.lower():
        parser = _SimpleTableParser()
        try:
            parser.feed(text)
            parser.close()
            parser._finish_row()
            if parser.rows:
                return "\n".join(parser.rows)
        except Exception:  # noqa: BLE001
            pass
    return " ".join(_TAG_RE.sub(" ", text).split()) if kind == "table" else text


def _extract_occurrences(raw: object) -> tuple[list[int], list[str]]:
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        parsed = []
    items = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
    pages: set[int] = set()
    sections: list[str] = []
    for occ in items:
        if not isinstance(occ, dict):
            continue
        for node in (occ, occ.get("primary"), *(occ.get("sources") or [])):
            if not isinstance(node, dict):
                continue
            page = node.get("pdf_page")
            if isinstance(page, int):
                pages.add(page)
            sec = node.get("section_id")
            if isinstance(sec, str) and sec and sec not in sections:
                sections.append(sec)
    return sorted(pages), sections


class CorpusRetriever:
    """Direct in-process reader over frozen /corpus/catalog.sqlite3 and optional /corpus/chroma."""

    def __init__(
        self,
        corpus_root: Path,
        *,
        scratch_root: Path = Path("/scratch/retrieval"),
        embedding_model: str = "",
        base_url: str = "",
        api_key: str = "",
        max_chunk_chars: int = 12000,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.corpus_root = corpus_root.resolve()
        self.db_path = self.corpus_root / "catalog.sqlite3"
        if not self.db_path.is_file():
            raise RuntimeError(f"frozen corpus catalog is missing at {self.db_path}")
        self.scratch_root = scratch_root
        self.embedding_model = embedding_model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.max_chunk_chars = max_chunk_chars
        self.http_transport = http_transport
        docs_meta = self.corpus_root / "documents.json"
        self.documents_meta: dict[str, Any] = json.loads(docs_meta.read_text()) if docs_meta.is_file() else {}
        self._chroma_collection = None

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"{self.db_path.as_uri()}?immutable=1", uri=True, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def _has_table(self, db: sqlite3.Connection, name: str) -> bool:
        row = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
        return row is not None

    def list_documents(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            doc_ids = [
                row["document_id"]
                for row in db.execute("SELECT document_id FROM index_status WHERE status='ready' ORDER BY document_id")
            ]
        return [
            {
                "document_id": doc_id,
                "title": self.documents_meta.get(doc_id, {}).get("title", doc_id),
                "category": self.documents_meta.get(doc_id, {}).get("category", "robotics"),
                "pages": self.documents_meta.get(doc_id, {}).get("pages"),
            }
            for doc_id in doc_ids
        ]

    def list_sections(self, document_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            if not db.execute(
                "SELECT 1 FROM index_status WHERE document_id=? AND status='ready'", (document_id,)
            ).fetchone():
                return []
            has_occ = any(col[1] == "occurrences" for col in db.execute("PRAGMA table_info(items)").fetchall())
            if not has_occ:
                return []
            rows = db.execute(
                "SELECT occurrences FROM items WHERE document_id=? AND kind IN ('text','table')", (document_id,)
            ).fetchall()
        sections: dict[str, dict[str, Any]] = {}
        for row in rows:
            try:
                occs = json.loads(row["occurrences"]) if isinstance(row["occurrences"], str) else row["occurrences"]
            except ValueError:
                continue
            for occ in occs if isinstance(occs, list) else [occs]:
                if not isinstance(occ, dict):
                    continue
                for node in (occ, occ.get("primary"), *(occ.get("sources") or [])):
                    if not isinstance(node, dict):
                        continue
                    sec_id = node.get("section_id")
                    if not isinstance(sec_id, str) or not sec_id:
                        continue
                    entry = sections.setdefault(
                        sec_id,
                        {
                            "id": sec_id,
                            "number": sec_id.removeprefix("sec:"),
                            "title": node.get("subheading") or sec_id,
                            "parent_id": sec_id.rsplit(".", 1)[0] if "." in sec_id else None,
                            "pages": set(),
                        },
                    )
                    if isinstance(node.get("pdf_page"), int):
                        entry["pages"].add(node["pdf_page"])
        return [{**sec, "pages": sorted(sec["pages"])} for sec in sections.values()]

    def read_section_chunks(
        self,
        document_id: str,
        section_id: str,
        *,
        offset: int = 0,
        limit: int = 12,
        include_descendants: bool = True,
    ) -> dict[str, Any]:
        all_sections = self.list_sections(document_id)
        target_ids = {section_id}
        if include_descendants:
            while True:
                expanded = target_ids | {sec["id"] for sec in all_sections if sec.get("parent_id") in target_ids}
                if expanded == target_ids:
                    break
                target_ids = expanded
        with closing(self._connect()) as db:
            has_occ = any(col[1] == "occurrences" for col in db.execute("PRAGMA table_info(items)").fetchall())
            cols = "id, document_id, kind, text" + (", occurrences" if has_occ else "")
            rows = db.execute(
                f"SELECT {cols} FROM items WHERE document_id=? AND kind IN ('text','table')",
                (document_id,),
            ).fetchall()
        matched = []
        for row in rows:
            pages, sec_ids = _extract_occurrences(row["occurrences"]) if has_occ else ([], [])
            if not target_ids or any(sec in target_ids for sec in sec_ids):
                matched.append(
                    {
                        "id": row["id"],
                        "document_id": row["document_id"],
                        "kind": row["kind"],
                        "pages": pages,
                        "section_ids": sec_ids,
                        "text": row["text"][: self.max_chunk_chars],
                    }
                )
        sliced = matched[max(0, offset) : max(0, offset) + max(1, min(limit, 50))]
        return {
            "document_id": document_id,
            "section_id": section_id,
            "total": len(matched),
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(sliced) < len(matched),
            "chunks": sliced,
        }

    def _lexical_bm25(
        self,
        query: str,
        top_k: int,
        *,
        document_id: str | None = None,
        exclude_ids: set[str] = frozenset(),
    ) -> list[tuple[str, float]]:
        terms = list(dict.fromkeys(tokenize(query)))[:64]
        if not terms:
            return []
        needle = " ".join(query.lower().split())
        with closing(self._connect()) as db:
            ready = [
                row[0]
                for row in db.execute("SELECT document_id FROM index_status WHERE status='ready'").fetchall()
                if document_id is None or row[0] == document_id
            ]
            if not ready:
                return []
            if self._has_table(db, "lexical_postings") and self._has_table(db, "lexical_docs"):
                count_row = db.execute("SELECT COUNT(*) AS n, AVG(length) AS avg_len FROM lexical_docs").fetchone()
                if count_row and count_row["n"]:
                    return self._bm25_from_postings(db, terms, needle, ready, top_k, exclude_ids)
            return self._bm25_from_items(db, terms, needle, ready, top_k, exclude_ids)

    @staticmethod
    def _bm25_from_postings(
        db: sqlite3.Connection,
        terms: list[str],
        needle: str,
        ready_docs: list[str],
        top_k: int,
        exclude_ids: set[str],
    ) -> list[tuple[str, float]]:
        docs_ph = ",".join("?" for _ in ready_docs)
        stats = db.execute(
            f"SELECT COUNT(*) AS n, AVG(length) AS avg_len FROM lexical_docs WHERE document_id IN ({docs_ph})",
            tuple(ready_docs),
        ).fetchone()
        if not stats or not stats["n"]:
            return []
        terms_ph = ",".join("?" for _ in terms)
        rows = db.execute(
            f"""SELECT p.term, p.item_id AS lexical_id, p.tf, d.kind, d.parent_id, d.text, d.length
                FROM lexical_postings p JOIN lexical_docs d ON d.item_id = p.item_id
                WHERE p.term IN ({terms_ph}) AND d.document_id IN ({docs_ph})""",
            (*terms, *ready_docs),
        ).fetchall()
        candidates: dict[str, dict[str, Any]] = {}
        for row in rows:
            canonical = row["parent_id"] if row["kind"] == "table_row" else row["lexical_id"]
            if canonical in exclude_ids:
                continue
            entry = candidates.setdefault(row["lexical_id"], {"meta": row, "canonical": canonical, "tf": {}})
            entry["tf"][row["term"]] = row["tf"]
        df = Counter(term for entry in candidates.values() for term in entry["tf"])
        n_docs = float(stats["n"])
        avg_len = float(stats["avg_len"] or 1.0)
        best_by_item: dict[str, float] = {}
        for entry in candidates.values():
            meta = entry["meta"]
            length = float(meta["length"] or 1.0)
            score = 0.0
            for term, tf in entry["tf"].items():
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / avg_len))
            if len(needle) >= 2 and needle in meta["text"].lower():
                score += 4.0
            canonical = entry["canonical"]
            best_by_item[canonical] = max(best_by_item.get(canonical, -1.0), score)
        return sorted(best_by_item.items(), key=lambda pair: pair[1], reverse=True)[:top_k]

    @staticmethod
    def _bm25_from_items(
        db: sqlite3.Connection,
        terms: list[str],
        needle: str,
        ready_docs: list[str],
        top_k: int,
        exclude_ids: set[str],
    ) -> list[tuple[str, float]]:
        docs_ph = ",".join("?" for _ in ready_docs)
        rows = db.execute(
            f"SELECT id, kind, text FROM items WHERE document_id IN ({docs_ph}) AND kind IN ('text','table')",
            tuple(ready_docs),
        ).fetchall()
        tokenized = []
        df: Counter[str] = Counter()
        for row in rows:
            if row["id"] in exclude_ids:
                continue
            flat = flatten_text(row["text"], row["kind"])
            toks = tokenize(flat)
            counts = Counter(toks)
            for term in terms:
                if term in counts:
                    df[term] += 1
            tokenized.append((row["id"], flat, counts, max(1, len(toks))))
        if not tokenized:
            return []
        n_docs = float(len(tokenized))
        avg_len = sum(item[3] for item in tokenized) / n_docs
        scored: list[tuple[str, float]] = []
        for item_id, flat, counts, length in tokenized:
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / avg_len))
            if len(needle) >= 2 and needle in flat.lower():
                score += 4.0
            if score > 0.0:
                scored.append((item_id, score))
        return sorted(scored, key=lambda pair: pair[1], reverse=True)[:top_k]

    def _ensure_chroma_collection(self):
        if self._chroma_collection is not None:
            return self._chroma_collection
        source_chroma = self.corpus_root / "chroma"
        if not self.embedding_model or not (source_chroma / "chroma.sqlite3").is_file():
            return None
        import chromadb

        self.scratch_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        writable = self.scratch_root / "chroma"
        if not (writable / "chroma.sqlite3").is_file():
            with tempfile.TemporaryDirectory(dir=self.scratch_root) as staging:
                copied = Path(staging) / "chroma"
                shutil.copytree(source_chroma, copied, copy_function=shutil.copyfile)
                copied.chmod(0o700)
                for entry in copied.rglob("*"):
                    entry.chmod(0o700 if entry.is_dir() else 0o600)
                if writable.exists():
                    shutil.rmtree(writable)
                copied.rename(writable)
        client = chromadb.PersistentClient(path=str(writable))
        collection = client.get_collection("robotics_text")
        if (collection.metadata or {}).get("embedding_model") != self.embedding_model:
            raise RuntimeError("frozen Chroma collection embedding_model mismatch")
        self._chroma_collection = collection
        return collection

    async def _dense_query(
        self,
        query: str,
        top_k: int,
        *,
        document_id: str | None = None,
        exclude_ids: set[str] = frozenset(),
    ) -> list[tuple[str, float]]:
        collection = self._ensure_chroma_collection()
        if collection is None or not self.base_url:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        async with httpx.AsyncClient(
            timeout=60.0, trust_env=False, follow_redirects=False, transport=self.http_transport
        ) as client:
            resp = await client.post(
                f"{self.base_url}/embeddings",
                headers=headers,
                json={"model": self.embedding_model, "input": [query]},
            )
            resp.raise_for_status()
            vector = resp.json()["data"][0]["embedding"]
        where = {"source_document_id": document_id} if document_id else None
        raw = collection.query(query_embeddings=[vector], n_results=top_k + len(exclude_ids), where=where)
        ids = (raw.get("ids") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]
        pairs = []
        for item_id, dist in zip(ids, distances):
            if item_id not in exclude_ids:
                pairs.append((str(item_id), 1.0 - float(dist)))
        return pairs[:top_k]

    def _load_chunks_by_ids(self, item_ids: list[str]) -> list[dict[str, Any]]:
        if not item_ids:
            return []
        with closing(self._connect()) as db:
            has_occ = any(col[1] == "occurrences" for col in db.execute("PRAGMA table_info(items)").fetchall())
            cols = "i.id, i.document_id, i.kind, i.text" + (", i.occurrences" if has_occ else "")
            ph = ",".join("?" for _ in item_ids)
            rows = {
                row["id"]: row
                for row in db.execute(
                    f"""SELECT {cols} FROM items i
                        JOIN index_status s ON s.document_id = i.document_id
                        WHERE i.id IN ({ph}) AND i.kind IN ('text','table') AND s.status = 'ready'""",
                    tuple(item_ids),
                ).fetchall()
            }
        chunks = []
        for item_id in item_ids:
            row = rows.get(item_id)
            if row is None:
                continue
            pages, sec_ids = _extract_occurrences(row["occurrences"]) if has_occ else ([], [])
            chunks.append(
                {
                    "id": row["id"],
                    "document_id": row["document_id"],
                    "kind": row["kind"],
                    "pages": pages,
                    "section_ids": sec_ids,
                    "text": row["text"][: self.max_chunk_chars],
                }
            )
        return chunks

    async def search_chunks(
        self,
        query: str,
        *,
        top_k: int = 8,
        ranking: str = "hybrid",
        document_id: str | None = None,
        exclude_chunk_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        if not query.strip():
            return {"chunks": [], "ranking": ranking, "query": query}
        excluded = set(exclude_chunk_ids or ())
        candidate_k = max(top_k * 3, 20)
        use_dense = bool(self.embedding_model) and ranking in {"dense", "hybrid"}
        effective_ranking = ranking if use_dense else "bm25"

        lexical = (
            self._lexical_bm25(query, candidate_k, document_id=document_id, exclude_ids=excluded)
            if effective_ranking in {"bm25", "hybrid"}
            else []
        )
        dense = (
            await self._dense_query(query, candidate_k, document_id=document_id, exclude_ids=excluded)
            if use_dense
            else []
        )

        if effective_ranking == "bm25":
            ordered_ids = [item_id for item_id, _ in lexical[:top_k]]
        elif effective_ranking == "dense":
            ordered_ids = [item_id for item_id, _ in dense[:top_k]]
        else:
            lex_rank = {item_id: idx for idx, (item_id, _) in enumerate(lexical, 1)}
            den_rank = {item_id: idx for idx, (item_id, _) in enumerate(dense, 1)}
            fused = []
            for item_id in dict.fromkeys([*den_rank, *lex_rank]):
                score = 0.0
                if item_id in den_rank:
                    score += 1.0 / (_RRF_K + den_rank[item_id])
                if item_id in lex_rank:
                    score += 1.5 / (_RRF_K + lex_rank[item_id])
                fused.append((item_id, score))
            fused.sort(key=lambda pair: pair[1], reverse=True)
            ordered_ids = [item_id for item_id, _ in fused[:top_k]]

        return {
            "operation": "search_chunks",
            "query": query,
            "ranking": effective_ranking,
            "chunks": self._load_chunks_by_ids(ordered_ids),
        }

    def sample_smoke_item(self) -> dict[str, Any] | None:
        with closing(self._connect()) as db:
            row = db.execute(
                """SELECT i.id, i.document_id, i.kind, i.text
                   FROM items i JOIN index_status s ON s.document_id = i.document_id
                   WHERE i.kind IN ('text','table') AND s.status = 'ready'
                   ORDER BY i.id LIMIT 1"""
            ).fetchone()
        return dict(row) if row else None
