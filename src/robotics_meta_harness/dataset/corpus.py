# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-owned evidence, review bank and explicit, non-overwriting benchmark publication."""

import json
import sqlite3
from contextlib import closing
from typing import Annotated

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import StringConstraints

from robotics_meta_harness.common.corpus import corpus_identity
from robotics_meta_harness.common.corpus import corpus_path
from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.common.storage import digest
from robotics_meta_harness.evaluation.cases import Case
from robotics_meta_harness.evaluation.cases import normalize_question

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: Text
    reference_answer: Text
    capability: Text
    family: Text = Field(description="Shared topic identifier for paraphrases and variants of the same task")
    quotes: dict[Text, Text] = Field(min_length=1, description="Observed chunk ID to exact supporting passage")


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    answerable: bool
    grounded: bool
    complete: bool
    unambiguous: bool
    realistic: bool
    feedback: Text

    @property
    def passed(self) -> bool:
        return self.answerable and self.grounded and self.complete and self.unambiguous and self.realistic


def encode(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


class Corpus:
    def __init__(self, root: str):
        path = corpus_path(root)
        self.identity = corpus_identity(path)
        self.uri = (path / "catalog.sqlite3").as_uri() + "?immutable=1&mode=ro"
        self.documents = json.loads((path / "documents.json").read_bytes())
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            ready = {row[0] for row in db.execute("SELECT document_id FROM index_status WHERE status='ready'")}
        if (
            not ready
            or set(self.documents) != ready
            or any(
                not isinstance(doc.get("category"), str) or not doc["category"].strip()
                for doc in self.documents.values()
            )
        ):
            raise BoundaryError("stage a category for every ready document")

    def evidence(self, ids) -> dict:
        result = {}
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            for key in ids:
                row = db.execute(
                    "SELECT document_id, kind, text, occurrences FROM items WHERE id=? AND kind IN ('text','table')",
                    (key,),
                ).fetchone()
                if not row or row[0] not in self.documents or not row[2].strip():
                    raise BoundaryError("unknown evidence in frozen corpus")
                document, kind, text, occurrences = row
                locations = json.loads(occurrences)
                result[key] = {
                    "document_id": document,
                    "category": self.documents[document]["category"],
                    "kind": kind,
                    "text": text[:12000],  # Same visible evidence window as the trusted evaluator.
                    "sections": sorted({o["section_id"] for o in locations if o.get("section_id")}),
                    "pages": sorted(
                        {s["pdf_page"] for o in locations for s in o.get("sources", []) if s.get("pdf_page")}
                    ),
                }
        return result

    def record(self, draft: Draft, review: Review) -> dict:
        evidence = self.evidence(draft.quotes)
        if not review.passed or any(quote not in evidence[key]["text"] for key, quote in draft.quotes.items()):
            raise BoundaryError("unsupported quote or failed review")
        for entry in evidence.values():
            entry["text_digest"] = digest(normalize_question(entry.pop("text")).encode())
        case = Case(
            case_id=digest(normalize_question(draft.question).encode()),
            question=draft.question,
            reference_answer=draft.reference_answer,
            reference_chunk_ids=sorted(evidence),
            group=draft.capability,
        )
        return {
            "status": "pending_review",
            "corpus_digest": self.identity,
            "case": case.model_dump(),
            "evidence": evidence,
            "family": draft.family,
            "quotes": draft.quotes,
            "review": review.model_dump(),
        }
