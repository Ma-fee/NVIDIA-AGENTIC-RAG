# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request-local state for the QA builder tools."""

from __future__ import annotations

import contextvars
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import QASample


@dataclass
class QABuilderSession:
    """State shared by the chunk tools during one QA builder run."""

    output_directory: Path
    max_candidates: int
    seen_chunks: dict[str, dict[str, Any]]
    questions: list[dict[str, Any]]

    @classmethod
    def create(cls, output_directory: str, max_candidates: int) -> QABuilderSession:
        path = Path(output_directory).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return cls(path, max_candidates, {}, [])

    def record_chunks(self, chunks: list[dict[str, Any]]) -> None:
        for chunk in chunks:
            chunk_id = chunk.get("id")
            if isinstance(chunk_id, str) and chunk_id:
                self.seen_chunks[chunk_id] = chunk

    def emit(self, question: str, answer: str, evidence_chunk_ids: list[str]) -> dict[str, Any]:
        question = question.strip()
        answer = answer.strip()
        evidence_chunk_ids = list(dict.fromkeys(item.strip() for item in evidence_chunk_ids if item.strip()))
        if not question or not answer:
            raise ValueError("question and answer must not be blank")
        if not evidence_chunk_ids:
            raise ValueError("at least one evidence chunk ID is required")
        missing = sorted(set(evidence_chunk_ids) - self.seen_chunks.keys())
        if missing:
            raise ValueError(f"evidence chunk IDs were not returned during this run: {', '.join(missing)}")
        normalized = re.sub(r"\s+", " ", question).casefold()
        if any(item["_normalized_question"] == normalized for item in self.questions):
            raise ValueError("an equivalent question was already submitted")
        if len(self.questions) >= self.max_candidates:
            raise ValueError(f"the configured candidate limit ({self.max_candidates}) has been reached")

        sample = QASample(
            qid=f"qa-{len(self.questions) + 1:06d}",
            question=question,
            answer=answer,
        )
        row = {
            **sample.model_dump(),
            "evidence_chunk_ids": evidence_chunk_ids,
            "_normalized_question": normalized,
        }
        self.questions.append(row)
        self._write()
        return {
            "qid": sample.qid,
            "count": len(self.questions),
            "remaining": self.max_candidates - len(self.questions),
        }

    def _write(self) -> None:
        topics_path = self.output_directory / "topics.tsv"
        qrels_path = self.output_directory / "qrels.txt"
        dataset_path = self.output_directory / "dataset.json"

        with topics_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
            writer.writerow(("qid", "question", "answer"))
            for row in self.questions:
                writer.writerow((row["qid"], row["question"], row["answer"]))

        with qrels_path.open("w", encoding="utf-8") as handle:
            for row in self.questions:
                for chunk_id in row["evidence_chunk_ids"]:
                    handle.write(f"{row['qid']} Q0 {chunk_id} 1\n")

        metadata = {
            "schema_version": 1,
            "status": "pending_review",
            "sample_count": len(self.questions),
            "topics": "topics.tsv",
            "qrels": "qrels.txt",
        }
        with dataset_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2)
            handle.write("\n")


def new_session(output_directory: str, max_candidates: int) -> QABuilderSession:
    return QABuilderSession.create(output_directory, max_candidates)


_current_session: contextvars.ContextVar[QABuilderSession | None] = contextvars.ContextVar(
    "qa_builder_session", default=None
)


def set_session(session: QABuilderSession) -> contextvars.Token[QABuilderSession | None]:
    return _current_session.set(session)


def reset_session(token: contextvars.Token[QABuilderSession | None]) -> None:
    _current_session.reset(token)


def get_session() -> QABuilderSession:
    session = _current_session.get()
    if session is None:
        raise RuntimeError("QA builder tool called outside an active QA builder run")
    return session
