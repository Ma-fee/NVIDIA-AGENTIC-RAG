# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""File outputs for reviewable QA datasets produced from LangGraph state."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def output_directory(base_directory: str | Path, session_id: str | None, *, reject_symlinks: bool = False) -> Path:
    """Resolve a session output directory; games reject symlink ancestors before creating anything."""
    path = Path(base_directory).expanduser()
    if reject_symlinks and any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError("game output directory cannot contain symlinks")
    if session_id is not None:
        session_key = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
        path = path / f"session-{session_key}"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def write_dataset(
    directory: Path,
    questions: list[dict[str, Any]],
    rejected_questions: list[dict[str, Any]] | None = None,
    *,
    game_artifacts: bool = False,
) -> None:
    """Write accepted QA and separately retain rejected questions with declared evidence."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    topics_path = directory / "topics.tsv"
    qrels_path = directory / "qrels.txt"
    dataset_path = directory / "dataset.json"

    def open_output(path: Path, *, newline: str | None = None):
        if rejected_questions is None:  # Existing checkpoint-backed Builder output behavior.
            return path.open("w", encoding="utf-8", newline=newline)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        return os.fdopen(descriptor, "w", encoding="utf-8", newline=newline)

    if rejected_questions is not None and directory.is_symlink():
        raise ValueError("game output directory cannot be a symlink")
    with open_output(topics_path, newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(("qid", "question", "answer"))
        for row in questions:
            writer.writerow((row["qid"], row["question"], row["answer"]))

    with open_output(qrels_path) as handle:
        for row in questions:
            for chunk_id in row["evidence_chunk_ids"]:
                handle.write(f"{row['qid']} Q0 {chunk_id} 1\n")

    rejected_path = directory / "rejected_questions.json"
    metadata = {
        "schema_version": 1,
        "status": "pending_review",
        "sample_count": len(questions),
        "topics": "topics.tsv",
        "qrels": "qrels.txt",
    }
    if rejected_questions is not None:
        with open_output(rejected_path) as handle:
            json.dump(rejected_questions, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        metadata.update(rejected_sample_count=len(rejected_questions), rejected_questions=rejected_path.name)
    if game_artifacts:
        metadata.update(
            schema_version=3,
            game="game.json",
            game_result="game_result.json",
            challenges="challenges/",
            attempts="attempts/",
            challenge_reports="challenge_reports/",
            curriculum="curriculum.json",
        )
    with open_output(dataset_path) as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
