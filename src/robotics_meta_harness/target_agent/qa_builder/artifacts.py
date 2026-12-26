# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""File outputs for reviewable QA datasets produced from LangGraph state."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def output_directory(base_directory: str | Path, session_id: str | None) -> Path:
    """Resolve the pending-review directory for one optional checkpoint thread."""
    path = Path(base_directory).expanduser()
    if session_id is not None:
        session_key = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
        path = path / f"session-{session_key}"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def write_dataset(directory: Path, questions: list[dict[str, Any]]) -> None:
    """Write the accepted candidates currently stored in LangGraph state."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    topics_path = directory / "topics.tsv"
    qrels_path = directory / "qrels.txt"
    dataset_path = directory / "dataset.json"

    with topics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(("qid", "question", "answer"))
        for row in questions:
            writer.writerow((row["qid"], row["question"], row["answer"]))

    with qrels_path.open("w", encoding="utf-8") as handle:
        for row in questions:
            for chunk_id in row["evidence_chunk_ids"]:
                handle.write(f"{row['qid']} Q0 {chunk_id} 1\n")

    metadata = {
        "schema_version": 1,
        "status": "pending_review",
        "sample_count": len(questions),
        "topics": "topics.tsv",
        "qrels": "qrels.txt",
    }
    with dataset_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
