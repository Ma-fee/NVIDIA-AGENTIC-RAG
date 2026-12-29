# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exclusive pre-answer commitments and private audit exports for one QA game."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import QuestionChallenge
from .contracts import SamplingPlan
from .contracts import SolverProfile


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _private_directory(directory: Path) -> None:
    if any(path.is_symlink() for path in (directory, *directory.parents)):
        raise ValueError("game artifact directory cannot contain symlinks")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not directory.is_dir():
        raise ValueError("game artifact directory must be a directory")


def write_game_artifact(path: Path, content: str, *, require_empty_directory: bool = False) -> None:
    """Never overwrite a previous stage; callers own the private output directory."""
    _private_directory(path.parent)
    if require_empty_directory and any(path.parent.iterdir()):
        raise FileExistsError("game output directory must be empty")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


@dataclass(frozen=True)
class ChallengeCommit:
    """Keep canonical bytes, not a mutable nested Pydantic object, as the answer standard."""

    challenge_id: str
    sha256: str
    content: str
    path: Path | None

    @property
    def challenge(self) -> QuestionChallenge:
        self.verify()
        return QuestionChallenge.model_validate(json.loads(self.content)["payload"]["challenge"])

    def verify(self) -> None:
        envelope = json.loads(self.content)
        digest = hashlib.sha256(canonical_json(envelope["payload"]).encode("utf-8")).hexdigest()
        if digest != self.sha256 or envelope["sha256"] != digest:
            raise ValueError("challenge commitment hash mismatch")
        if self.path is not None:
            if any(path.is_symlink() for path in (self.path, *self.path.parents)) or not self.path.is_file():
                raise ValueError("challenge commitment must be a regular file")
            with self.path.open("rb") as stream:
                raw = stream.read(len(self.content.encode("utf-8")) + 1)
            if raw != self.content.encode("utf-8"):
                raise ValueError("challenge commitment has changed")


def commit_challenge(
    challenge: QuestionChallenge,
    solver: SolverProfile,
    *,
    turn_id: int,
    parent_challenge_id: str | None,
    directory: Path | None,
    observed_chunks: dict[str, Any],
    sampling_plan: SamplingPlan | None = None,
) -> ChallengeCommit:
    """Commit the proposal and evidence hashes BEFORE invoking the Solver; never store tool text here."""
    payload = {
        "schema_version": 2,
        "turn_id": turn_id,
        "sampling_plan": (sampling_plan or SamplingPlan()).model_dump(mode="json"),
        "parent_challenge_id": parent_challenge_id,
        "challenge": challenge.model_dump(mode="json"),
        "solver": solver.model_dump(mode="json"),
        "reference_content_sha256": {
            ref: hashlib.sha256(observed_chunks[ref]["text"].encode("utf-8")).hexdigest()
            for ref in challenge.reference_chunk_ids
        },
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    challenge_id = f"challenge-{digest[:16]}"
    content = canonical_json({"challenge_id": challenge_id, "sha256": digest, "payload": payload})
    path = directory / "challenges" / f"{challenge_id}.json" if directory is not None else None
    if path is not None:
        write_game_artifact(path, content)
    return ChallengeCommit(challenge_id, digest, content, path)
