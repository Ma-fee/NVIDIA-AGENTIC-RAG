# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable candidate snapshot persistence."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from ...harness.contracts import EVOLUTION_PLACEHOLDER
from ..contracts import CandidatePlan


def _write_exclusive(path: Path, content: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(content)


def save_candidate_snapshot(candidate: CandidatePlan, evolution_root: Path) -> str:
    """Save one candidate as an immutable file snapshot and return its relative path."""
    instructions = candidate.proposal.decision_instructions if candidate.proposal else None
    if not instructions or EVOLUTION_PLACEHOLDER in instructions:
        raise ValueError("decision_instructions must replace <EVOLVE>")
    content_hash = hashlib.sha256(instructions.encode()).hexdigest()
    plan_json = candidate.model_dump_json(indent=2) + "\n"
    plan_hash = hashlib.sha256(plan_json.encode()).hexdigest()
    snapshot_hash = hashlib.sha256(f"{content_hash}:{plan_hash}".encode()).hexdigest()
    candidates_root = evolution_root / "candidates"
    candidates_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = candidates_root / f"candidate-{candidate.case_id}-{snapshot_hash[:16]}"
    directory.mkdir(mode=0o700, exist_ok=False)
    manifest = {
        "version_kind": "file_snapshot",
        "version_id": f"snapshot-{snapshot_hash[:16]}",
        "parent_version": candidate.parent_version,
        "status": "pending_review",
        "component": "retrieval_qa.decision_instructions",
        "placeholder": EVOLUTION_PLACEHOLDER,
        "decision_instructions_sha256": content_hash,
        "candidate_plan_sha256": plan_hash,
        "snapshot_sha256": snapshot_hash,
        "source_failure_event_id": candidate.source_failure_event_id,
        "source_failure_signal": candidate.source_failure_signal,
        "primary_metric": candidate.primary_metric,
        "session_id": candidate.session_id,
        "qa_case_id": candidate.qa_case_id,
    }
    _write_exclusive(directory / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    _write_exclusive(directory / "candidate_plan.json", plan_json)
    _write_exclusive(directory / "decision_instructions.txt", instructions + "\n")
    return str(directory.relative_to(evolution_root))
