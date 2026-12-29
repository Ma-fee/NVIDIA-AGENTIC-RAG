# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable RSI snapshots, append-only ledger, and host-only version activation."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from datetime import UTC
from datetime import datetime
from pathlib import Path
from typing import Any

from robotics_meta_harness.target_agent.retrieval_qa.active_version import load_promoted_instructions

from ..meta_harness.contracts import CandidatePlan
from ..meta_harness.contracts import PromotionDecision
from ..meta_harness.contracts import WorkbenchError
from ..meta_harness.runtime.active_records import write_promoted_record
from .workspace import LAYER_FILES
from .workspace import LAYER_NAMES
from .workspace import layer_hashes
from .workspace import layer_instructions


def _ensure_private_directory(path: Path) -> None:
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise WorkbenchError("RSI artifact path cannot contain symlinks")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.is_dir():
        raise WorkbenchError("RSI artifact path must be a directory")


def write_private(path: Path, content: str, *, append: bool = False) -> None:
    _ensure_private_directory(path.parent)
    if path.is_symlink():
        raise WorkbenchError("RSI artifact cannot be a symlink")
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW
    flags |= os.O_APPEND if append else os.O_EXCL
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "a" if append else "w", encoding="utf-8") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def append_ledger(path: Path, entry: dict[str, Any]) -> None:
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        **entry,
    }
    write_private(path, json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n", append=True)


def _candidate_plan(
    *,
    case_id: str,
    session_id: str,
    parent_version: str,
    layers: dict[str, str],
    primary_layer: str,
) -> CandidatePlan:
    instructions = layer_instructions(layers)
    return CandidatePlan.model_validate(
        {
            "case_id": case_id,
            "session_id": session_id,
            "decision": "propose",
            "rationale": "Single-layer SearchEvo-style harness update from practice evaluation.",
            "proposal": {
                "finding_number": 1,
                "target_symbols": ["RetrievalQARunner.run"],
                "change": f"Edit {primary_layer} {LAYER_NAMES[primary_layer]}.",
                "hypothesis": "The single-layer edit improves practice answer success without added faults.",
                "trial": {
                    "surface": "retrieval-qa",
                    "comparison": "Compare the candidate with the active harness on host practice cases.",
                    "metric": "reference_citation_recall",
                    "reject_if": "No gain, regression, operational fault, or non-single-layer edit.",
                },
                "decision_instructions": instructions,
            },
            "parent_version": parent_version,
            "primary_metric": "reference_citation_recall",
            "target_context": [],
        }
    )


def save_rsi_snapshot(
    evolution_root: Path,
    *,
    case_id: str,
    session_id: str,
    parent_version: str,
    layers: dict[str, str],
    primary_layer: str,
    round_number: int,
) -> tuple[str, Path]:
    """Save a candidate snapshot compatible with the existing promoted-version loader."""
    if primary_layer not in LAYER_FILES:
        raise WorkbenchError("RSI primary layer is invalid")
    instructions = layer_instructions(layers)
    plan = _candidate_plan(
        case_id=case_id,
        session_id=session_id,
        parent_version=parent_version,
        layers=layers,
        primary_layer=primary_layer,
    )
    plan_json = json.dumps(plan.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
    instructions_hash = hashlib.sha256(instructions.encode("utf-8")).hexdigest()
    plan_hash = hashlib.sha256(plan_json.encode("utf-8")).hexdigest()
    snapshot_hash = hashlib.sha256(f"{instructions_hash}:{plan_hash}".encode()).hexdigest()
    version_id = f"snapshot-{snapshot_hash[:16]}"
    candidates = evolution_root / "candidates"
    _ensure_private_directory(candidates)
    directory = candidates / f"candidate-{case_id}-{snapshot_hash[:16]}"
    directory.mkdir(mode=0o700, exist_ok=False)
    manifest = {
        "version_kind": "file_snapshot",
        "version_id": version_id,
        "parent_version": parent_version,
        "status": "pending_review",
        "component": "retrieval_qa.decision_instructions",
        "placeholder": "<EVOLVE>",
        "decision_instructions_sha256": instructions_hash,
        "candidate_plan_sha256": plan_hash,
        "snapshot_sha256": snapshot_hash,
        "source_failure_event_id": "unbound",
        "source_failure_signal": None,
        "primary_metric": "reference_citation_recall",
        "session_id": session_id,
        "qa_case_id": None,
        "rsi_round": round_number,
        "rsi_primary_layer": primary_layer,
        "rsi_layer_sha256": layer_hashes(layers),
    }
    write_private(directory / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    write_private(directory / "candidate_plan.json", plan_json)
    write_private(directory / "decision_instructions.txt", instructions + "\n")
    workspace = directory / "workspace"
    workspace.mkdir(mode=0o700)
    for layer, filename in LAYER_FILES.items():
        write_private(workspace / filename, str(layers[layer]).strip() + "\n")
    return version_id, directory


def _select_active(
    root: Path, version: str, *, expected_version: str, prepare: Callable[[], None] | None = None
) -> None:
    active = root / "active"
    _ensure_private_directory(active)
    if (active / "current.json").is_symlink():
        raise WorkbenchError("active version pointer cannot be a symlink")
    descriptor = os.open(active / "release.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "rb+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pointer = active / "current.json"
        if pointer.is_symlink():
            raise WorkbenchError("active version pointer cannot be a symlink")
        if pointer.exists():
            try:
                current = json.loads(pointer.read_text(encoding="utf-8"))["version_id"]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise WorkbenchError("active version pointer is invalid") from exc
        else:
            current = "placeholder-0"
        if current != expected_version:
            raise WorkbenchError("active version changed since the release decision")
        if prepare is not None:
            prepare()
        with tempfile.NamedTemporaryFile(mode="w", dir=active, encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                os.chmod(temporary, 0o600)
                json.dump({"version_id": version}, stream)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
                temporary.replace(active / "current.json")
            finally:
                temporary.unlink(missing_ok=True)


def _promote_rsi_version(
    evolution_root: Path,
    *,
    case_id: str,
    candidate_version_id: str,
    parent_version: str,
    baseline_metrics: dict[str, float | int],
    candidate_metrics: dict[str, float | int],
    round_number: int,
    approve: bool = False,
) -> PromotionDecision:
    if approve is not True:
        raise WorkbenchError("explicit host approval is required for promotion")
    decision = PromotionDecision(
        case_id=case_id,
        candidate_version_id=candidate_version_id,
        parent_version=parent_version,
        status="promoted",
        baseline_metrics={"practice": {key: float(value) for key, value in baseline_metrics.items()}},
        candidate_metrics={"practice": {key: float(value) for key, value in candidate_metrics.items()}},
        reasons=["Host explicitly approved the candidate after independent review."],
        trial_report_id=f"rsi-round-{round_number}-{candidate_version_id}",
    )

    def prepare() -> None:
        record = write_promoted_record(decision, evolution_root)
        load_promoted_instructions(evolution_root, candidate_version_id, record)

    _select_active(evolution_root, candidate_version_id, expected_version=parent_version, prepare=prepare)
    return decision


def rollback_active_version(
    evolution_root: Path,
    *,
    version: str,
    case_id: str,
    reason: str,
) -> PromotionDecision:
    record_path = evolution_root / "active" / "promotions" / f"{version}.json"
    if record_path.is_symlink() or not record_path.is_file():
        raise WorkbenchError("rollback record is missing")
    promoted = PromotionDecision.model_validate_json(record_path.read_text(encoding="utf-8"))
    if promoted.status != "promoted" or promoted.case_id != case_id:
        raise WorkbenchError("only a case-owned promoted version can roll back to its parent")
    rolled_back = promoted.model_copy(
        update={
            "status": "rolled_back",
            "rollback_to_version": promoted.parent_version,
            "reasons": [*promoted.reasons, f"Host sealed validation rolled back: {reason[:1000]}."],
        }
    )
    rollbacks = evolution_root / "rollbacks"
    _ensure_private_directory(rollbacks)

    def prepare() -> None:
        write_private(rollbacks / f"{version}.json", rolled_back.model_dump_json(indent=2) + "\n")

    _select_active(evolution_root, promoted.parent_version, expected_version=version, prepare=prepare)
    return rolled_back


__all__ = [
    "append_ledger",
    "rollback_active_version",
    "save_rsi_snapshot",
    "write_private",
]
