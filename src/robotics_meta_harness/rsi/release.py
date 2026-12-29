# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only publication of a reviewed RSI session; never registered as an agent tool."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from ..meta_harness.contracts import PromotionDecision
from ..meta_harness.contracts import WorkbenchError
from ..meta_harness.runtime.snapshots import read_snapshot
from .versioning import _promote_rsi_version
from .versioning import save_rsi_snapshot
from .versioning import write_private
from .workspace import changed_layers
from .workspace import layer_hashes
from .workspace import layer_instructions
from .workspace import load_active_layers
from .workspace import read_layers


def _read_private(path: Path) -> Any:
    if any(part.is_symlink() for part in (path, *path.parents)) or not path.is_file():
        raise WorkbenchError("RSI release evidence must be a regular file without symlinks")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise WorkbenchError("RSI release evidence is invalid") from exc


def release_reviewed_session(
    evolution_root: Path,
    session_directory: Path,
    *,
    approve: bool = False,
    evidence_support_verified: bool = False,
) -> PromotionDecision:
    """Publish only a host-reviewed, independently evaluated session.

    This trusted host API is deliberately not a NAT function or Evolver tool.
    The caller must review actual evidence and dataset independence; metrics alone
    cannot establish semantic correctness. The release snapshot preserves the
    evaluated instructions and uses the session's original serving baseline as
    its parent, so rollback does not select a practice-only intermediate.
    """
    if approve is not True or evidence_support_verified is not True:
        raise WorkbenchError("explicit host approval and evidence review are required")
    root = Path(evolution_root).expanduser().absolute()
    session = Path(session_directory).expanduser().absolute()
    if any(part.is_symlink() for part in (root, *root.parents, session, *session.parents)):
        raise WorkbenchError("RSI release paths cannot contain symlinks")
    baseline = _read_private(session / "baseline_practice.json")
    sealed = _read_private(session / "final_sealed.json")
    result = _read_private(session / "result.json")
    ledger_path = session / "evolution_ledger.jsonl"
    if ledger_path.is_symlink() or not ledger_path.is_file():
        raise WorkbenchError("RSI ledger is missing")
    try:
        entries = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
    except (OSError, ValueError) as exc:
        raise WorkbenchError("RSI ledger is invalid") from exc
    if not all(isinstance(item, dict) for item in (baseline, sealed, result)) or not all(
        isinstance(item, dict) for item in entries
    ):
        raise WorkbenchError("RSI release evidence is invalid")
    sealed_entries = [entry for entry in entries if entry.get("event") == "sealed_evaluation"]
    if (
        len(sealed_entries) != 1
        or {k: v for k, v in sealed_entries[0].items() if k not in {"schema_version", "created_at"}} != sealed
    ):
        raise WorkbenchError("RSI sealed report does not match ledger")
    session_id, case_id = sealed.get("session_id"), sealed.get("case_id")
    if not all(
        isinstance(value, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value) for value in (session_id, case_id)
    ):
        raise WorkbenchError("RSI release identity is invalid")
    baseline_version, final_version = baseline.get("version"), sealed.get("final_version")
    practice_hash, sealed_hash = baseline.get("practice_dataset_sha256"), baseline.get("sealed_dataset_sha256")
    if (
        sealed.get("release_protocol") != 1
        or sealed.get("verdict") != "pass"
        or result.get("status") != "completed"
        or result.get("release_status") != "pending_host_approval"
        or result.get("sealed_verdict") != "pass"
        or result.get("baseline_version") != baseline_version
        or result.get("final_version") != final_version
        or sealed.get("baseline_version") != baseline_version
        or sealed.get("practice_dataset_sha256") != practice_hash
        or sealed.get("sealed_dataset_sha256") != sealed_hash
        or not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in (practice_hash, sealed_hash))
        or practice_hash == sealed_hash
        or not isinstance(baseline_version, str)
        or not isinstance(final_version, str)
        or final_version == baseline_version
    ):
        raise WorkbenchError("RSI session is not eligible for release")
    try:
        before, after = sealed["baseline"], sealed["final"]
        before_metrics, after_metrics = before["metrics"], after["metrics"]
        before_judge, after_judge = before["judge"], after["judge"]
        metrics = (
            "reference_citation_recall",
            "answer_success_rate",
            "answer_contract_rate",
            "reference_coverage",
            "citation_validity",
        )
        values = [
            side[metric] for side in (before_metrics, after_metrics) for metric in (*metrics, "operational_fault_rate")
        ]
        values += [side["judge_accept_rate"] for side in (before_judge, after_judge)]
        if (
            any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 for value in values)
            or any(after_metrics[metric] < before_metrics[metric] for metric in metrics)
            or before_metrics["operational_fault_rate"] != 0
            or after_metrics["operational_fault_rate"] != 0
            or before_judge["judge_faults"] != 0
            or after_judge["judge_faults"] != 0
            or after_judge["judge_accept_rate"] < before_judge["judge_accept_rate"]
            or before_metrics["case_count"] < 1
            or before_metrics["case_count"] != after_metrics["case_count"]
            or before_judge["case_count"] != before_metrics["case_count"]
            or after_judge["case_count"] != after_metrics["case_count"]
        ):
            raise ValueError("sealed comparison did not pass")
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkbenchError("RSI sealed comparison is invalid") from exc
    baseline_entries = [entry for entry in entries if entry.get("event") == "baseline_practice"]
    if (
        len(baseline_entries) != 1
        or baseline_entries[0].get("version") != baseline_version
        or baseline_entries[0].get("practice_dataset_sha256") != practice_hash
        or baseline_entries[0].get("sealed_dataset_sha256") != sealed_hash
        or baseline_entries[0].get("metrics") != baseline.get("metrics")
    ):
        raise WorkbenchError("RSI baseline does not match the ledger")
    rounds = [entry for entry in entries if entry.get("event") == "round" and entry.get("verdict") == "Accept"]
    if not rounds:
        raise WorkbenchError("RSI session has no accepted candidate")
    current_version, previous_layers = load_active_layers(root)
    if current_version != baseline_version:
        raise WorkbenchError("active version changed since the RSI session started")
    previous = baseline_version
    final_layers = None
    for entry in rounds:
        version, number = entry.get("candidate_version"), entry.get("round")
        if (
            entry.get("parent_version") != previous
            or not isinstance(version, str)
            or not re.fullmatch(r"snapshot-[0-9a-f]{16}", version)
            or type(number) is not int
            or number < 1
        ):
            raise WorkbenchError("RSI accepted lineage is invalid")
        snapshot = read_snapshot(root, version)
        manifest = snapshot["manifest"]
        path = root / "candidates" / f"candidate-{case_id}-{version.removeprefix('snapshot-')}" / "workspace"
        layers = read_layers(path)
        if (
            manifest.get("parent_version") != previous
            or manifest.get("session_id") != session_id
            or manifest.get("rsi_round") != number
            or manifest.get("rsi_primary_layer") != entry.get("primary_layer")
            or manifest.get("rsi_layer_sha256") != layer_hashes(layers)
            or entry.get("layer_hashes") != layer_hashes(layers)
            or layer_instructions(layers) != snapshot["decision_instructions"]
        ):
            raise WorkbenchError("RSI accepted snapshot does not match the ledger")
        if changed_layers(previous_layers, layers) != [entry.get("primary_layer")]:
            raise WorkbenchError("RSI accepted lineage has more than one changed layer")
        previous, previous_layers, final_layers = version, layers, layers
    if previous != final_version or final_layers is None:
        raise WorkbenchError("RSI final candidate does not match accepted lineage")
    practice = rounds[-1].get("practice", {})
    if (
        not isinstance(practice, dict)
        or not isinstance(practice.get("candidate"), dict)
        or practice["candidate"] != sealed.get("practice")
    ):
        raise WorkbenchError("RSI practice metrics do not match the sealed report")
    # Rebase the already evaluated instructions onto the pre-session serving baseline.
    release_session = "release-" + hashlib.sha256((session_id + final_version).encode()).hexdigest()[:16]
    version, _ = save_rsi_snapshot(
        root,
        case_id=case_id,
        session_id=release_session,
        parent_version=baseline_version,
        layers=final_layers,
        primary_layer=rounds[-1]["primary_layer"],
        round_number=rounds[-1]["round"],
    )
    proof = {
        "event": "host_approved_release",
        "source_session": session_id,
        "source_candidate": final_version,
        "release_version": version,
        "baseline_version": baseline_version,
        "practice_dataset_sha256": practice_hash,
        "sealed_dataset_sha256": sealed_hash,
        "sealed_report_sha256": hashlib.sha256((session / "final_sealed.json").read_bytes()).hexdigest(),
    }
    write_private(root / "release-evidence" / f"{version}.json", json.dumps(proof, indent=2) + "\n")
    return _promote_rsi_version(
        root,
        case_id=case_id,
        candidate_version_id=version,
        parent_version=baseline_version,
        baseline_metrics=baseline["metrics"],
        candidate_metrics=practice["candidate"],
        round_number=rounds[-1]["round"],
        approve=True,
    )
