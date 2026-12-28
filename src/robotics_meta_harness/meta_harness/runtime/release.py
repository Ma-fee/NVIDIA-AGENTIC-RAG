# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only release operations. Never register these as agent tools."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from robotics_meta_harness.target_agent.retrieval_qa.active_version import BASELINE_VERSION
from robotics_meta_harness.target_agent.retrieval_qa.active_version import load_active_instructions
from robotics_meta_harness.target_agent.retrieval_qa.active_version import load_promoted_instructions

from ..contracts import PromotionDecision
from ..contracts import WorkbenchError
from ..memory.case_store import StateStore
from .active_records import write_promoted_record
from .evaluator import load_reviewed_dataset
from .promotion import approve_promotion
from .promotion import evaluate_promotion
from .promotion import mark_promoted
from .promotion import rollback_promotion
from .snapshots import read_snapshot


@contextmanager
def _release_lock(root: Path):
    active = root / "active"
    if root.is_symlink() or active.is_symlink():
        raise WorkbenchError("release path cannot be a symlink")
    active.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(active / "release.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "rb+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield active


def _select(active: Path, version: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=active, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump({"version_id": version}, stream)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(active / "current.json")
        finally:
            temporary.unlink(missing_ok=True)


def publish_reviewed_trial(
    store: StateStore,
    root: Path,
    trial_id: str,
    reviewed_datasets: dict[str, str],
    *,
    approve: bool,
    evidence_support_verified: bool,
) -> PromotionDecision:
    """Publish only the exact trial the host independently reviewed for answer grounding."""
    if not approve or not evidence_support_verified:
        raise WorkbenchError("release requires explicit host approval and independent evidence review")
    with _release_lock(root) as active:
        report = store.read_candidate_trial(trial_id)
        failure = store.read_failure_evidence(report.source_failure_event_id)
        if failure.signal not in {"reference_not_cited", "answer_contract_error"}:
            raise WorkbenchError("trial source failure is not eligible for V1 release")
        review_packet = store.root / f"{trial_id}.review.json"
        if review_packet.is_symlink() or not review_packet.is_file():
            raise WorkbenchError("private trial evidence review packet is missing")
        review_hash = hashlib.sha256(review_packet.read_bytes()).hexdigest()
        if review_hash != report.review_packet_sha256:
            raise WorkbenchError("trial review packet has changed and requires re-review")
        dataset = reviewed_datasets.get(report.experiment_id)
        if dataset is None:
            raise WorkbenchError("reviewed dataset no longer matches the trial")
        reviewed_cases, dataset_hash = load_reviewed_dataset(dataset)
        if dataset_hash != report.dataset_id:
            raise WorkbenchError("reviewed dataset no longer matches the trial")
        try:
            packet = json.loads(review_packet.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise WorkbenchError("trial review packet is invalid") from exc
        if not isinstance(packet, list) or {item.get("case_id") for item in packet if isinstance(item, dict)} != {
            case.case_id for case in reviewed_cases
        }:
            raise WorkbenchError("trial review packet does not cover the reviewed dataset")
        current, _ = load_active_instructions(root)
        snapshot = read_snapshot(root, report.candidate_version_id)
        manifest = snapshot["manifest"]
        if (
            report.parent_version != current
            or manifest.get("parent_version") != current
            or snapshot["candidate_plan"].get("parent_version") != current
            or snapshot["candidate_plan"].get("case_id") != store.case_id
            or manifest.get("decision_instructions_sha256") != report.decision_instructions_sha256
        ):
            raise WorkbenchError("trial, active version and snapshot do not match")
        decision = evaluate_promotion(report).model_copy(update={"trial_report_id": trial_id})
        promoted = mark_promoted(approve_promotion(decision, approved=approve), approved=approve)
        record = write_promoted_record(promoted, root)
        load_promoted_instructions(root, promoted.candidate_version_id, record)
        store.record_promotion(promoted, artifact_id=f"promotion-{trial_id}")
        _select(active, promoted.candidate_version_id)
        return promoted


def rollback_active_version(store: StateStore, root: Path, version: str, *, reason: str) -> PromotionDecision:
    """Roll back exactly the host-selected current version to its verified parent."""
    with _release_lock(root) as active:
        current, _ = load_active_instructions(root)
        if version != current or current == BASELINE_VERSION:
            raise WorkbenchError("rollback target is not the current promoted version")
        record = active / "promotions" / f"{current}.json"
        promoted = PromotionDecision.model_validate_json(record.read_bytes())
        if promoted.case_id != store.case_id:
            raise WorkbenchError("rollback record belongs to another case")
        rolled_back = rollback_promotion(promoted, reason=reason)
        parent = promoted.parent_version
        if parent != BASELINE_VERSION:
            load_promoted_instructions(root, parent, active / "promotions" / f"{parent}.json")
        store.record_promotion(rolled_back, artifact_id=f"rollback-{current}")
        _select(active, parent)
        return rolled_back
