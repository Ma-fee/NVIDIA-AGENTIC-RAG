# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the existing serving loader's integrity checks, without retaining the old optimizer."""

import hashlib
import json

import pytest

from robotics_meta_harness.target_agent.retrieval_qa.active_version import load_active_instructions


def select_test_promoted_version(root, instructions="Host-selected second Solver instructions."):
    """Construct a historical artifact fixture. This is not a runtime publication API."""
    plan = {"parent_version": "placeholder-0"}
    plan_json = json.dumps(plan, indent=2) + "\n"
    content_hash = hashlib.sha256(instructions.encode()).hexdigest()
    plan_hash = hashlib.sha256(plan_json.encode()).hexdigest()
    snapshot_hash = hashlib.sha256(f"{content_hash}:{plan_hash}".encode()).hexdigest()
    version = f"snapshot-{snapshot_hash[:16]}"
    directory = root / "candidates" / version
    directory.mkdir(parents=True)
    manifest = {
        "version_id": version,
        "parent_version": "placeholder-0",
        "version_kind": "file_snapshot",
        "component": "retrieval_qa.decision_instructions",
        "status": "pending_review",
        "snapshot_sha256": snapshot_hash,
        "candidate_plan_sha256": plan_hash,
        "decision_instructions_sha256": content_hash,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    (directory / "candidate_plan.json").write_text(plan_json)
    (directory / "decision_instructions.txt").write_text(instructions + "\n")
    records = root / "active/promotions"
    records.mkdir(parents=True)
    (records / f"{version}.json").write_text(
        json.dumps(
            {
                "status": "promoted",
                "candidate_version_id": version,
                "parent_version": "placeholder-0",
            }
        )
    )
    (root / "active/current.json").write_text(json.dumps({"version_id": version}))
    return version


def test_loader_checks_historical_content_and_lineage(tmp_path):
    version = select_test_promoted_version(tmp_path)
    assert load_active_instructions(tmp_path) == (version, "Host-selected second Solver instructions.")
    (tmp_path / "candidates" / version / "decision_instructions.txt").write_text("tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_active_instructions(tmp_path)


def test_loader_rejects_symlink_pointer_and_missing_approval(tmp_path):
    version = select_test_promoted_version(tmp_path)
    (tmp_path / "active/promotions" / f"{version}.json").write_text('{"status":"rejected"}')
    with pytest.raises(ValueError, match="not marked promoted"):
        load_active_instructions(tmp_path)
    (tmp_path / "active/current.json").unlink()
    (tmp_path / "active/current.json").symlink_to(tmp_path / "other")
    with pytest.raises(ValueError, match="symlink"):
        load_active_instructions(tmp_path)
