# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from robotics_meta_harness.meta_harness.contracts import CandidatePlan
from robotics_meta_harness.meta_harness.runtime.candidate_snapshots import (
    save_candidate_snapshot as _save_candidate_snapshot,
)
from robotics_meta_harness.meta_harness.runtime.snapshots import compare_snapshots
from robotics_meta_harness.meta_harness.runtime.snapshots import list_snapshots
from robotics_meta_harness.meta_harness.runtime.snapshots import read_snapshot


def _candidate(instructions: str) -> CandidatePlan:
    return CandidatePlan.model_validate(
        {
            "case_id": "case-1",
            "decision": "propose",
            "rationale": "Test candidate.",
            "proposal": {
                "finding_number": 1,
                "target_symbols": ["RetrievalQARunner.run"],
                "change": "Replace the evolution slot.",
                "hypothesis": "The guidance improves evidence selection.",
                "trial": {
                    "surface": "retrieval-qa",
                    "comparison": "Compare on fixed reviewed cases.",
                    "metric": "Reference citation rate.",
                    "reject_if": "The metric does not improve.",
                },
                "decision_instructions": instructions,
            },
            "target_context": [],
        }
    )


def test_candidate_snapshot_contains_hashes_and_immutable_files(tmp_path):
    relative = _save_candidate_snapshot(_candidate("Use exact identifiers first."), tmp_path)
    directory = tmp_path / relative
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["version_kind"] == "file_snapshot"
    assert manifest["parent_version"] == "placeholder-0"
    assert manifest["status"] == "pending_review"
    assert (directory / "decision_instructions.txt").read_text() == "Use exact identifiers first.\n"
    assert oct((directory / "manifest.json").stat().st_mode & 0o777) == "0o600"
    with pytest.raises(FileExistsError):
        _save_candidate_snapshot(_candidate("Use exact identifiers first."), tmp_path)


def test_snapshot_helpers_verify_lineage_and_content_changes(tmp_path):
    first = _save_candidate_snapshot(_candidate("Use exact identifiers first."), tmp_path)
    second = _save_candidate_snapshot(_candidate("Read the relevant section after exact search."), tmp_path)
    first_id = read_snapshot(tmp_path, json.loads((tmp_path / first / "manifest.json").read_text())["version_id"])[
        "manifest"
    ]["version_id"]
    second_id = json.loads((tmp_path / second / "manifest.json").read_text())["version_id"]
    listed = list_snapshots(tmp_path)
    assert {item["version_id"] for item in listed} == {first_id, second_id}
    comparison = compare_snapshots(tmp_path, first_id, second_id)
    assert comparison["same_component"] is True
    assert comparison["instructions_changed"] is True


def test_candidate_snapshot_rejects_unreplaced_placeholder(tmp_path):
    with pytest.raises(ValueError, match="replace <EVOLVE>"):
        _save_candidate_snapshot(_candidate("<EVOLVE>"), tmp_path)
