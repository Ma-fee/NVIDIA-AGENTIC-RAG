# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from robotics_meta_harness.meta_harness.artifacts import BoundaryError
from robotics_meta_harness.meta_harness.lineage import CandidateLineage


def comparison(snapshot, value, *, verdict="eligible_for_host_review", dataset="dataset"):
    return {
        "snapshot_digest": snapshot,
        "baseline_digest": "0" * 64,
        "dataset_digest": dataset,
        "corpus_digest": "corpus",
        "evaluation_context": {"model": "fixture"},
        "candidate": {"metric": value},
        "verdict": verdict,
    }


@pytest.mark.parametrize("direction,best", [("maximize", "b"), ("minimize", "a")])
def test_lineage_retains_measured_best_without_attributing_it_to_final_code(tmp_path, direction, best):
    ledger = CandidateLineage(tmp_path, primary_metric="metric", direction=direction)
    ledger.record("development-" + "1" * 32, comparison("a" * 64, 0.5))
    ledger.record("development-" + "2" * 32, comparison("b" * 64, 0.8))
    ledger.record("development-" + "3" * 32, comparison("c" * 64, 99, verdict="invalid"))
    # Recreate the host object to exercise persisted lineage, not in-memory state.
    ledger = CandidateLineage(tmp_path, primary_metric="metric", direction=direction)
    delivered = ledger.delivery("d" * 32, "f" * 64, baseline_digest="0" * 64)
    assert delivered["evaluation_status"] == "not_evaluated"
    assert delivered["historical_best_candidate"]["snapshot_digest"] == best * 64
    assert delivered["release_status"] == "not_released"
    saved = ledger.deliveries / ("d" * 32 + ".json")
    assert json.loads(saved.read_bytes()) == delivered
    assert saved.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        ledger.delivery("d" * 32, "a" * 64, baseline_digest="0" * 64)
    matched = ledger.delivery("e" * 32, "a" * 64, baseline_digest="0" * 64)
    assert matched["evaluation_status"] == "evaluated"
    assert matched["development_evaluations"] == [
        {"experiment_id": "development-" + "1" * 32, "verdict": "eligible_for_host_review"}
    ]


def test_lineage_rejects_incomparable_experiments_overwrites_and_symlinks(tmp_path):
    ledger = CandidateLineage(tmp_path, primary_metric="metric", direction="maximize")
    identity = "development-" + "1" * 32
    ledger.record(identity, comparison("a" * 64, 0.5))
    with pytest.raises(FileExistsError):
        ledger.record(identity, comparison("a" * 64, 0.5))
    with pytest.raises(BoundaryError, match="context changed"):
        ledger.record("development-" + "2" * 32, comparison("b" * 64, 0.8, dataset="changed"))
    with pytest.raises(BoundaryError, match="identity"):
        ledger.record("../outside", comparison("a" * 64, 0.5))
    (ledger.evaluations / "symlink.json").symlink_to(ledger.evaluations / (identity + ".json"))
    with pytest.raises(BoundaryError, match="regular files"):
        ledger.delivery("d" * 32, "a" * 64, baseline_digest="0" * 64)
