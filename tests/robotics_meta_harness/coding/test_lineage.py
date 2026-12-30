# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.common.storage import digest
from robotics_meta_harness.store.session import SessionStore

from .test_boundaries import archive


def comparison(snapshot, value, *, verdict="eligible_for_host_review", dataset="dataset", cases=None, groups=None):
    candidate_metrics = {"metric": value}
    if groups is not None:
        candidate_metrics["groups"] = groups
    return {
        "snapshot_digest": snapshot,
        "baseline_digest": "0" * 64,
        "dataset_digest": dataset,
        "corpus_digest": "c" * 64,
        "evaluation_context": {"model": "fixture"},
        "candidate": candidate_metrics,
        "verdict": verdict,
        "diagnostics": {"candidate": cases or []},
    }


@pytest.mark.parametrize("direction,best_tag", [("maximize", "high"), ("minimize", "low")])
def test_store_retains_measured_best_without_attributing_it_to_final_code(tmp_path, direction, best_tag):
    low_snap = archive(content=b"low-candidate")
    high_snap = archive(content=b"high-candidate")
    invalid_snap = archive(content=b"invalid-candidate")
    unmeasured_snap = archive(content=b"unmeasured-candidate")
    by_tag = {"low": digest(low_snap), "high": digest(high_snap)}

    store = SessionStore(tmp_path, "lineage-session", primary_metric="metric", direction=direction)
    store.save_snapshot(low_snap)
    store.save_snapshot(high_snap)
    store.record_evaluation("development-" + "1" * 32, comparison(digest(low_snap), 0.5), snapshot_bytes=low_snap)
    store.record_evaluation("development-" + "2" * 32, comparison(digest(high_snap), 0.8), snapshot_bytes=high_snap)
    store.record_evaluation(
        "development-" + "3" * 32,
        comparison(digest(invalid_snap), 99, verdict="invalidate"),
        snapshot_bytes=invalid_snap,
    )

    store = SessionStore(tmp_path, "lineage-session", primary_metric="metric", direction=direction)
    delivered = store.delivery("d" * 32, digest(unmeasured_snap), baseline_digest="0" * 64)
    assert delivered["evaluation_status"] == "not_evaluated"
    assert delivered["historical_best_candidate"]["snapshot_digest"] == by_tag[best_tag]
    assert delivered["release_status"] == "not_released"
    saved = store.deliveries / ("d" * 32 + ".json")
    assert json.loads(saved.read_bytes()) == delivered
    assert saved.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        store.delivery("d" * 32, digest(low_snap), baseline_digest="0" * 64)
    matched = store.delivery("e" * 32, digest(low_snap), baseline_digest="0" * 64)
    assert matched["evaluation_status"] == "evaluated"
    assert matched["development_evaluations"] == [
        {"experiment_id": "development-" + "1" * 32, "verdict": "eligible_for_host_review"}
    ]


def test_store_materializes_readonly_history_and_per_case_frontier(tmp_path):
    store = SessionStore(tmp_path, "frontier-session", primary_metric="metric", direction="maximize")
    specialist_bytes = archive("table_parser.py", b"def parse(): return 'specialist'\n")
    generalist_bytes = archive("table_parser.py", b"def parse(): return 'generalist'\n")
    specialist_id = store.save_snapshot(specialist_bytes)
    generalist_id = store.save_snapshot(generalist_bytes)

    # Specialist loses on overall average (0.5 vs 0.75) but uniquely solves case-table-1 and leads group 'table'!
    store.record_evaluation(
        "development-" + "1" * 32,
        comparison(
            specialist_id,
            0.5,
            verdict="no_improvement",
            groups={"table": {"metric": 1.0}, "identifier": {"metric": 0.0}},
            cases=[
                {"case_id": "case-table-1", "trusted": {"accepted": True, "citation_recall": 1.0, "fault": False}},
                {"case_id": "case-id-1", "trusted": {"accepted": False, "citation_recall": 0.0, "fault": False}},
            ],
        ),
        snapshot_bytes=specialist_bytes,
        note="table specialist",
    )
    store.record_evaluation(
        "development-" + "2" * 32,
        comparison(
            generalist_id,
            0.75,
            verdict="eligible_for_host_review",
            groups={"table": {"metric": 0.5}, "identifier": {"metric": 1.0}},
            cases=[
                {"case_id": "case-table-1", "trusted": {"accepted": False, "citation_recall": 0.5, "fault": False}},
                {"case_id": "case-id-1", "trusted": {"accepted": True, "citation_recall": 1.0, "fault": False}},
            ],
        ),
        snapshot_bytes=generalist_bytes,
        note="identifier generalist",
    )

    history_fs = store.history_backend()
    frontier = json.loads((store.index_dir / "frontier.json").read_text())
    assert frontier["global_best_single"]["snapshot_digest"] == generalist_id
    assert frontier["per_case_leaders"]["case-table-1"]["snapshot_digest"] == specialist_id
    assert frontier["per_case_leaders"]["case-id-1"]["snapshot_digest"] == generalist_id
    assert frontier["per_group_leaders"]["table"]["snapshot_digest"] == specialist_id
    assert frontier["per_group_leaders"]["identifier"]["snapshot_digest"] == generalist_id

    # Meta can read historical source via ReadOnlyFilesystemBackend, but all mutations are blocked.
    read_res = history_fs.read(f"/candidates/{specialist_id[:12]}/repo/table_parser.py")
    assert "specialist" in str(read_res)
    assert history_fs.write("/tamper.json", "{}").error is not None
    assert history_fs.edit("/frontier.json", "maximize", "minimize").error is not None
    assert history_fs.delete("/frontier.json").error is not None
    assert history_fs.upload_files([("/tamper.bin", b"bad")])[0].error is not None


def test_store_records_replication_separately_from_best_observed(tmp_path):
    store = SessionStore(tmp_path, "rep-session", primary_metric="metric", direction="maximize")
    snapshot = "a" * 64
    store.record_evaluation("development-" + "1" * 32, comparison(snapshot, 0.55))
    store.record_evaluation("development-" + "2" * 32, comparison(snapshot, 0.35))
    store.record_evaluation("development-" + "3" * 32, comparison(snapshot, 0.45))
    store.record_replication(
        {
            "replication_id": "9" * 32,
            "created_at": "2026-01-01T00:00:00+00:00",
            "snapshot_digest": snapshot,
            "baseline_digest": "0" * 64,
            "dataset_digest": "dataset",
            "corpus_digest": "c" * 64,
            "evaluation_context": {"model": "fixture"},
            "replication_count": 3,
            "failed_count": 0,
            "complete": True,
            "scores": [0.55, 0.35, 0.45],
            "mean": 0.45,
            "standard_deviation": 0.1,
            "noise_band": 0.05,
            "stable_pass_ids": ["case-1"],
            "stable_pass_regressions": [],
            "verdict": "eligible_for_host_review",
            "classification_counts": {"stable_pass": 1, "stable_fail": 0, "fluctuating": 0, "incomplete": 0},
            "fluctuation_count": 0,
            "baseline_aa": {"mean": 0.4, "per_case": {"case-1": {"classification": "stable_pass"}}},
        }
    )
    delivered = store.delivery("d" * 32, snapshot, baseline_digest="0" * 64)
    assert delivered["historical_best_candidate"]["value"] == 0.55
    assert delivered["validated_replication"]["mean"] == 0.45
    assert delivered["validated_replication"]["replication_count"] == 3
    assert delivered["historical_best_policy"] == "best_observed_search_score; independent replication required"
    assert delivered["final_validation_basis"] == "independent_development_replication"
    assert delivered["validated_replication"]["replication_id"] == "9" * 32
    assert store.latest_calibration() == (0.05, frozenset({"case-1"}))


def test_store_rejects_incomparable_experiments_overwrites_and_symlinks(tmp_path):
    store = SessionStore(tmp_path, "strict-session", primary_metric="metric", direction="maximize")
    identity = "development-" + "1" * 32
    store.record_evaluation(identity, comparison("a" * 64, 0.5))
    with pytest.raises(FileExistsError):
        store.record_evaluation(identity, comparison("a" * 64, 0.5))
    with pytest.raises(BoundaryError, match="context changed"):
        store.record_evaluation("development-" + "2" * 32, comparison("b" * 64, 0.8, dataset="changed"))
    with pytest.raises(BoundaryError, match="identity"):
        store.record_evaluation("../outside", comparison("a" * 64, 0.5))
    (store.evaluations / "symlink.json").symlink_to(store.evaluations / (identity + ".json"))
    with pytest.raises(BoundaryError, match="regular file"):
        store.delivery("d" * 32, "a" * 64, baseline_digest="0" * 64)
