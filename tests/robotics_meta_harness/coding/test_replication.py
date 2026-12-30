# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.evaluation.config import EvaluationConfig
from robotics_meta_harness.evaluation.evaluator import Evaluator
from robotics_meta_harness.store.session import SessionStore

from .test_boundaries import archive
from .test_boundaries import settings
from .test_boundaries import write_manifest


def replication_config(tmp_path):
    config = settings(tmp_path)
    development = Path(config.evaluation.development_dataset)
    cases = [
        {
            "case_id": case_id,
            "question": f"{case_id} question",
            "reference_answer": "supported",
            "reference_chunk_ids": ["ref-1"],
        }
        for case_id in ("case-a", "case-b", "case-c")
    ]
    development.write_text(json.dumps(cases))
    write_manifest(
        config.evaluation.benchmark_manifest,
        Path(config.evaluation.corpus_snapshot),
        development,
        config.evaluation.holdout_dataset,
    )
    return config


def report(cases, score):
    return {
        "metrics": {"judge_accept_rate": score, "faults": 0},
        "cases": cases,
    }


async def test_replication_preserves_scores_and_computes_baseline_aa(tmp_path, monkeypatch):
    config = replication_config(tmp_path)
    baseline = archive(content=b"baseline")
    candidate = archive(content=b"candidate")
    evaluator = Evaluator(config, tmp_path / "session", baseline, None, [])
    calls = []
    candidate_scores = [0.55, 0.35, 0.45]
    baseline_cases = []
    candidate_cases = []
    for iteration in range(3):
        baseline_cases.append(
            report(
                [
                    {"case_id": "case-a", "accepted": True, "fault": False},
                    {"case_id": "case-b", "accepted": False, "fault": False},
                    {"case_id": "case-c", "accepted": iteration != 1, "fault": False},
                ],
                0.5,
            )
        )
        candidate_cases.append(
            report(
                [
                    {"case_id": "case-a", "accepted": True, "fault": False},
                    {"case_id": "case-b", "accepted": True, "fault": False},
                    {"case_id": "case-c", "accepted": True, "fault": False},
                ],
                candidate_scores[iteration],
            )
        )

    async def fake_run(snapshot, *, sealed=False):
        assert sealed is False
        calls.append(snapshot)
        index = sum(item == candidate for item in calls) - 1
        if snapshot == candidate:
            return candidate_cases[index], tmp_path / "candidate-dir"
        assert snapshot == baseline
        index = sum(item == baseline for item in calls) - 1
        return baseline_cases[index], tmp_path / "baseline-dir"

    monkeypatch.setattr(evaluator, "run", fake_run)
    result = await evaluator.replicate_development(candidate)
    assert calls.count(candidate) == 3 and calls.count(baseline) == 3
    assert result["complete"] is True and result["replication_count"] == 3
    assert result["scores"] == [0.55, 0.35, 0.45]
    assert result["mean"] == pytest.approx(0.45)
    assert result["standard_deviation"] == pytest.approx(0.1)
    assert result["attempts"][0]["score"] == 0.55
    assert result["attempts"][1]["score"] == 0.35
    assert result["attempts"][2]["score"] == 0.45
    assert result["candidate"]["classification_counts"]["stable_pass"] == 3
    assert result["fluctuation_count"] == 0
    baseline_aa = result["baseline_aa"]
    assert baseline_aa["per_case"]["case-a"]["classification"] == "stable_pass"
    assert baseline_aa["per_case"]["case-b"]["classification"] == "stable_fail"
    assert baseline_aa["per_case"]["case-c"]["classification"] == "fluctuating"
    assert baseline_aa["per_case"]["case-c"]["passed"] == [True, False, True]
    assert baseline_aa["classification_counts"] == {
        "stable_pass": 1,
        "stable_fail": 1,
        "fluctuating": 1,
        "incomplete": 0,
    }
    assert baseline_aa["fluctuation_count"] == 1


async def test_replication_records_failed_attempt_without_dropping_low_scores(tmp_path, monkeypatch):
    config = replication_config(tmp_path)
    baseline = archive(content=b"baseline")
    candidate = archive(content=b"candidate")
    evaluator = Evaluator(config, tmp_path / "session", baseline, None, [])
    counts = {"baseline": 0, "candidate": 0}
    cases = [
        {"case_id": "case-a", "accepted": True, "fault": False},
        {"case_id": "case-b", "accepted": False, "fault": False},
        {"case_id": "case-c", "accepted": True, "fault": False},
    ]

    async def fake_run(snapshot, *, sealed=False):
        assert sealed is False
        kind = "candidate" if snapshot == candidate else "baseline"
        counts[kind] += 1
        if kind == "candidate" and counts[kind] == 2:
            raise RuntimeError("injected interruption")
        score = [0.5, None, 0.4][counts[kind] - 1] if kind == "candidate" else 0.5
        return report(cases, score), tmp_path / kind

    monkeypatch.setattr(evaluator, "run", fake_run)
    result = await evaluator.replicate_development(candidate)
    assert result["complete"] is False
    assert result["replication_count"] == 3
    assert result["completed_count"] == 2 and result["failed_count"] == 1
    assert result["scores"] == [0.5, None, 0.4]
    assert result["mean"] == pytest.approx(0.45)
    assert result["valid_count"] == 2
    assert [item["status"] for item in result["attempts"]] == ["completed", "failed", "completed"]
    assert result["attempts"][1]["error_category"] == "evaluation_failed"
    assert result["attempts"][1]["candidate_cases"] == {
        "case-a": None,
        "case-b": None,
        "case-c": None,
    }


@pytest.mark.parametrize("repetitions", [0, -1, 21])
async def test_replication_count_configuration_and_validation(tmp_path, repetitions):
    default = EvaluationConfig(development_dataset="dev", holdout_dataset="holdout", judge_llm="judge")
    assert default.replication_count == 3
    assert (
        EvaluationConfig(
            development_dataset="dev", holdout_dataset="holdout", judge_llm="judge", replication_count=5
        ).replication_count
        == 5
    )
    with pytest.raises(ValueError):
        EvaluationConfig(
            development_dataset="dev",
            holdout_dataset="holdout",
            judge_llm="judge",
            replication_count=repetitions,
        )


def test_lineage_keeps_snapshots_and_contexts_separate(tmp_path):
    ledger = SessionStore(tmp_path, "rep-contexts", primary_metric="metric", direction="maximize")
    context = {"model": "fixture"}
    for stamp, snapshot in (("1", "a" * 64), ("2", "b" * 64)):
        ledger.record_evaluation(
            "development-" + stamp * 32,
            {
                "snapshot_digest": snapshot,
                "baseline_digest": "0" * 64,
                "dataset_digest": "dataset",
                "corpus_digest": "c" * 64,
                "evaluation_context": context,
                "candidate": {"metric": 0.5},
                "verdict": "eligible_for_host_review",
            },
        )
    ledger.record_replication(
        {
            "replication_id": "1" * 32,
            "created_at": "2026-01-01T00:00:00+00:00",
            "snapshot_digest": "a" * 64,
            "baseline_digest": "0" * 64,
            "dataset_digest": "dataset",
            "corpus_digest": "c" * 64,
            "evaluation_context": context,
            "replication_count": 3,
            "failed_count": 0,
            "complete": True,
            "scores": [0.5, 0.5, 0.5],
            "mean": 0.5,
            "standard_deviation": 0.0,
            "classification_counts": {"stable_pass": 1, "stable_fail": 0, "fluctuating": 0, "incomplete": 0},
            "fluctuation_count": 0,
            "baseline_aa": {"mean": 0.5},
        }
    )
    ledger.record_replication(
        {
            "replication_id": "2" * 32,
            "created_at": "2026-01-02T00:00:00+00:00",
            "snapshot_digest": "b" * 64,
            "baseline_digest": "0" * 64,
            "dataset_digest": "dataset",
            "corpus_digest": "c" * 64,
            "evaluation_context": context,
            "replication_count": 3,
            "failed_count": 1,
            "complete": False,
            "scores": [0.5, None, 0.3],
            "mean": 0.4,
            "standard_deviation": 0.14,
            "classification_counts": {"stable_pass": 0, "stable_fail": 0, "fluctuating": 0, "incomplete": 1},
            "fluctuation_count": 0,
            "baseline_aa": {"mean": 0.5},
        }
    )
    first = ledger.delivery("d" * 32, "a" * 64, baseline_digest="0" * 64)
    second = ledger.delivery("e" * 32, "b" * 64, baseline_digest="0" * 64)
    assert first["validated_replication"]["replication_id"] == "1" * 32
    assert second["validated_replication"] is None
    assert second["final_validation_basis"] == "development_single_run_observations_only"
    with pytest.raises(BoundaryError, match="context changed"):
        ledger.record_replication(
            {
                "replication_id": "3" * 32,
                "created_at": "2026-01-03T00:00:00+00:00",
                "snapshot_digest": "a" * 64,
                "baseline_digest": "0" * 64,
                "dataset_digest": "dataset",
                "corpus_digest": "c" * 64,
                "evaluation_context": {"model": "changed"},
                "replication_count": 3,
                "failed_count": 0,
                "complete": True,
                "scores": [0.9, 0.9, 0.9],
                "mean": 0.9,
                "standard_deviation": 0.0,
                "baseline_aa": {"mean": 0.5},
            }
        )
