# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent multi-round development replication, A/A noise calibration, and stability classification."""

import math
import statistics
import uuid
from collections.abc import Awaitable
from collections.abc import Callable
from datetime import UTC
from datetime import datetime
from pathlib import Path
from typing import Any

from robotics_meta_harness.common.fs import BoundaryError
from robotics_meta_harness.common.fs import digest

from .config import EvaluationConfig
from .gate import acceptance
from .gate import noise_band_from_std


def summarize_cases(reports: list[dict[str, Any] | None], case_ids: list[str]) -> dict[str, Any]:
    per_case: dict[str, Any] = {}
    counts = {"stable_pass": 0, "stable_fail": 0, "fluctuating": 0, "incomplete": 0}
    for case_id in case_ids:
        passed: list[bool | None] = []
        for report in reports:
            if report is None:
                passed.append(None)
                continue
            found = next((item for item in report.get("cases", []) if item.get("case_id") == case_id), None)
            passed.append(None if found is None else bool(found.get("accepted")) and not bool(found.get("fault")))
        values = [value for value in passed if value is not None]
        if len(values) != len(passed) or not values:
            classification = "incomplete"
        elif all(values):
            classification = "stable_pass"
        elif not any(values):
            classification = "stable_fail"
        else:
            classification = "fluctuating"
        counts[classification] += 1
        per_case[case_id] = {
            "passed": passed,
            "classification": classification,
            "fluctuations": int(classification == "fluctuating"),
        }
    return {
        "per_case": per_case,
        "classification_counts": counts,
        "fluctuation_count": counts["fluctuating"],
    }


def summarize_scores(scores: list[float | None]) -> dict[str, Any]:
    values = [
        float(value)
        for value in scores
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    ]
    return {
        "scores": scores,
        "valid_count": len(values),
        "mean": statistics.mean(values) if values else None,
        "standard_deviation": statistics.stdev(values) if len(values) > 1 else 0.0 if values else None,
    }


def _mean_metrics(reports: list[dict[str, Any] | None]) -> dict[str, Any]:
    valid = [item["metrics"] for item in reports if item is not None and isinstance(item.get("metrics"), dict)]
    if not valid:
        return {"faults": 1}
    keys = set().union(*(metrics.keys() for metrics in valid))
    averaged: dict[str, Any] = {}
    for key in keys:
        if key == "groups":
            continue
        values = [metrics.get(key) for metrics in valid]
        if key in {"faults", "boundary_violations"}:
            averaged[key] = sum(int(val or 0) for val in values)
        elif all(type(val) in {int, float} and math.isfinite(val) for val in values):
            averaged[key] = statistics.mean(float(val) for val in values)
        else:
            averaged[key] = None
    return averaged


async def run_replication(
    run_fn: Callable[[bytes], Awaitable[tuple[dict[str, Any], Path]]],
    *,
    baseline: bytes,
    snapshot: bytes,
    case_ids: list[str],
    config: EvaluationConfig,
    environment: dict[str, Any],
    dataset_digest: str,
    corpus_digest: str,
    manifest_digest: str,
    repetitions: int | None = None,
) -> dict[str, Any]:
    """Run fresh host evaluations for baseline and a fixed snapshot; never reuse cached scores."""
    count = config.replication_count if repetitions is None else repetitions
    if type(count) is not int or not 1 <= count <= 20:
        raise BoundaryError("replication count must be between 1 and 20")
    metric = config.primary_metric
    baseline_reports: list[dict[str, Any] | None] = []
    candidate_reports: list[dict[str, Any] | None] = []
    attempts = []

    def case_outcomes(report: dict[str, Any] | None) -> dict[str, bool | None]:
        if report is None:
            return dict.fromkeys(case_ids, None)
        by_id = {item.get("case_id"): item for item in report.get("cases", [])}
        return {
            case_id: (
                None
                if case_id not in by_id
                else bool(by_id[case_id].get("accepted")) and not bool(by_id[case_id].get("fault"))
            )
            for case_id in case_ids
        }

    for index in range(count):
        baseline_report = candidate_report = None
        status = "completed"
        failure = None
        try:
            baseline_report, _ = await run_fn(baseline)
            candidate_report, _ = await run_fn(snapshot)
        except Exception as exc:  # noqa: BLE001
            status = "failed"
            failure = "integrity_failure" if isinstance(exc, BoundaryError) else "evaluation_failed"
        baseline_score = None
        candidate_score = None
        if baseline_report is not None:
            value = baseline_report.get("metrics", {}).get(metric)
            if type(value) in {int, float} and math.isfinite(value):
                baseline_score = value
        if candidate_report is not None:
            value = candidate_report.get("metrics", {}).get(metric)
            if type(value) in {int, float} and math.isfinite(value):
                candidate_score = value
        if status == "completed" and (baseline_score is None or candidate_score is None):
            status = "incomplete"
            failure = "missing_metric"
        attempts.append(
            {
                "repetition": index + 1,
                "status": status,
                "error_category": failure,
                "score": candidate_score,
                "baseline_score": baseline_score,
                "baseline_cases": case_outcomes(baseline_report),
                "candidate_cases": case_outcomes(candidate_report),
            }
        )
        baseline_reports.append(baseline_report)
        candidate_reports.append(candidate_report)

    baseline_aa = {
        **summarize_scores([item["baseline_score"] for item in attempts]),
        **summarize_cases(baseline_reports, case_ids),
    }
    candidate_summary = {
        **summarize_scores([item["score"] for item in attempts]),
        **summarize_cases(candidate_reports, case_ids),
    }
    complete = all(item["status"] == "completed" for item in attempts)
    stable_pass_ids = sorted(
        case_id for case_id, details in baseline_aa["per_case"].items() if details["classification"] == "stable_pass"
    )
    stable_pass_regressions = sorted(
        case_id
        for case_id in stable_pass_ids
        if candidate_summary["per_case"].get(case_id, {}).get("classification") != "stable_pass"
    )
    noise_band = noise_band_from_std(baseline_aa["standard_deviation"], config.noise_band_sigma)
    mean_delta = (
        float(candidate_summary["mean"]) - float(baseline_aa["mean"])
        if candidate_summary["mean"] is not None and baseline_aa["mean"] is not None
        else None
    )
    replication_verdict = (
        acceptance(
            _mean_metrics(baseline_reports),
            _mean_metrics(candidate_reports),
            config,
            noise_band=noise_band,
            stable_pass_regressions=len(stable_pass_regressions),
        )
        if complete
        else "invalidate"
    )
    return {
        "replication_id": uuid.uuid4().hex,
        "created_at": datetime.now(UTC).isoformat(),
        "snapshot_digest": digest(snapshot),
        "baseline_digest": digest(baseline),
        "dataset_digest": dataset_digest,
        "corpus_digest": corpus_digest,
        "benchmark_manifest_digest": manifest_digest,
        "evaluation_context": environment,
        "metric": metric,
        "replication_count": count,
        "completed_count": sum(item["status"] == "completed" for item in attempts),
        "failed_count": sum(item["status"] == "failed" for item in attempts),
        "incomplete_count": sum(item["status"] == "incomplete" for item in attempts),
        "complete": complete,
        "scores": candidate_summary["scores"],
        "valid_count": candidate_summary["valid_count"],
        "mean": candidate_summary["mean"],
        "standard_deviation": candidate_summary["standard_deviation"],
        "mean_delta": mean_delta,
        "noise_band": noise_band,
        "stable_pass_ids": stable_pass_ids,
        "stable_pass_regressions": stable_pass_regressions,
        "verdict": replication_verdict,
        "per_case": candidate_summary["per_case"],
        "classification_counts": candidate_summary["classification_counts"],
        "fluctuation_count": candidate_summary["fluctuation_count"],
        "baseline_aa": baseline_aa,
        "candidate": candidate_summary,
        "attempts": attempts,
    }
