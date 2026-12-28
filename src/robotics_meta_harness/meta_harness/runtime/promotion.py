# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic promotion gates for candidate Harness snapshots."""

from __future__ import annotations

from ..contracts import CandidateTrialReport
from ..contracts import PromotionDecision
from ..contracts import WorkbenchError


def evaluate_promotion(report: CandidateTrialReport) -> PromotionDecision:
    """Evaluate a trial without granting approval or changing the active target."""
    failures: list[str] = []
    reasons: list[str] = []
    if report.candidate_version_id == "unmaterialized":
        failures.append("candidate snapshot is not materialized")
    if (
        report.primary_metric
        not in {"reference_citation_rate on optimization cases", "answer_contract_rate on optimization cases"}
        or not 0 <= report.baseline_value < report.candidate_value <= 1
    ):
        failures.append("trial did not improve an eligible V1 metric")
    if report.outcome != "improved":
        failures.append(f"trial outcome is {report.outcome}")
    if not report.constraints_satisfied:
        failures.append("trial constraints are not satisfied")
    if report.unexpected_regressions:
        failures.append("trial contains unexpected regressions")
    if report.prediction_misses:
        failures.append("trial predictions were not reconciled")
    if report.optimization_case_count != report.scored_case_count:
        failures.append("not all optimization cases were scored")
    for split in ("validation", "holdout"):
        baseline = report.baseline_metrics.get(split, {})
        candidate = report.candidate_metrics.get(split, {})
        if split == "validation" and not (baseline or candidate):
            continue
        metrics = ("reference_coverage", "reference_citation_rate", "answer_contract_rate", "citation_validity")
        if any(metric not in baseline or metric not in candidate for metric in metrics):
            failures.append(f"{split} metrics are missing")
        elif any(not 0 <= baseline[metric] <= candidate[metric] <= 1 for metric in metrics):
            failures.append(f"{split} metrics regressed or are invalid")
    if failures:
        status = "rejected"
        reasons.append("Candidate failed one or more deterministic promotion gates.")
    else:
        status = "promotable"
        reasons.extend(
            [
                "Optimization metric improved on every optimization case.",
                "Holdout and any supplied validation metrics passed structural gates.",
                "Candidate remains pending explicit operator approval.",
            ]
        )
    reasons.extend(failures)
    return PromotionDecision(
        case_id=report.case_id,
        candidate_version_id=report.candidate_version_id,
        parent_version=report.parent_version,
        status=status,
        baseline_metrics=report.baseline_metrics,
        candidate_metrics=report.candidate_metrics,
        holdout_metrics=report.holdout_metrics,
        hard_gate_failures=failures,
        reasons=reasons,
        trial_report_id=f"trial-{report.candidate_id}",
    )


def mark_promoted(decision: PromotionDecision, *, approved: bool) -> PromotionDecision:
    """Record a host-approved promotion without changing target files."""
    if decision.status != "approved":
        raise WorkbenchError("only an approved candidate can be marked promoted")
    if not approved:
        raise WorkbenchError("promotion requires the host publish approval bit")
    return decision.model_copy(
        update={"status": "promoted", "reasons": [*decision.reasons, "Candidate marked promoted by host gate."]}
    )


def rollback_promotion(decision: PromotionDecision, *, reason: str) -> PromotionDecision:
    """Record a rollback target while preserving all immutable candidate artifacts."""
    if decision.status != "promoted":
        raise WorkbenchError("only a promoted candidate can be rolled back")
    if not reason.strip():
        raise WorkbenchError("rollback requires a reason")
    return decision.model_copy(
        update={
            "status": "rolled_back",
            "rollback_to_version": decision.parent_version,
            "reasons": [*decision.reasons, f"Rolled back to parent version: {decision.parent_version}.", reason[:1000]],
        }
    )


def approve_promotion(decision: PromotionDecision, *, approved: bool) -> PromotionDecision:
    """Apply a host supplied approval bit to an already evaluated decision."""
    if decision.status != "promotable":
        raise WorkbenchError("only a promotable candidate can receive approval")
    if not approved:
        return decision.model_copy(
            update={"status": "rejected", "reasons": [*decision.reasons, "Operator rejected candidate."]}
        )
    return decision.model_copy(
        update={"status": "approved", "reasons": [*decision.reasons, "Operator approved candidate for release."]}
    )
