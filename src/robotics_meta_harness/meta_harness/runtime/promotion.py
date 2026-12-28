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
    if report.outcome != "improved":
        failures.append(f"trial outcome is {report.outcome}")
    if not report.constraints_satisfied:
        failures.append("trial constraints are not satisfied")
    if report.unexpected_regressions:
        failures.append("trial contains unexpected regressions")
    if not report.holdout_metrics:
        failures.append("holdout metrics are required for promotion")
    for metric in ("reference_coverage", "citation_validity"):
        baseline = report.baseline_metrics.get("holdout", {}).get(metric)
        candidate = report.candidate_metrics.get("holdout", {}).get(metric)
        if baseline is None or candidate is None:
            failures.append(f"holdout metric is missing: {metric}")
        elif candidate < baseline:
            failures.append(f"holdout regression: {metric}")
    if failures:
        status = "rejected"
        reasons.append("Candidate failed one or more deterministic promotion gates.")
    else:
        status = "promotable"
        reasons.extend(
            [
                "Optimization metric improved.",
                "Validation and holdout hard gates passed.",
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
