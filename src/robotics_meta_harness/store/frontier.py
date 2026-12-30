# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Meta-Harness search history and per-case/per-group frontier builder."""

import math
from pathlib import Path
from typing import Any

from robotics_meta_harness.common.fs import private_directory
from robotics_meta_harness.common.fs import write_atomic_json
from robotics_meta_harness.common.snapshot import extract_snapshot


def _finite(value: object) -> bool:
    return type(value) in {int, float} and math.isfinite(value)


def _better(candidate_val: float, leader_val: float, direction: str) -> bool:
    return candidate_val > leader_val if direction == "maximize" else candidate_val < leader_val


def sanitize_report_cases(report: dict[str, Any] | None, comparison: dict[str, Any]) -> list[dict[str, Any]]:
    """Allowlist per-case diagnostics and bounded traces; never expose questions, answers, or references."""
    if report is not None and isinstance(report.get("cases"), list):
        sanitized = []
        for case in report["cases"]:
            diag = case.get("diagnostics") or {}
            sanitized.append(
                {
                    "case_id": case.get("case_id"),
                    "group": case.get("group"),
                    "accepted": bool(case.get("accepted")),
                    "fault": bool(case.get("fault")),
                    "failure_stage": case.get("failure_stage"),
                    "trusted": diag.get("trusted", {}),
                    "runtime_observed": diag.get("runtime_observed", {}),
                    "candidate_reported": diag.get("candidate_reported", {}),
                }
            )
        return sanitized
    return list((comparison.get("diagnostics") or {}).get("candidate", []))


def materialize_candidate_view(
    index_root: Path,
    *,
    snapshot_digest: str,
    snapshot_bytes: bytes | None,
    max_snapshot_bytes: int,
    summary: dict[str, Any],
    diagnostics_cases: list[dict[str, Any]],
) -> dict[str, str]:
    """Publish one candidate's read-only source checkout, summary, and sanitized diagnostics under index/."""
    short_id = snapshot_digest[:12]
    candidates_dir = private_directory(index_root / "candidates")
    candidate_dir = private_directory(candidates_dir / short_id)
    repo_dir = candidate_dir / "repo"
    has_repo = repo_dir.is_dir() and not repo_dir.is_symlink()
    if not has_repo and snapshot_bytes is not None:
        repo_dir.mkdir(mode=0o700, exist_ok=True)
        extract_snapshot(snapshot_bytes, repo_dir, max_snapshot_bytes)
        has_repo = True
    write_atomic_json(candidate_dir / "summary.json", summary)
    write_atomic_json(
        candidate_dir / "diagnostics.json",
        {"snapshot_digest": snapshot_digest, "short_id": short_id, "cases": diagnostics_cases},
    )
    paths = {
        "summary": f"/history/candidates/{short_id}/summary.json",
        "diagnostics": f"/history/candidates/{short_id}/diagnostics.json",
    }
    if has_repo:
        paths["repo"] = f"/history/candidates/{short_id}/repo"
    return paths


def build_frontier(
    evaluations: list[dict[str, Any]],
    replications: list[dict[str, Any]],
    *,
    primary_metric: str,
    direction: str,
    baseline_overview: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Meta-Harness history.json and frontier.json from immutable session records."""
    by_snapshot: dict[str, dict[str, Any]] = {}
    per_case_leaders: dict[str, dict[str, Any]] = {}
    per_group_leaders: dict[str, dict[str, Any]] = {}

    for record in evaluations:
        snap = record["snapshot_digest"]
        short_id = snap[:12]
        cand_metrics = record.get("candidate") or {}
        score = cand_metrics.get(primary_metric)
        entry = by_snapshot.setdefault(
            snap,
            {
                "snapshot_digest": snap,
                "short_id": short_id,
                "parent_digest": record.get("parent_digest") or record.get("baseline_digest"),
                "note": record.get("note") or "",
                "primary_metric": primary_metric,
                "best_single_score": None,
                "latest_score": None,
                "latest_verdict": None,
                "experiment_ids": [],
                "cost": {},
                "case_outcomes": record.get("case_outcomes"),
                "validated_replication": None,
                "paths": {
                    "summary": f"/history/candidates/{short_id}/summary.json",
                    "diagnostics": f"/history/candidates/{short_id}/diagnostics.json",
                    "repo": f"/history/candidates/{short_id}/repo",
                },
            },
        )
        entry["experiment_ids"].append(record["experiment_id"])
        entry["latest_verdict"] = record.get("verdict")
        if record.get("note"):
            entry["note"] = record["note"]
        if record.get("case_outcomes") is not None:
            entry["case_outcomes"] = record["case_outcomes"]
        if _finite(score):
            fscore = float(score)
            entry["latest_score"] = fscore
            if entry["best_single_score"] is None or _better(fscore, entry["best_single_score"], direction):
                entry["best_single_score"] = fscore
        entry["cost"] = {
            key: cand_metrics.get(key)
            for key in ("model_calls", "input_tokens", "output_tokens", "latency_seconds", "estimated_cost_usd")
        }

        for group, group_metrics in (cand_metrics.get("groups") or {}).items():
            gscore = group_metrics.get(primary_metric)
            if not _finite(gscore):
                continue
            fgscore = float(gscore)
            current = per_group_leaders.get(group)
            if current is None or _better(fgscore, current["score"], direction):
                per_group_leaders[group] = {
                    "short_id": short_id,
                    "snapshot_digest": snap,
                    "metric": primary_metric,
                    "score": fgscore,
                }

        for case in (record.get("diagnostics") or {}).get("candidate", []):
            case_id = case.get("case_id")
            trusted = case.get("trusted") or {}
            if not case_id or trusted.get("fault"):
                continue
            accepted = bool(trusted.get("accepted"))
            recall = float(trusted.get("citation_recall") or 0.0)
            rank_key = (int(accepted), recall)
            current = per_case_leaders.get(case_id)
            if current is None or rank_key > (int(current["accepted"]), current["citation_recall"]):
                per_case_leaders[case_id] = {
                    "short_id": short_id,
                    "snapshot_digest": snap,
                    "accepted": accepted,
                    "citation_recall": recall,
                    "failure_stage": trusted.get("failure_stage"),
                }

    latest_calibration: dict[str, Any] | None = None
    for rep in replications:
        snap = rep["snapshot_digest"]
        if rep.get("complete") is True and rep.get("failed_count") == 0:
            if snap in by_snapshot:
                by_snapshot[snap]["validated_replication"] = {
                    "replication_id": rep.get("replication_id"),
                    "mean": rep.get("mean"),
                    "standard_deviation": rep.get("standard_deviation"),
                    "replication_count": rep.get("replication_count"),
                    "verdict": rep.get("verdict"),
                    "stable_pass_regressions": rep.get("stable_pass_regressions", []),
                }
            baseline_aa = rep.get("baseline_aa") or {}
            if baseline_aa.get("mean") is not None:
                per_case_aa = baseline_aa.get("per_case") or {}
                latest_calibration = {
                    "replication_id": rep.get("replication_id"),
                    "baseline_mean": baseline_aa.get("mean"),
                    "baseline_standard_deviation": baseline_aa.get("standard_deviation"),
                    "noise_band": rep.get("noise_band", 0.0),
                    "stable_pass_ids": sorted(
                        cid for cid, info in per_case_aa.items() if info.get("classification") == "stable_pass"
                    ),
                    "fluctuating_ids": sorted(
                        cid for cid, info in per_case_aa.items() if info.get("classification") == "fluctuating"
                    ),
                    "stable_fail_ids": sorted(
                        cid for cid, info in per_case_aa.items() if info.get("classification") == "stable_fail"
                    ),
                }

    history_entries = list(by_snapshot.values())
    eligible_single = [
        item
        for item in history_entries
        if item["latest_verdict"] == "eligible_for_host_review" and item["best_single_score"] is not None
    ]
    select_fn = max if direction == "maximize" else min
    best_single = select_fn(eligible_single, key=lambda item: item["best_single_score"]) if eligible_single else None
    replicated_entries = [
        item
        for item in history_entries
        if item["validated_replication"] is not None and _finite(item["validated_replication"].get("mean"))
    ]
    best_replicated = (
        select_fn(replicated_entries, key=lambda item: item["validated_replication"]["mean"])
        if replicated_entries
        else None
    )
    frontier = {
        "primary_metric": primary_metric,
        "direction": direction,
        "candidate_count": len(history_entries),
        "baseline": baseline_overview,
        "global_best_single": (
            {
                "short_id": best_single["short_id"],
                "snapshot_digest": best_single["snapshot_digest"],
                "score": best_single["best_single_score"],
            }
            if best_single
            else None
        ),
        "global_best_replicated": (
            {
                "short_id": best_replicated["short_id"],
                "snapshot_digest": best_replicated["snapshot_digest"],
                "mean": best_replicated["validated_replication"]["mean"],
                "standard_deviation": best_replicated["validated_replication"]["standard_deviation"],
                "verdict": best_replicated["validated_replication"]["verdict"],
            }
            if best_replicated
            else None
        ),
        "calibration": latest_calibration,
        "per_group_leaders": dict(sorted(per_group_leaders.items())),
        "per_case_leaders": dict(sorted(per_case_leaders.items())),
    }
    return history_entries, frontier
