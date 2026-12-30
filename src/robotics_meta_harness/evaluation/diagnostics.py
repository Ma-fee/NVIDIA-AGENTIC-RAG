# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Three-bucket bounded diagnostics, failure-stage attribution, and per-case win/loss comparison."""

import json
from collections import Counter
from typing import Any

from robotics_meta_harness.common.protocol import MAX_DIAGNOSTIC_EVENT_BYTES
from robotics_meta_harness.common.protocol import MAX_DIAGNOSTIC_EVENTS
from robotics_meta_harness.common.protocol import MAX_DIAGNOSTIC_VALUE_LENGTH
from robotics_meta_harness.common.protocol import MAX_TERMINATION_REASON_LENGTH

from .config import QUALITY


def empty_diagnostics() -> dict[str, Any]:
    return {
        "trusted": {
            "citation_validity": None,
            "citation_recall": None,
            "judge_dimensions": dict.fromkeys(QUALITY, None),
            "evaluation_error": None,
            "failure_stage": None,
            "contract": False,
            "task_success": False,
            "accepted": False,
            "fault": False,
        },
        "runtime_observed": {
            "execution": None,
            "exit_code": None,
            "truncated": False,
            "latency_seconds": None,
            "model_calls": None,
            "model_usage_reports": None,
            "tokens": {},
            "estimated_cost_usd": None,
        },
        "candidate_reported": {},
    }


def parse_candidate_diagnostics(output: str, reference_chunk_ids: tuple[str, ...]) -> dict[str, Any]:
    """Bounded, untrusted fields reported by the candidate Target process."""
    try:
        payload = json.loads(output)
    except (ValueError, TypeError, RecursionError):
        return {"protocol": "invalid_json"}
    if not isinstance(payload, dict):
        return {"protocol": "invalid_object"}
    candidate: dict[str, Any] = {}
    reason = payload.get("termination_reason")
    if isinstance(reason, str):
        candidate["termination_reason"] = reason[:MAX_TERMINATION_REASON_LENGTH]
    for key in ("retrieval_calls", "model_calls", "tool_calls"):
        value = payload.get(key)
        if type(value) is int and 0 <= value <= 1_000_000:
            candidate[key] = value
    observed = payload.get("observed_chunk_ids")
    if isinstance(observed, list):
        ids = [item[:MAX_DIAGNOSTIC_VALUE_LENGTH] for item in observed if isinstance(item, str)]
        ids = ids[:MAX_DIAGNOSTIC_EVENTS]
        candidate["observed_chunk_ids"] = ids
        if reference_chunk_ids:
            candidate["observed_reference_recall"] = len(set(ids) & set(reference_chunk_ids)) / len(reference_chunk_ids)
    trace = payload.get("trace")
    if isinstance(trace, list):
        events = []
        for item in trace[:MAX_DIAGNOSTIC_EVENTS]:
            if not isinstance(item, dict):
                continue
            event = {
                str(key)[:64]: str(value)[:MAX_DIAGNOSTIC_VALUE_LENGTH]
                for key, value in item.items()
                if isinstance(key, str)
            }
            if len(json.dumps(event, ensure_ascii=False).encode()) <= MAX_DIAGNOSTIC_EVENT_BYTES:
                events.append(event)
        candidate["trace"] = events
        candidate["tool_sequence"] = [
            {"name": event.get("name", "unavailable"), "status": event.get("status", "unknown")}
            for event in events[:MAX_DIAGNOSTIC_EVENTS]
        ]
    return candidate


def classify_failure_stage(result: dict[str, Any]) -> str:
    """Attribute each case outcome to an actionable retrieval/answering stage without leaking text."""
    if result.get("fault"):
        return "evaluation_fault"
    if result.get("accepted"):
        return "passed"
    if not result.get("contract"):
        return "runtime_or_contract_error"
    if not result.get("task_success"):
        return "insufficient_evidence"
    validity = result.get("citation_validity")
    if isinstance(validity, (int, float)) and validity < 1.0:
        return "invalid_citation"
    recall = result.get("citation_recall")
    observed = (result.get("diagnostics") or {}).get("candidate_reported", {}).get("observed_reference_recall")
    if isinstance(recall, (int, float)) and recall == 0.0:
        if isinstance(observed, (int, float)) and observed > 0.0:
            return "observed_not_cited"
        return "retrieval_miss"
    return "cited_wrong_or_incomplete"


def finalize_case_diagnostics(result: dict[str, Any]) -> None:
    diagnostics = result["diagnostics"]
    stage = classify_failure_stage(result)
    result["failure_stage"] = stage
    diagnostics["trusted"].update(
        {
            "citation_validity": result.get("citation_validity"),
            "citation_recall": result.get("citation_recall"),
            "judge_dimensions": {key: result.get(key) for key in QUALITY},
            "evaluation_error": result.get("error_category"),
            "failure_stage": stage,
            "contract": bool(result.get("contract")),
            "task_success": bool(result.get("task_success")),
            "accepted": bool(result.get("accepted")),
            "fault": bool(result.get("fault")),
        }
    )


def compact_case_diagnostics(report: dict[str, Any]) -> list[dict[str, Any]]:
    case_diagnostics = []
    for case in report.get("cases", []):
        diagnostics = case.get("diagnostics") or empty_diagnostics()
        candidate = {key: value for key, value in diagnostics.get("candidate_reported", {}).items() if key != "trace"}
        candidate["trace_available_in_report"] = "trace" in diagnostics.get("candidate_reported", {})
        case_diagnostics.append(
            {
                "case_id": case.get("case_id"),
                "group": case.get("group"),
                "trusted": diagnostics.get("trusted", {}),
                "runtime_observed": diagnostics.get("runtime_observed", {}),
                "candidate_reported": candidate,
            }
        )
    return case_diagnostics


def compare_case_outcomes(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    stable_pass_ids: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Build per-case win/loss/tie table and protected stable-pass regression list."""
    base_by_id = {
        str(item["case_id"]): item for item in baseline_report.get("cases", []) if item.get("case_id") is not None
    }
    cand_by_id = {
        str(item["case_id"]): item for item in candidate_report.get("cases", []) if item.get("case_id") is not None
    }
    wins: list[str] = []
    losses: list[str] = []
    ties_passed: list[str] = []
    ties_failed: list[str] = []
    faulted: list[str] = []
    stages: Counter[str] = Counter()

    for case_id in sorted(set(base_by_id) | set(cand_by_id)):
        base_case = base_by_id.get(case_id)
        cand_case = cand_by_id.get(case_id)
        if cand_case is not None:
            stage = cand_case.get("failure_stage") or classify_failure_stage(cand_case)
            stages[stage] += 1
        if base_case is None or cand_case is None or base_case.get("fault") or cand_case.get("fault"):
            faulted.append(case_id)
            continue
        base_ok = bool(base_case.get("accepted"))
        cand_ok = bool(cand_case.get("accepted"))
        if not base_ok and cand_ok:
            wins.append(case_id)
        elif base_ok and not cand_ok:
            losses.append(case_id)
        elif base_ok and cand_ok:
            ties_passed.append(case_id)
        else:
            ties_failed.append(case_id)

    protected = set(stable_pass_ids)
    stable_regressions = sorted(case_id for case_id in losses if case_id in protected)
    return {
        "wins": wins,
        "losses": losses,
        "ties_passed": ties_passed,
        "ties_failed": ties_failed,
        "faulted": faulted,
        "win_count": len(wins),
        "loss_count": len(losses),
        "net_case_gain": len(wins) - len(losses),
        "stable_pass_regressions": stable_regressions,
        "stable_pass_regression_count": len(stable_regressions),
        "candidate_failure_stages": dict(sorted(stages.items())),
    }
