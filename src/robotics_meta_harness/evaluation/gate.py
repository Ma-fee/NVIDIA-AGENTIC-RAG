# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure metric aggregation and admission gate (non-regression, RRSI noise/cost, DarwinX protection)."""

import math
from typing import Any

from .config import QUALITY
from .config import TRUSTED_METRICS
from .config import EvaluationConfig


def _finite_number(value: object) -> bool:
    return type(value) in {int, float} and math.isfinite(value)


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(results)
    metrics: dict[str, Any] = {
        "case_count": count,
        "faults": sum(bool(item["fault"]) for item in results),
        "boundary_violations": sum(item["error_category"] == "boundary_violation" for item in results),
        "task_success_rate": sum(bool(item["task_success"]) and not bool(item["fault"]) for item in results) / count,
        "reliability": sum(bool(item["contract"]) and not bool(item["fault"]) for item in results) / count,
        "contract_rate": sum(bool(item["contract"]) for item in results) / count,
        "judge_accept_rate": sum(bool(item["accepted"]) for item in results) / count,
        "latency_seconds": round(sum(item["latency_seconds"] for item in results) / count, 6),
        "model_calls": sum(item.get("model_calls", 0) for item in results),
        "model_usage_reports": sum(item.get("model_usage_reports", 0) for item in results),
        "reported_tool_calls": (
            sum(item["reported_tool_calls"] for item in results)
            if all(item.get("reported_tool_calls") is not None for item in results)
            else None
        ),
        "recovered_provider_errors": sum(item.get("recovered_provider_errors", 0) for item in results),
        **{
            key: sum(item.get(key, 0) for item in results if not item["fault"]) / count
            for key in (*QUALITY, "citation_validity", "citation_recall")
        },
    }
    for key in ("input_tokens", "output_tokens", "reasoning_tokens"):
        metrics[key] = (
            sum(item.get("tokens", {}).get(key, 0) for item in results)
            if metrics["model_calls"]
            and all(item.get("model_calls", 0) == item.get("token_usage_reports", {}).get(key, 0) for item in results)
            else None
        )
    metrics["estimated_cost_usd"] = (
        sum(item.get("estimated_cost_usd", 0.0) for item in results)
        if metrics["model_calls"]
        and all(item.get("model_calls", 0) == item.get("priced_reports", 0) for item in results)
        else None
    )
    return metrics


def noise_band_from_std(baseline_std: float | None, sigma: float) -> float:
    if sigma <= 0.0 or not _finite_number(baseline_std) or float(baseline_std) <= 0.0:
        return 0.0
    return float(sigma) * float(baseline_std)


def relative_cost_growth(baseline: dict[str, Any], candidate: dict[str, Any]) -> float:
    """Compute relative inference cost growth using verified tokens, falling back to model_calls.

    When the frozen baseline itself recorded zero cost/calls (e.g., broken 0-call baseline or
    minimal synthetic metric dict), relative growth is 0.0 so fixing a 0-call baseline is never
    penalized. When baseline had positive cost and candidate omits telemetry, returns math.inf.
    """
    base_in, base_out = baseline.get("input_tokens"), baseline.get("output_tokens")
    cand_in, cand_out = candidate.get("input_tokens"), candidate.get("output_tokens")
    if _finite_number(base_in) and _finite_number(base_out):
        base_cost = float(base_in) + float(base_out)
        if base_cost > 0.0:
            if _finite_number(cand_in) and _finite_number(cand_out):
                return (float(cand_in) + float(cand_out) - base_cost) / base_cost
            if _finite_number(baseline.get("model_calls")) and float(baseline["model_calls"]) > 0.0:
                base_calls = float(baseline["model_calls"])
                if _finite_number(candidate.get("model_calls")):
                    return (float(candidate["model_calls"]) - base_calls) / base_calls
            return math.inf
    if _finite_number(baseline.get("model_calls")):
        base_calls = float(baseline["model_calls"])
        if base_calls <= 0.0:
            return 0.0
        if not _finite_number(candidate.get("model_calls")):
            return math.inf
        return (float(candidate["model_calls"]) - base_calls) / base_calls
    return 0.0


def acceptance(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    config: EvaluationConfig,
    *,
    noise_band: float = 0.0,
    stable_pass_regressions: int | None = None,
) -> str:
    if baseline.get("faults") or candidate.get("faults"):
        return "invalidate"
    primary = config.primary_metric
    required = {primary, *config.non_regression_metrics}
    if not all(
        key in TRUSTED_METRICS and _finite_number(result.get(key))
        for result in (baseline, candidate)
        for key in required
    ):
        return "invalidate"
    for key, direction in config.non_regression_metrics.items():
        if direction == "maximize" and candidate[key] < baseline[key]:
            return "reject"
        if direction == "minimize" and candidate[key] > baseline[key]:
            return "reject"
    if (
        config.max_stable_pass_regressions is not None
        and stable_pass_regressions is not None
        and stable_pass_regressions > config.max_stable_pass_regressions
    ):
        return "reject"
    delta = float(candidate[primary]) - float(baseline[primary])
    if config.direction == "minimize":
        delta = -delta
    if config.max_relative_cost_growth is not None:
        growth = relative_cost_growth(baseline, candidate)
        allowed_growth = config.max_relative_cost_growth + config.cost_gain_slope * max(0.0, delta)
        if growth > allowed_growth:
            return "reject"
    threshold = max(config.minimum_improvement, 0.0, noise_band)
    return "eligible_for_host_review" if delta > threshold else "no_improvement"
