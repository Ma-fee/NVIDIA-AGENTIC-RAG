# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locked evaluation for SearchEvo-style harness candidates."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

from robotics_meta_harness.common import decode_json_object
from robotics_meta_harness.harness.agent_loop import AgentLoop
from robotics_meta_harness.harness.contracts import DefaultToolResultProcessor
from robotics_meta_harness.harness.contracts import HarnessComponents

from ..meta_harness.contracts import WorkbenchError

OPERATIONAL_TERMINATIONS = {
    "timeout",
    "tool_error",
    "model_error",
    "runtime_error",
}
TOOL_USAGE_TERMINATIONS = {"invalid_tool_result", "invalid_tool_call", "tool_denied"}
BUDGET_TERMINATIONS = {"tool_budget_exceeded", "model_budget_exceeded"}
CONTRACT_TERMINATIONS = {"invalid_answer", "unobserved_citation", "invalid_question"}


class RsiCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    case_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    question: str = Field(min_length=1, max_length=10000)
    reference_answer: str | None = Field(default=None, max_length=20000)
    reference_chunk_ids: list[str] = Field(min_length=1, max_length=50)
    group: str = Field(default="default", min_length=1, max_length=80)


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True, str_strip_whitespace=True)

    accepted: bool
    reason: str = Field(min_length=1, max_length=2000)


class JudgeResultProcessor(DefaultToolResultProcessor):
    def parse_answer(self, content: Any, state: dict[str, Any]) -> dict[str, Any] | str:
        try:
            return JudgeVerdict.model_validate(decode_json_object(content)).model_dump(mode="json")
        except (TypeError, ValueError):
            return "invalid_judgment"


def build_judge_loop(
    model: Any,
    prompt: str,
    *,
    max_model_calls: int = 1,
    timeout_seconds: float = 120,
    max_input_chars: int = 128000,
) -> AgentLoop:
    base = HarnessComponents.defaults(model=model, prompt=prompt, tools=[])
    return AgentLoop(
        model,
        [],
        prompt,
        components=replace(base, tool_result_processor=JudgeResultProcessor()),
        max_tool_calls=0,
        max_model_calls=max_model_calls,
        timeout_seconds=timeout_seconds,
        max_input_chars=max_input_chars,
    )


def load_dataset(path: str | Path) -> tuple[list[RsiCase], str]:
    dataset_path = Path(path).expanduser()
    if any(parent.is_symlink() for parent in (dataset_path, *dataset_path.parents)):
        raise WorkbenchError("RSI dataset path cannot contain symlinks")
    if not dataset_path.is_file():
        raise WorkbenchError("RSI dataset must be a regular file")
    try:
        with dataset_path.open("rb") as stream:
            raw = stream.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError("dataset is too large")
        payload = json.loads(raw)
        items = payload.get("cases") if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            raise ValueError("dataset must contain a case list")
        cases = [RsiCase.model_validate(item) for item in items]
    except (OSError, ValueError, TypeError) as exc:
        raise WorkbenchError("RSI dataset is invalid") from exc
    if not 1 <= len(cases) <= 20 or len({case.case_id for case in cases}) != len(cases):
        raise WorkbenchError("RSI dataset must contain one to twenty unique cases")
    return cases, hashlib.sha256(raw).hexdigest()


def _cited(result: dict[str, Any]) -> set[str]:
    value = result.get("citations")
    return {item for item in value if isinstance(item, str)} if isinstance(value, list) else set()


def _observed(result: dict[str, Any]) -> set[str]:
    value = result.get("observed_chunk_ids", result.get("observed_chunks", []))
    return {item for item in value if isinstance(item, str)} if isinstance(value, list) else set()


def _count(result: dict[str, Any], name: str) -> int:
    value = result.get(name, 0)
    return value if type(value) is int and value >= 0 else 0


def classify_result(result: dict[str, Any], case: RsiCase) -> str:
    termination = result.get("termination_reason")
    if termination in OPERATIONAL_TERMINATIONS:
        return "operational_fault"
    if termination in TOOL_USAGE_TERMINATIONS:
        return "tool_usage_failure"
    if termination in BUDGET_TERMINATIONS:
        return "budget_exhausted"
    if termination in CONTRACT_TERMINATIONS:
        return "contract_failure" if termination != "unobserved_citation" else "unobserved_citation"
    status = result.get("status")
    if termination != "submitted" or status not in {"answered", "insufficient_evidence"}:
        return "contract_failure"
    if status != "answered":
        return "not_answered"
    cited, observed = _cited(result), _observed(result)
    if not cited or not cited <= observed:
        return "unobserved_citation"
    references = set(case.reference_chunk_ids)
    if cited & references:
        return "fixed" if references <= cited else "reference_partially_cited"
    if observed & references:
        return "reference_not_cited"
    return "reference_not_observed"


def _contract_passed(result: dict[str, Any]) -> bool:
    if result.get("termination_reason") != "submitted":
        return False
    status = result.get("status")
    if status not in {"answered", "insufficient_evidence"}:
        return False
    answer = result.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return False
    cited, observed = _cited(result), _observed(result)
    return cited <= observed


def _metrics(results: dict[str, dict[str, Any]], cases: list[RsiCase]) -> dict[str, float | int]:
    count = len(cases)
    categories = Counter(classify_result(results[case.case_id], case) for case in cases)
    contract_successes = 0
    valid_citations = 0
    coverage = []
    citation_recall = []
    tool_calls = []
    model_calls = []
    for case in cases:
        result = results[case.case_id]
        contract_ok = _contract_passed(result)
        contract_successes += int(contract_ok)
        cited, observed = _cited(result), _observed(result)
        valid_citations += int(bool(cited) and cited <= observed)
        references = set(case.reference_chunk_ids)
        coverage.append(len(observed & references) / len(references))
        cited_references = cited & references if contract_ok and result.get("status") == "answered" else set()
        citation_recall.append(len(cited_references) / len(references))
        tool_calls.append(float(_count(result, "retrieval_calls") or _count(result, "tool_calls")))
        model_calls.append(float(_count(result, "model_calls")))
    successful = categories["fixed"] + categories["reference_partially_cited"]
    return {
        "case_count": count,
        "answer_success_rate": successful / count,
        "reference_citation_recall": sum(citation_recall) / count,
        "answer_contract_rate": contract_successes / count,
        "reference_coverage": sum(coverage) / count,
        "citation_validity": valid_citations / count,
        "not_answered_rate": categories["not_answered"] / count,
        "budget_exhausted_rate": categories["budget_exhausted"] / count,
        "contract_failure_rate": (categories["contract_failure"] + categories["unobserved_citation"]) / count,
        "tool_usage_failure_rate": categories["tool_usage_failure"] / count,
        "operational_fault_rate": categories["operational_fault"] / count,
        "tool_calls_mean": sum(tool_calls) / count,
        "model_calls_mean": sum(model_calls) / count,
    }


def diagnostic_profile(metrics: dict[str, float | int], categories: Counter[str]) -> dict[str, Any]:
    """Localize the lowest failing evolvable layer from judge-independent signals."""
    counts = Counter(categories)
    order = [
        ("L4", "retrieval_tools", counts.get("tool_usage_failure", 0)),
        (
            "L3",
            "evidence_memory",
            counts.get("reference_partially_cited", 0)
            + counts.get("reference_not_cited", 0)
            + counts.get("unobserved_citation", 0),
        ),
        (
            "L2",
            "loop_control",
            counts.get("budget_exhausted", 0) + counts.get("not_answered", 0) + counts.get("contract_failure", 0),
        ),
        ("L1", "research_planning", counts.get("reference_not_observed", 0)),
    ]
    suggested, name, count = "none", "none", 0
    for layer, layer_name, failures in order:
        if failures > 0:
            suggested, name, count = layer, layer_name, failures
            break
    if metrics.get("operational_fault_rate", 0) > 0:
        suggested, name = "invalidate", "infrastructure_fault"
    return {
        "suggested_layer": suggested,
        "layer_name": name,
        "failing_cases": count,
        "category_counts": dict(sorted(categories.items())),
    }


async def evaluate_instructions(
    build_runner: Callable[[str], Any],
    instructions: str,
    cases: list[RsiCase],
    *,
    collect_results: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run one fresh harness instantiation on locked host cases without persisting outputs."""
    runner = build_runner(instructions)
    results: dict[str, dict[str, Any]] = {}
    for case in cases:
        try:
            result = await runner.run(case.question)
        except Exception:  # noqa: BLE001 - provider details never cross the evaluation boundary
            result = {"status": "error", "termination_reason": "runtime_error"}
        results[case.case_id] = result if isinstance(result, dict) else {}
    categories = Counter(classify_result(results[case.case_id], case) for case in cases)
    metrics = _metrics(results, cases)
    evaluation = {
        "metrics": metrics,
        "diagnostic": diagnostic_profile(metrics, categories),
    }
    return evaluation, results if collect_results else {}


async def judge_results(
    judge: AgentLoop,
    cases: list[RsiCase],
    results: dict[str, dict[str, Any]],
) -> dict[str, int | float]:
    """Run the locked independent Judge without retaining answers or judge text."""
    accepted = 0
    faults = 0
    for case in cases:
        result = results.get(case.case_id, {})
        request = json.dumps(
            {
                "question": case.question,
                "reference_answer": case.reference_answer,
                "reference_chunk_ids": case.reference_chunk_ids,
                "solver_answer": result.get("answer", ""),
                "citations": result.get("citations", []),
            },
            ensure_ascii=False,
        )
        try:
            outcome = await judge.run(request)
        except Exception:  # noqa: BLE001 - keep provider errors payload-free
            outcome = {"status": "error", "termination_reason": "runtime_error"}
        parsed = outcome.get("result", {}) if isinstance(outcome, dict) else {}
        if outcome.get("status") == "completed" and isinstance(parsed.get("accepted"), bool):
            accepted += int(parsed["accepted"])
        else:
            faults += 1
    return {
        "case_count": len(cases),
        "accepted": accepted,
        "judge_accept_rate": accepted / len(cases),
        "judge_faults": faults,
    }


def metric_delta(candidate: dict[str, float | int], baseline: dict[str, float | int]) -> dict[str, float]:
    keys = (
        "answer_success_rate",
        "reference_citation_recall",
        "answer_contract_rate",
        "reference_coverage",
        "citation_validity",
        "not_answered_rate",
        "budget_exhausted_rate",
        "contract_failure_rate",
        "tool_usage_failure_rate",
        "operational_fault_rate",
        "tool_calls_mean",
        "model_calls_mean",
    )
    return {key: round(float(candidate[key]) - float(baseline[key]), 6) for key in keys}


__all__ = [
    "JudgeVerdict",
    "RsiCase",
    "build_judge_loop",
    "classify_result",
    "diagnostic_profile",
    "evaluate_instructions",
    "judge_results",
    "load_dataset",
    "metric_delta",
]
