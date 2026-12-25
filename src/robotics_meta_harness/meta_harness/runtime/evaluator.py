# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate Retrieval QA decision-instruction candidates on a reviewed fixed case set."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

from pydantic import Field

from deep_researcher_agent.common import load_prompt
from deep_researcher_agent.common import render_prompt_template
from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.data_models.component_ref import FunctionGroupRef
from nat.data_models.component_ref import LLMRef
from robotics_meta_harness.harness.contracts import EVOLUTION_PLACEHOLDER
from robotics_meta_harness.target_agent.retrieval_qa.runner import RetrievalQARunner

from ..contracts import Artifact
from ..contracts import CandidatePlan
from ..contracts import CandidateTrialReport
from ..contracts import WorkbenchError


class ReviewedQACase(Artifact):
    case_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=10000)
    reference_chunk_ids: list[str] = Field(min_length=1, max_length=50)
    group: str = Field(default="default", min_length=1, max_length=80)


async def build_instruction_runners(
    builder: Builder,
    llm: LLMRef,
    tool_group: FunctionGroupRef,
    candidate_instructions: str,
    *,
    max_tool_calls: int = 5,
    max_model_calls: int = 8,
    timeout_seconds: float = 120,
) -> tuple[RetrievalQARunner, RetrievalQARunner]:
    """Build isolated baseline and candidate QA runners with identical models and tools."""
    model = await builder.get_llm(llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    all_tools = await builder.get_tools(tool_names=[tool_group], wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    group = str(tool_group)
    names = {f"{group}__{suffix}" for suffix in ("search_chunks_hybrid", "list_sections", "read_section_chunks")}
    tools = [item for item in all_tools if item.name in names]
    if {item.name for item in tools} != names:
        raise WorkbenchError("candidate trial requires the configured QA retrieval tool group")
    evidence_tools = {f"{group}__search_chunks_hybrid", f"{group}__read_section_chunks"}
    prompt_path = Path(__file__).parents[2] / "target_agent" / "retrieval_qa" / "prompts"
    template = load_prompt(prompt_path, "agent")
    baseline_prompt = render_prompt_template(template, decision_instructions=EVOLUTION_PLACEHOLDER)
    candidate_prompt = render_prompt_template(template, decision_instructions=candidate_instructions)
    common = {
        "model": model,
        "tools": tools,
        "evidence_tools": evidence_tools,
        "max_tool_calls": max_tool_calls,
        "max_model_calls": max_model_calls,
        "timeout_seconds": timeout_seconds,
    }
    return (
        RetrievalQARunner(prompt=baseline_prompt, **common),
        RetrievalQARunner(prompt=candidate_prompt, **common),
    )


async def _score(runner: Any, cases: list[ReviewedQACase]) -> tuple[float, dict[str, bool]]:
    results = {}
    for case in cases:
        result = await runner.run(case.question)
        cited = set(result.get("citations", []))
        results[case.case_id] = result.get("status") == "answered" and bool(
            cited.intersection(case.reference_chunk_ids)
        )
    return sum(results.values()) / len(results), results


async def run_candidate_trial(
    case_id: str,
    plan: CandidatePlan,
    cases: list[ReviewedQACase],
    baseline_runner: Any,
    candidate_runner: Any,
    *,
    parent_version: str = "placeholder-0",
    candidate_version_id: str = "unmaterialized",
) -> CandidateTrialReport:
    """Compare baseline and candidate instructions on identical reviewed cases and fixed constraints."""
    if plan.case_id != case_id or plan.decision != "propose" or plan.proposal is None:
        raise WorkbenchError("candidate trial requires a proposal for the current case")
    instructions = plan.proposal.decision_instructions
    if not instructions or EVOLUTION_PLACEHOLDER in instructions:
        raise WorkbenchError("candidate trial requires decision_instructions that replaces <EVOLVE>")
    if not cases or len(cases) > 20:
        raise WorkbenchError("candidate trial requires between one and twenty reviewed QA cases")
    if len({item.case_id for item in cases}) != len(cases):
        raise WorkbenchError("reviewed QA case identifiers must be unique")
    try:
        async with asyncio.timeout(3600):
            baseline, baseline_by_case = await _score(baseline_runner, cases)
            candidate, candidate_by_case = await _score(candidate_runner, cases)
    except TimeoutError:
        raise WorkbenchError("candidate QA trial timed out") from None
    except Exception as exc:
        raise WorkbenchError(f"candidate QA trial failed ({type(exc).__name__})") from None
    groups = {item.case_id: item.group for item in cases}
    group_names = set(groups.values())
    constraints_satisfied = all(
        sum(candidate_by_case[item.case_id] for item in cases if item.group == group)
        >= sum(baseline_by_case[item.case_id] for item in cases if item.group == group)
        for group in group_names
    )
    outcome = "improved" if candidate > baseline and constraints_satisfied else "no_improvement"
    return CandidateTrialReport(
        case_id=case_id,
        candidate_id=f"candidate-{hashlib.sha256(instructions.encode()).hexdigest()[:12]}",
        candidate_version_id=candidate_version_id,
        parent_version=parent_version,
        primary_metric="fraction of reviewed cases answered with at least one reviewed reference citation",
        baseline_value=baseline,
        candidate_value=candidate,
        constraints_satisfied=constraints_satisfied,
        outcome=outcome,
        decision_instructions_sha256=hashlib.sha256(instructions.encode()).hexdigest(),
        scope_limits=[
            f"Compared {len(cases)} fixed reviewed cases with identical runner tools and model configuration.",
            "A cited reference membership check is a proxy metric and does not establish semantic answer correctness.",
            "No target source, evaluation criteria, case labels, or release version were changed.",
        ],
    )
