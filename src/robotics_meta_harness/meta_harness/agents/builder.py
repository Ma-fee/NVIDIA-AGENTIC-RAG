# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate one bounded candidate from an eligible evolution hypothesis."""

from __future__ import annotations

import asyncio
import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.messages import SystemMessage
from pydantic import ValidationError

from robotics_meta_harness.harness.contracts import EVOLUTION_PLACEHOLDER

from ..contracts import CandidatePlan
from ..contracts import EvolutionHypothesis
from ..contracts import WorkbenchError
from ..targets.workspace import TargetExcerpt

SYSTEM = """You are the V1 Harness Builder for a robotics document retrieval QA agent. Generate exactly one
minimal, falsifiable CandidatePlan from the supplied eligible EvolutionHypothesis and approved target snapshot.
The only editable component is retrieval_qa.decision_instructions. Write a full replacement of the currently active
instructions, retaining behavior unrelated to the hypothesis. Do not include the <EVOLVE> placeholder.
Record the source hypothesis, parent version, expected fixes, expected regressions, expected metric deltas,
regression risks, and explicit rejection conditions. Do not change tools, tool schemas, evaluator rules, labels,
budgets, model selection, release configuration, or target source code. Do not invent evidence or cases: expected
case IDs must come from the hypothesis. The candidate is an artifact for a later trial and approval, never a
release instruction. Return only JSON matching the supplied schema.
"""


async def build_candidate_from_hypothesis(
    hypothesis: EvolutionHypothesis,
    excerpts: list[TargetExcerpt],
    model: BaseChatModel | None,
    *,
    parent_version: str = "placeholder-0",
    baseline_instructions: str = EVOLUTION_PLACEHOLDER,
    role_prompt: str | None = None,
) -> CandidatePlan:
    """Generate one V1 candidate from an eligible evolution hypothesis."""
    if not hypothesis.eligible_for_candidate:
        raise WorkbenchError("evolution hypothesis is not eligible for a candidate")
    if hypothesis.target_component != "retrieval_qa.decision_instructions":
        raise WorkbenchError("candidate generation is limited to decision_instructions in V1")
    if not excerpts or model is None:
        raise WorkbenchError("candidate generation requires an authorized target snapshot and model")
    inputs = {
        "hypothesis": hypothesis.model_dump(mode="json"),
        "allowed_target_symbols": [excerpt.symbol for excerpt in excerpts],
        "parent_version": parent_version,
        "active_decision_instructions": baseline_instructions,
        "constraints": {
            "target_component": "retrieval_qa.decision_instructions",
            "replace_placeholder": EVOLUTION_PLACEHOLDER,
            "do_not_change": ["tools", "tool schemas", "evaluator", "labels", "budgets", "release config"],
        },
    }
    schema = json.dumps(CandidatePlan.model_json_schema())
    try:
        async with asyncio.timeout(60):
            result = await model.bind(response_format={"type": "json_object"}).ainvoke(
                [
                    SystemMessage(f"{role_prompt or ''}\n{SYSTEM}\nReturn only JSON matching this schema: {schema}"),
                    HumanMessage(json.dumps(inputs, ensure_ascii=False)),
                ]
            )
        payload = json.loads(result.content)
        payload["case_id"] = hypothesis.case_id
        payload["session_id"] = hypothesis.session_id or hypothesis.case_id
        payload["qa_case_id"] = hypothesis.required_cases[0]
        payload["source_failure_event_id"] = hypothesis.failure_event_id
        payload["source_failure_signal"] = (
            "reference_not_cited" if hypothesis.primary_metric == "reference_citation_rate" else "answer_contract_error"
        )
        payload["primary_metric"] = hypothesis.primary_metric
        payload["target_context"] = [excerpt.model_dump(exclude={"code"}) for excerpt in excerpts]
        payload["parent_version"] = parent_version
        payload["source_hypothesis_id"] = hypothesis.hypothesis_id
        plan = CandidatePlan.model_validate(payload)
    except TimeoutError:
        raise WorkbenchError("candidate generation timed out") from None
    except (ValidationError, TypeError, ValueError, json.JSONDecodeError):
        raise WorkbenchError("candidate did not match the artifact contract") from None
    except Exception as exc:
        raise WorkbenchError(f"candidate generation provider call failed ({type(exc).__name__})") from None
    if plan.decision != "propose" or not plan.proposal or not plan.proposal.decision_instructions:
        raise WorkbenchError("eligible evolution hypothesis did not produce a candidate")
    if EVOLUTION_PLACEHOLDER in plan.proposal.decision_instructions:
        raise WorkbenchError("candidate must replace the <EVOLVE> placeholder")
    if not plan.expected_fixes or not plan.rejection_conditions:
        raise WorkbenchError("candidate must declare expected fixes and rejection conditions")
    if not plan.regression_risks:
        raise WorkbenchError("candidate must declare regression risks")
    allowed_cases = set(hypothesis.required_cases)
    if not set(plan.expected_fixes) <= allowed_cases or not set(plan.expected_regressions) <= allowed_cases:
        raise WorkbenchError("candidate named a case outside the evolution hypothesis")
    if plan.source_hypothesis_id != hypothesis.hypothesis_id:
        raise WorkbenchError("candidate source hypothesis does not match the requested hypothesis")
    if plan.session_id not in {None, hypothesis.session_id or hypothesis.case_id}:
        raise WorkbenchError("candidate session does not match the hypothesis")
    if plan.source_failure_event_id != hypothesis.failure_event_id:
        raise WorkbenchError("candidate failure event does not match the hypothesis")
    if plan.primary_metric != hypothesis.primary_metric:
        raise WorkbenchError("candidate primary metric does not match the hypothesis")
    if not set(plan.proposal.target_symbols) <= {excerpt.symbol for excerpt in excerpts}:
        raise WorkbenchError("candidate named a target symbol outside the supplied snapshot")
    return plan
