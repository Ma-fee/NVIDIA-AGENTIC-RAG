# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Diagnosis capability tools for the Meta Controller."""

from __future__ import annotations

from langchain_core.tools import tool

from ...agents.diagnostician import diagnose
from ...contracts import FailureCase
from ...contracts import WorkbenchError
from ...memory.case_store import StateStore
from ...runtime.evidence import build_failure_evidence


def diagnosis_tools(state_store: StateStore):
    @tool("diagnose_case")
    async def diagnose_case(case_json: str) -> str:
        """Generate local competing failure hypotheses from a structural FailureCase artifact."""

        try:
            case = FailureCase.model_validate_json(case_json)
            if case.case_id != state_store.case_id:
                raise ValueError("failure case does not match the evolution session")
            failure_event_id = state_store.record_failure(build_failure_evidence(case))
            report = await diagnose(case)
            primary_metric = (
                "reference_citation_rate"
                if case.signal == "reference_not_cited"
                else "answer_contract_rate"
                if case.signal == "answer_contract_error"
                else "diagnostic evidence sufficiency"
            )
            for hypothesis in report.evolution_hypotheses:
                hypothesis.failure_event_id = failure_event_id
                hypothesis.session_id = case.session_id or case.case_id
                hypothesis.primary_metric = primary_metric
                hypothesis.required_cases = [case.qa_case_id or case.case_id]
            state_store.record_diagnosis(report)
            return report.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Diagnosis rejected ({type(exc).__name__})."

    return [
        diagnose_case,
    ]
