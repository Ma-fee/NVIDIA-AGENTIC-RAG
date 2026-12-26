# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Diagnosis capability tools for the Meta Controller."""

from __future__ import annotations

from langchain_core.tools import tool

from ...agents.diagnostician import diagnose
from ...contracts import FailureCase
from ...contracts import WorkbenchError
from ...memory.case_store import StateStore


def diagnosis_tools(state_store: StateStore):
    @tool("diagnose_case")
    async def diagnose_case(case_json: str) -> str:
        """Generate local competing failure hypotheses from a structural FailureCase artifact."""

        try:
            case = FailureCase.model_validate_json(case_json)
            report = await diagnose(case)
            state_store.record_diagnosis(report)
            return report.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Diagnosis rejected ({type(exc).__name__})."

    return [
        diagnose_case,
    ]
