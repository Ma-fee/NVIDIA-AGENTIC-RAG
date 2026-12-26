# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experiments capability tools for the Meta Controller."""

from __future__ import annotations

from langchain_core.tools import tool

from ...contracts import EvolutionAgenda
from ...contracts import FailureCase
from ...contracts import WorkbenchError
from ...runtime.experiment import run_diagnostic_experiment
from ...runtime.governance import require_approval


def experiment_tools(state_store, retrieval_url, approvals):
    @tool("run_registered_diagnostic")
    async def run_registered_diagnostic(case_json: str, agenda_json: str) -> str:
        """Run an approved registered read-only diagnostic experiment with reviewed case parameters."""

        try:
            require_approval(approvals.get("diagnostic_experiment", False), "diagnostic experiment")
            case = FailureCase.model_validate_json(case_json)
            agenda = EvolutionAgenda.model_validate_json(agenda_json)
            if agenda.search_api_call_budget > state_store.snapshot().remaining_budget.retrieval_calls:
                return "Diagnostic experiment exceeds the remaining retrieval budget."
            report = await run_diagnostic_experiment(case, agenda, retrieval_url=retrieval_url)
            state_store.record_experiment(report)
            return report.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Diagnostic experiment rejected ({type(exc).__name__})."

    return [
        run_registered_diagnostic,
    ]
