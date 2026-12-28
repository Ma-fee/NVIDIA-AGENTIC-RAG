# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only promotion evaluation exposed to the Meta Controller."""

import json

from langchain_core.tools import tool

from ...contracts import WorkbenchError
from ...memory.case_store import StateStore
from ...runtime.promotion import evaluate_promotion


def promotion_tools(state_store: StateStore):
    @tool("evaluate_candidate_promotion")
    async def evaluate_candidate_promotion(trial_id: str) -> str:
        """Evaluate a recorded trial by ID without exposing private split metrics or granting approval."""
        try:
            report = state_store.read_candidate_trial(trial_id)
            decision = evaluate_promotion(report)
            return json.dumps({"trial_id": trial_id, "status": decision.status})
        except (ValueError, WorkbenchError) as exc:
            return f"Promotion evaluation rejected ({type(exc).__name__})."

    return [evaluate_candidate_promotion]
