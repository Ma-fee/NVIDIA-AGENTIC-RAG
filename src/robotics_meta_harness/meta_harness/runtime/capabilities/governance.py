# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Governance capability tools for the Meta Controller."""

from __future__ import annotations

from langchain_core.tools import tool

from ...memory.case_store import StateStore


def governance_tools(state_store: StateStore):
    @tool("request_evolution_approval")
    async def request_evolution_approval(capability: str, rationale: str) -> str:
        """Record a request for operator approval; this tool cannot grant approval."""
        if capability not in {
            "public_ticket",
            "share_code",
            "diagnostic_experiment",
            "candidate_trial",
            "publish_candidate",
        }:
            return "Approval capability is not recognized."
        state_store.request_approval(f"{capability}: {rationale[:1000]}")
        return f"Approval requested for {capability}; wait for the operator before proceeding."

    return [
        request_evolution_approval,
    ]
