# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose bounded capability groups exposed to the Meta Controller."""

from __future__ import annotations

from pathlib import Path

from langchain_core.tools import BaseTool

from ..memory.case_store import StateStore
from .capabilities.diagnosis import diagnosis_tools
from .capabilities.experiments import experiment_tools
from .capabilities.governance import governance_tools
from .capabilities.memory import memory_tools
from .capabilities.planning import planning_tools
from .capabilities.promotion import promotion_tools
from .capabilities.snapshots import snapshot_tools
from .capabilities.trial import trial_tools


def build_capability_tools(
    *,
    state_store: StateStore,
    target_context,
    retrieval_url: str,
    builder,
    llm,
    tool_group,
    research_model,
    search,
    contents,
    web_provider: str,
    evolution_root: Path,
    reviewed_datasets: dict[str, str],
    approved_trial_versions: dict[str, str],
    approvals: dict[str, bool],
    registered_research_tools: list[BaseTool],
) -> list[BaseTool]:
    """Build the complete, explicitly bounded tool surface for one controller invocation."""
    return [
        *memory_tools(state_store),
        *diagnosis_tools(state_store),
        *planning_tools(target_context, research_model, approvals, state_store, evolution_root),
        *registered_research_tools,
        *experiment_tools(state_store, retrieval_url, approvals),
        *snapshot_tools(evolution_root, case_id=state_store.case_id),
        *trial_tools(
            state_store,
            evolution_root,
            builder,
            llm,
            tool_group,
            reviewed_datasets,
            approvals,
            approved_versions=approved_trial_versions,
        ),
        *promotion_tools(state_store),
        *governance_tools(state_store),
    ]
