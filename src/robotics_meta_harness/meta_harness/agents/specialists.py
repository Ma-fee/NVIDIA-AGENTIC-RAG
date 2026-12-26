# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Role prompt and AgentLoop assembly for Meta Harness specialists."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from robotics_meta_harness.common import load_prompt
from robotics_meta_harness.common import render_prompt_template
from robotics_meta_harness.harness.assembly import build_agent_loop
from robotics_meta_harness.harness.contracts import HarnessComponents

from ..configuration import AgentAssemblyConfig
from ..configuration import load_agent_prompt
from ..runtime.candidate_snapshots import save_candidate_snapshot

_save_candidate_snapshot = save_candidate_snapshot

ROLE_DESCRIPTIONS = {
    "diagnostician": "Investigates structural failures and returns competing falsifiable hypotheses.",
    "researcher": "Explores approved public research and returns evidence receipts.",
    "builder": "Produces a versioned candidate plan from approved artifacts.",
}


def _prompts(prompts_dir: Path) -> dict[str, str]:
    return {
        "diagnostician": render_prompt_template(
            load_prompt(prompts_dir, "diagnostician"), case_artifact="Provided in the delegated task."
        ),
        "researcher": render_prompt_template(
            load_prompt(prompts_dir, "researcher"), public_ticket="Provided in the delegated task."
        ),
        "builder": render_prompt_template(
            load_prompt(prompts_dir, "builder"),
            case_artifact="Provided in the delegated task.",
            diagnostic_report="Provided in the delegated task.",
            research_brief="Optional; provided in the delegated task.",
        ),
    }


def build_specialist_agents(
    *,
    model: BaseChatModel,
    workspace_root: Path,
    evolution_root: Path,
    approvals: dict[str, bool],
    agent_tools: Mapping[str, list[BaseTool]] | None = None,
    middleware: list[Any] | None = None,
    max_tool_calls: int = 8,
    max_model_calls: int = 12,
    agent_specs: Mapping[str, AgentAssemblyConfig] | None = None,
    agent_models: Mapping[str, BaseChatModel] | None = None,
    prompt_base_directory: Path | None = None,
    prompt_values: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build independent AgentLoops from role prompts and externally supplied tools.

    The path and approval arguments remain part of the assembly contract so a host can
    use them while constructing tools. This function itself never creates filesystem,
    Bash, retrieval, research, or delegation tools.
    """
    del workspace_root, evolution_root, approvals
    supplied = agent_tools or {}
    specs = agent_specs or {}
    prompts = _prompts(Path(__file__).parent.parent / "prompts")
    agents: dict[str, Any] = {}
    for name, default_prompt in prompts.items():
        spec = specs.get(name, AgentAssemblyConfig())
        prompt = (
            load_agent_prompt(
                spec,
                default_directory=Path(__file__).parent.parent / "prompts",
                default_name=name,
                base_directory=prompt_base_directory or Path.cwd(),
                template_values=dict(prompt_values or {}),
            )
            if spec.prompt is not None or spec.prompt_file is not None or spec.skills
            else default_prompt
        )
        agent_model = (agent_models or {}).get(name, model)
        tools = list(supplied.get(name, []))
        components = HarnessComponents.defaults(model=agent_model, prompt=prompt, tools=tools)
        if middleware:
            components = HarnessComponents(**{**components.__dict__, "middleware": tuple(middleware)})
        agents[name] = build_agent_loop(
            model=agent_model,
            prompt=prompt,
            tools=tools,
            components=components,
            max_tool_calls=spec.max_tool_calls if name in specs else max_tool_calls,
            max_model_calls=spec.max_model_calls if name in specs else max_model_calls,
            timeout_seconds=spec.timeout_seconds if name in specs else 180,
        )
    return agents
