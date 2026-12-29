# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AgentLoop based Meta Controller with explicitly injected collaboration tools."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from robotics_meta_harness.harness.assembly import build_agent_loop
from robotics_meta_harness.harness.assembly import build_delegation_tools
from robotics_meta_harness.harness.contracts import HarnessComponents

from ..configuration import AgentAssemblyConfig
from ..configuration import load_agent_prompt
from .specialists import build_specialist_agents


class ControllerResultProcessor:
    """Adapt the controller's concise text response to the generic loop contract."""

    def process(self, name: str, output: str, state: dict[str, Any]) -> str | None:
        return None

    def parse_answer(self, content: Any, state: dict[str, Any]) -> dict[str, Any] | str:
        if not isinstance(content, str) or not content.strip():
            return "invalid_answer"
        return {"status": "completed", "answer": content}


def build_controller_agent(
    model: BaseChatModel,
    *,
    system_prompt: str,
    recursion_limit: int = 80,
    middleware: list[Any] | None = None,
    agent_tools: Mapping[str, list[BaseTool]] | None = None,
    controller_tools: list[BaseTool] | None = None,
    agent_spec: AgentAssemblyConfig | None = None,
    agent_specs: Mapping[str, AgentAssemblyConfig] | None = None,
    agent_models: Mapping[str, BaseChatModel] | None = None,
    controller_model: BaseChatModel | None = None,
    prompt_base_directory: Path | None = None,
    prompt_values: dict[str, Any] | None = None,
):
    """Build the controller from injected tools and independent specialist AgentLoops."""
    controller_model = controller_model or model
    controller_spec = agent_spec or (agent_specs or {}).get("controller") or AgentAssemblyConfig()
    if controller_spec.prompt is not None or controller_spec.prompt_file is not None or controller_spec.skills:
        system_prompt = load_agent_prompt(
            controller_spec,
            default_directory=Path(__file__).parent.parent / "prompts",
            default_name="controller",
            base_directory=prompt_base_directory or Path.cwd(),
            template_values=prompt_values,
        )
    specialist_tool_map = {name: list(tools) for name, tools in (agent_tools or {}).items()}
    specialist_agents = build_specialist_agents(
        model=controller_model,
        middleware=middleware,
        agent_tools=specialist_tool_map,
        agent_specs=agent_specs,
        agent_models=agent_models,
        prompt_base_directory=prompt_base_directory,
        prompt_values=prompt_values,
    )
    tools = [*(controller_tools or []), *build_delegation_tools(specialist_agents)]
    base = HarnessComponents.defaults(model=controller_model, prompt=system_prompt, tools=tools)
    base = HarnessComponents(
        **{
            **base.__dict__,
            "middleware": tuple(middleware or []),
            "tool_result_processor": ControllerResultProcessor(),
        }
    )
    return build_agent_loop(
        model=controller_model,
        prompt=system_prompt,
        tools=tools,
        components=base,
        max_tool_calls=controller_spec.max_tool_calls if agent_spec is not None else recursion_limit,
        max_model_calls=controller_spec.max_model_calls if agent_spec is not None else recursion_limit,
        timeout_seconds=controller_spec.timeout_seconds if agent_spec is not None else 300,
    )
