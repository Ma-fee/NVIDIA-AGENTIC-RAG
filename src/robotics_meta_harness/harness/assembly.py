# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic composition entry points for agent implementations."""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent

from .contracts import HarnessComponents


def compile_tool_agent(components: HarnessComponents, *, name: str, system_prompt: str | None = None):
    """Compile a tool AgentLoop from shared components and the host supplied model/tools."""
    prompt = system_prompt if system_prompt is not None else components.prompt_context.system_prompt()
    return create_agent(
        model=components.model,
        tools=components.tool_registry.tools(),
        system_prompt=prompt,
        middleware=list(components.middleware),
        name=name,
    )


def tool_agent_components(*, model: Any, prompt: str, tools: list[Any]) -> HarnessComponents:
    """Build standard tool-agent components while retaining host-provided tool capability boundaries."""
    return HarnessComponents.defaults(model=model, prompt=prompt, tools=tools, evidence_tool_names=set())
