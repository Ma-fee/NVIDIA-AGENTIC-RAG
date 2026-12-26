# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic composition entry points for AgentLoop based agents."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langchain_core.tools import BaseTool
from langchain_core.tools import tool

from .agent_loop import AgentLoop
from .contracts import HarnessComponents


def compile_tool_agent(components: HarnessComponents, *, name: str, system_prompt: str | None = None) -> AgentLoop:
    """Compatibility wrapper returning the shared AgentLoop."""
    prompt = system_prompt if system_prompt is not None else components.prompt_context.system_prompt()
    return build_agent_loop(
        model=components.model,
        prompt=prompt,
        tools=components.tool_registry.tools(),
        components=components,
        max_model_calls=12,
        max_tool_calls=8,
    )


def tool_agent_components(*, model: Any, prompt: str, tools: list[Any]) -> HarnessComponents:
    """Build standard components while retaining host supplied tool boundaries."""
    return HarnessComponents.defaults(model=model, prompt=prompt, tools=tools)


def build_agent_loop(
    *,
    model: Any,
    prompt: str,
    tools: list[BaseTool],
    components: HarnessComponents | None = None,
    max_tool_calls: int = 8,
    max_model_calls: int = 12,
    timeout_seconds: float = 180,
    checkpointer: Any | None = None,
) -> AgentLoop:
    """Build one AgentLoop from host supplied tools and policy components.

    This function deliberately does not inspect tool names or add capabilities. A caller
    decides whether this agent receives retrieval, filesystem, Bash, delegation, or no tools.
    """
    return AgentLoop(
        model,
        tools,
        prompt,
        components=components or HarnessComponents.defaults(model=model, prompt=prompt, tools=tools),
        max_tool_calls=max_tool_calls,
        max_model_calls=max_model_calls,
        timeout_seconds=timeout_seconds,
        checkpointer=checkpointer,
    )


def build_delegation_tool(name: str, description: str, agent: AgentLoop) -> BaseTool:
    """Expose an AgentLoop as an explicitly granted tool.

    The task should identify files in the shared workspace. The returned JSON is a
    small invocation envelope; durable collaboration artifacts stay in that workspace.
    """
    if not name.isidentifier():
        raise ValueError("delegation tool name must be a Python identifier")

    @tool(name, description=description)
    async def delegate(task: str, session_id: str | None = None) -> str:
        if not isinstance(task, str) or not task.strip():
            return json_error("invalid delegation task")
        result = await agent.run(task, session_id=session_id)
        return _result_json(result)

    return delegate


def build_delegation_tools(agents: Mapping[str, AgentLoop]) -> list[BaseTool]:
    """Create delegation tools from an externally assembled specialist mapping."""
    return [
        build_delegation_tool(
            f"delegate_{name}",
            f"Delegate a bounded task to the {name} AgentLoop. Use shared workspace artifacts for collaboration.",
            agent,
        )
        for name, agent in agents.items()
    ]


def _result_json(result: dict[str, Any]) -> str:
    import json

    return json.dumps(
        {
            "status": result.get("status"),
            "termination_reason": result.get("termination_reason"),
            "result": result.get("result", {}),
            "output": result.get("output", ""),
        },
        ensure_ascii=False,
    )


def json_error(message: str) -> str:
    import json

    return json.dumps({"status": "error", "error": message}, ensure_ascii=False)
