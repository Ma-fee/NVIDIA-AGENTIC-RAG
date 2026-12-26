# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""YAML driven Meta Harness agent assembly helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool
from langchain_core.tools import StructuredTool
from pydantic import BaseModel
from pydantic import Field

from nat.builder.builder import Builder
from nat.data_models.component_ref import FunctionGroupRef
from nat.data_models.component_ref import FunctionRef
from nat.data_models.component_ref import LLMRef
from robotics_meta_harness.common import load_prompt
from robotics_meta_harness.common import render_prompt_template
from robotics_meta_harness.harness import filesystem_tools


class FilesystemAgentConfig(BaseModel):
    enabled: bool = False
    tools: list[str] = Field(default_factory=lambda: ["ls", "read_file", "write_file", "edit_file", "glob", "grep"])


class AgentAssemblyConfig(BaseModel):
    model: LLMRef | None = None
    prompt_file: str | None = None
    prompt: str | None = None
    skills: list[str] = Field(default_factory=list)
    tools: list[FunctionRef] = Field(default_factory=list)
    tool_groups: list[FunctionGroupRef] = Field(default_factory=list)
    tool_descriptions: dict[str, str] = Field(default_factory=dict)
    runtime_tools: list[str] = Field(default_factory=list)
    filesystem: FilesystemAgentConfig = Field(default_factory=FilesystemAgentConfig)
    max_tool_calls: int = Field(default=8, ge=0, le=300)
    max_model_calls: int = Field(default=12, ge=1, le=300)
    timeout_seconds: float = Field(default=180, gt=0, le=3600)


def resolve_path(value: str, *, base_directory: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base_directory / path)


def load_agent_prompt(
    spec: AgentAssemblyConfig,
    *,
    default_directory: Path,
    default_name: str,
    base_directory: Path,
    template_values: dict[str, Any] | None = None,
) -> str:
    if spec.prompt is not None:
        prompt = spec.prompt
    elif spec.prompt_file is not None:
        path = resolve_path(spec.prompt_file, base_directory=base_directory)
        prompt = load_prompt(path.parent, path.name)
    else:
        prompt = load_prompt(default_directory, default_name)
    prompt = render_prompt_template(prompt, **(template_values or {}))
    skill_text = []
    for skill in spec.skills:
        path = resolve_path(skill, base_directory=base_directory)
        skill_text.append(f"\n\n## Skill: {path.stem}\n{path.read_text(encoding='utf-8')}")
    return prompt + "".join(skill_text)


async def resolve_configured_tools(
    builder: Builder,
    spec: AgentAssemblyConfig,
    *,
    workspace_root: Path,
) -> list[BaseTool]:
    tools: list[BaseTool] = []
    for reference in spec.tools:
        function = await builder.get_function(reference)
        tools.append(nat_function_tool(function))
    for reference in spec.tool_groups:
        group = await builder.get_function_group(reference)
        for function in (await group.get_all_functions()).values():
            tools.append(nat_function_tool(function))
    if spec.filesystem.enabled:
        tools.extend(filesystem_tools(workspace_root, tools=spec.filesystem.tools))
    return apply_tool_descriptions(tools, spec.tool_descriptions)


def nat_function_tool(function: Any) -> BaseTool:
    name = (
        getattr(function, "display_name", None) or getattr(function, "instance_name", None) or type(function).__name__
    )
    name = name.replace("__", "_").replace(".", "_")

    async def invoke(input: str) -> str:
        value = await function.ainvoke(input)
        return value if isinstance(value, str) else str(value)

    return StructuredTool.from_function(
        coroutine=invoke,
        name=name,
        description=getattr(function, "description", None) or f"Invoke configured NAT function {name}.",
    )


def apply_tool_descriptions(tools: list[BaseTool], descriptions: dict[str, str]) -> list[BaseTool]:
    result = []
    for item in tools:
        description = descriptions.get(item.name)
        result.append(item.model_copy(update={"description": description}) if description else item)
    return result
