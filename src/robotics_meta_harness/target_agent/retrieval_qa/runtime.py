# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime compiler boundaries for LangGraph and DeepAgents AgentLoops."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from typing import Protocol

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from deepagents.middleware.filesystem import FilesystemPermission
from deepagents.middleware.skills import SkillsMiddleware
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from robotics_meta_harness.harness.contracts import SkillRegistry


class GraphRuntime(Protocol):
    """Compile a graph-backed AgentLoop that supports asynchronous invocation."""

    def compile_graph(self, graph: Any, *, name: str, checkpointer: BaseCheckpointSaver | None = None) -> Any: ...


class LangGraphRuntime(GraphRuntime):
    """Compile the target's explicit StateGraph loop with LangGraph."""

    def compile_graph(
        self,
        graph: Any,
        *,
        name: str = "robotics_retrieval_qa",
        checkpointer: BaseCheckpointSaver | None = None,
    ) -> CompiledStateGraph:
        return graph.compile(name=name, checkpointer=checkpointer)


def readonly_skill_permissions() -> list[FilesystemPermission]:
    """Allow DeepAgents to read packaged Skills while denying all filesystem writes."""
    return [
        FilesystemPermission(operations=["read"], paths=["/skills", "/skills/**"], mode="allow"),
        FilesystemPermission(operations=["write"], paths=["/skills/**"], mode="deny"),
        FilesystemPermission(operations=["read", "write"], paths=["/**"], mode="deny"),
    ]


class DeepAgentsRuntime:
    """Compile an optional DeepAgents agent with approved tools and progressive SkillsMiddleware."""

    def compile_agent(
        self,
        *,
        model: Any,
        tools: list[BaseTool],
        system_prompt: str,
        name: str,
        skill_backend: Any | None = None,
        skill_sources: list[str | tuple[str, str]] | None = None,
        skill_registry: SkillRegistry | None = None,
    ) -> CompiledStateGraph:
        middleware = []
        if skill_registry is not None:
            skill_backend = skill_backend or FilesystemBackend(root_dir=str(Path(__file__).parent), virtual_mode=True)
            skill_sources = skill_sources or ["/skills/"]
        if skill_sources:
            if skill_backend is None:
                raise ValueError("skill sources require an explicit read-only backend")
            middleware.append(SkillsMiddleware(backend=skill_backend, sources=skill_sources))
        permissions = readonly_skill_permissions() if skill_sources else None
        return create_deep_agent(
            model=model,
            tools=tools,
            system_prompt=system_prompt,
            middleware=middleware,
            backend=skill_backend,
            permissions=permissions,
            name=name,
        )


def build_graph_runtime(name: str = "langgraph") -> GraphRuntime:
    """Resolve the runtime that compiles the explicit target AgentLoop graph."""
    if name == "langgraph":
        return LangGraphRuntime()
    raise ValueError("the explicit Retrieval QA AgentLoop graph requires the langgraph runtime")
