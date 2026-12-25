# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Long-loop Meta Controller Agent with scoped workspace and capability tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend
from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import SandboxBackendProtocol
from deepagents.middleware.filesystem import FilesystemPermission
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from deep_researcher_agent.relay import deepagents_kwargs

from .specialists import build_specialist_agents


def build_controller_agent(
    model: BaseChatModel,
    *,
    workspace_root: Path,
    evolution_root: Path,
    system_prompt: str,
    capability_tools: list[BaseTool] | None = None,
    recursion_limit: int = 80,
    approvals: dict[str, bool] | None = None,
    research_tools: dict[str, object] | None = None,
    sandbox_backend: SandboxBackendProtocol | None = None,
    allow_workspace_read: bool = False,
    middleware: list[AgentMiddleware] | None = None,
):
    """Build a Controller with DeepAgents file tools and an optional host-owned isolated shell backend."""
    if sandbox_backend is None:
        sandbox_root = evolution_root / "sandbox"
        sandbox_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        sandbox = FilesystemBackend(root_dir=sandbox_root, virtual_mode=True)
    else:
        sandbox = sandbox_backend
    routes = {}
    permissions = [
        FilesystemPermission(operations=["write"], paths=["/workspace/**"], mode="deny"),
        FilesystemPermission(
            operations=["read"], paths=["/workspace/**"], mode="allow" if allow_workspace_read else "deny"
        ),
        FilesystemPermission(operations=["read", "write"], paths=["/**"], mode="allow"),
    ]
    if allow_workspace_read:
        routes["/workspace/"] = FilesystemBackend(root_dir=workspace_root, virtual_mode=True)
    backend = CompositeBackend(default=sandbox, routes=routes)
    subagents = build_specialist_agents(
        model=model,
        workspace_root=workspace_root,
        evolution_root=evolution_root,
        approvals=approvals or {},
        research_tools=research_tools,
        middleware=middleware,
    )
    deepagent_options = deepagents_kwargs({})
    deepagent_options["middleware"] = [*deepagent_options.get("middleware", []), *(middleware or [])]
    return create_deep_agent(
        model=model,
        tools=capability_tools or [],
        system_prompt=system_prompt,
        subagents=subagents,
        backend=backend,
        permissions=permissions,
        name="meta_controller",
        **deepagent_options,
    )


async def run_controller(agent: Any, request: str, *, recursion_limit: int = 80) -> str:
    """Run the controller until it decides to stop or the graph recursion budget is exhausted."""
    try:
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": request}]},
            config={"recursion_limit": recursion_limit},
        )
    except Exception as exc:
        return json.dumps({"status": "error", "error": f"controller failed ({type(exc).__name__})"})
    messages = result.get("messages", [])
    if not messages:
        return json.dumps({"status": "error", "error": "controller returned no messages"})
    content = messages[-1].content
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
