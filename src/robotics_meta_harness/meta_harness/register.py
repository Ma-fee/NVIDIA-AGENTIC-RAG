# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NAT registration for the autonomous robotics Harness Evolution System."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import Field

from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.component_ref import FunctionGroupRef
from nat.data_models.component_ref import FunctionRef
from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig
from robotics_meta_harness.common import load_prompt
from robotics_meta_harness.common import render_prompt_template
from robotics_meta_harness.harness import filesystem_tools

from .agents.controller import build_controller_agent
from .configuration import AgentAssemblyConfig
from .configuration import apply_tool_descriptions
from .configuration import resolve_configured_tools
from .contracts import Budget
from .memory.case_store import StateStore
from .runtime.capabilities.research import research_tools
from .runtime.capability_factory import build_capability_tools
from .targets.workspace import target_context


class MetaHarnessConfig(FunctionBaseConfig, name="meta_harness"):
    """Configure the autonomous Meta Controller and its workspace capability boundary."""

    llm: LLMRef
    web_search: FunctionRef | None = Field(default=None, description="Configured public Web search function")
    web_contents: FunctionRef | None = Field(default=None, description="Configured public page extraction function")
    web_provider: str = Field(default="tavily", pattern=r"^(tavily|you)$")
    workspace_root: str = Field(default=".", description="Read-only root containing the target agent workspace")
    evolution_root: str = Field(
        default="artifacts_out_meta", description="Private root for candidate and memory artifacts"
    )
    qa_tool_group: FunctionGroupRef = Field(default="robotics_chunk_tools")
    reviewed_datasets: dict[str, str] = Field(
        default_factory=dict,
        description="Host controlled experiment_id to immutable reviewed QA dataset JSON path mapping",
    )
    approved_trial_versions: dict[str, str] = Field(
        default_factory=dict, description="Host approved experiment_id to exact candidate snapshot ID mapping"
    )
    default_budget: Budget = Field(default_factory=lambda: Budget(model_calls=12, web_calls=4, retrieval_calls=12))
    recursion_limit: int = Field(default=100, ge=8, le=300)
    agents: dict[str, AgentAssemblyConfig] = Field(default_factory=dict)


class MetaHarnessWorkflowConfig(FunctionBaseConfig, name="meta_harness_workflow"):
    """Run the autonomous Meta Controller from one bounded task request."""

    agent: FunctionRef = Field(default="meta_harness")


@register_function(config_type=MetaHarnessConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def meta_harness(config: MetaHarnessConfig, builder: Builder):
    """Run a tool using Meta Controller over a scoped target workspace."""
    workspace_root = Path(config.workspace_root).resolve(strict=True)
    evolution_root = Path(config.evolution_root).resolve(strict=False)
    evolution_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    prompt_template = load_prompt(Path(__file__).parent / "prompts", "controller")
    model = await builder.get_llm(config.llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    configured_models = {}
    for name, spec in config.agents.items():
        if spec.model is not None:
            configured_models[name] = await builder.get_llm(spec.model, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    search = await builder.get_function(config.web_search) if config.web_search else None
    contents = await builder.get_function(config.web_contents) if config.web_contents else None

    async def run(request: str) -> str:
        try:
            payload = json.loads(request)
            if not isinstance(payload, dict):
                raise ValueError("request must be a JSON object")
            task = payload.get("task")
            if not isinstance(task, str) or not task.strip() or len(task) > 12000:
                raise ValueError("evolve requires a bounded task description")
            case_id = str(payload.get("case_id", "meta-session"))
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", case_id):
                raise ValueError("case_id must be a bounded path-safe identifier")
            case_root = evolution_root / case_id
            store = StateStore(case_root / "memory", case_id, budget=config.default_budget)
            approvals = {
                "public_ticket": bool(payload.get("approve_public_ticket")),
                "share_code": bool(payload.get("approve_share_code")),
                "candidate_trial": payload.get("approve_candidate_trial") is True,
            }
            collaboration_root = case_root / "workspace"
            collaboration_tools = filesystem_tools(
                collaboration_root,
                tools=["ls", "read_file", "write_file", "edit_file", "glob", "grep"],
            )
            configured_tools = {}
            for name, spec in config.agents.items():
                configured_tools[name] = await resolve_configured_tools(
                    builder,
                    spec,
                    workspace_root=collaboration_root,
                )
            configured_tools.setdefault("controller", [])
            if approvals["share_code"]:
                for name in ("controller", "diagnostician", "researcher", "builder"):
                    configured_tools.setdefault(name, [])
                    existing = {item.name for item in configured_tools[name]}
                    configured_tools[name].extend(item for item in collaboration_tools if item.name not in existing)
            public_research_tools = research_tools(store, model, search, contents, config.web_provider, approvals)
            capability_catalog = build_capability_tools(
                state_store=store,
                target_context=target_context,
                builder=builder,
                llm=config.llm,
                tool_group=config.qa_tool_group,
                research_model=model,
                search=search,
                contents=contents,
                web_provider=config.web_provider,
                evolution_root=evolution_root,
                reviewed_datasets=config.reviewed_datasets,
                approved_trial_versions=config.approved_trial_versions,
                approvals=approvals,
                registered_research_tools=public_research_tools,
            )
            capability_by_name = {item.name: item for item in capability_catalog}
            configured_controller_tools = configured_tools["controller"]
            controller_spec = config.agents.get("controller")
            if controller_spec is None or not controller_spec.runtime_tools:
                configured_controller_tools.extend(capability_catalog)
            else:
                configured_controller_tools.extend(
                    capability_by_name[name] for name in controller_spec.runtime_tools if name in capability_by_name
                )
            researcher_spec = config.agents.get("researcher", AgentAssemblyConfig())
            configured_tools["researcher"].extend(
                item for item in public_research_tools if item.name in researcher_spec.runtime_tools
            )
            for name, spec in config.agents.items():
                configured_tools[name] = apply_tool_descriptions(configured_tools.get(name, []), spec.tool_descriptions)
            configured_controller_tools = apply_tool_descriptions(
                configured_controller_tools,
                config.agents.get("controller", AgentAssemblyConfig()).tool_descriptions,
            )
            rendered_controller_prompt = render_prompt_template(
                prompt_template,
                case_id=case_id,
                budget=store.snapshot().remaining_budget.model_dump(),
                approve_public_ticket=approvals["public_ticket"],
                approve_share_code=approvals["share_code"],
                approve_candidate_trial=approvals["candidate_trial"],
            )
            agent = build_controller_agent(
                model,
                system_prompt=rendered_controller_prompt,
                recursion_limit=config.recursion_limit,
                controller_tools=configured_controller_tools,
                agent_tools=configured_tools,
                agent_specs=config.agents,
                agent_models=configured_models,
                controller_model=configured_models.get("controller"),
                prompt_base_directory=Path.cwd(),
                prompt_values={
                    "case_id": case_id,
                    "budget": store.snapshot().remaining_budget.model_dump(),
                    "approve_public_ticket": approvals["public_ticket"],
                    "approve_share_code": approvals["share_code"],
                    "approve_candidate_trial": approvals["candidate_trial"],
                    "case_artifact": "Provided in the delegated task.",
                    "public_ticket": "Provided in the delegated task.",
                    "evolution_hypothesis": "Provided in the delegated task.",
                },
            )
            request_context = {
                "task": task,
                "case_id": case_id,
                "workspace_root": str(workspace_root),
                "approvals": approvals,
                "budget": config.default_budget.model_dump(),
                "state": store.controller_view(),
            }
            result = await agent.run(json.dumps(request_context, ensure_ascii=False))
            if result.get("status") == "completed":
                return str(result.get("output", ""))
            return json.dumps(
                {
                    "status": result.get("status", "error"),
                    "termination_reason": result.get("termination_reason"),
                    "result": result.get("result", {}),
                },
                ensure_ascii=False,
            )
        except (ValueError, OSError, KeyError, TypeError) as exc:
            return json.dumps({"status": "error", "error": f"invalid Meta Harness request ({type(exc).__name__})"})

    yield FunctionInfo.from_fn(
        run, description="Autonomous Meta Controller with scoped workspace tools and evolution capabilities."
    )


@register_function(config_type=MetaHarnessWorkflowConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def meta_harness_workflow(config: MetaHarnessWorkflowConfig, builder: Builder):
    """NAT workflow wrapper for the Meta Controller Agent."""
    agent = await builder.get_function(config.agent)

    async def run(request: str) -> str:
        return str(await agent.ainvoke(request))

    yield FunctionInfo.from_fn(run, description="Run the autonomous Meta Harness Controller Agent.")
