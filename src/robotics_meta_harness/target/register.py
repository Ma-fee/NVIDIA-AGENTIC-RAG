# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NAT registration of the isolated retrieval QA baseline."""

from __future__ import annotations

import hashlib
import json
from contextlib import asynccontextmanager
from pathlib import Path

from langchain_core.tools import tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import Field

from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.component_ref import FunctionGroupRef
from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig
from robotics_meta_harness.common import load_prompt
from robotics_meta_harness.common import render_prompt_template
from robotics_meta_harness.common.storage import write_new
from robotics_meta_harness.relay import agent_scope

from .agent import RetrievalQARunner
from .version import BASELINE_VERSION
from .version import EVOLUTION_PLACEHOLDER
from .version import load_active_instructions
from .version import load_promoted_instructions


def load_builtin_skills() -> dict[str, tuple[str, str]]:
    """Load descriptions and instructions for packaged retrieval skills."""
    entries = {}
    for skill_file in sorted((Path(__file__).parent / "skills").glob("*/SKILL.md")):
        name = skill_file.parent.name
        content = skill_file.read_text(encoding="utf-8")
        header = content.split("---", 2)
        if len(header) < 3 or f"name: {name}" not in header[1] or "description:" not in header[1]:
            raise ValueError("packaged skill metadata is invalid")
        if len(content.encode("utf-8")) > 64 * 1024:
            raise ValueError("packaged skill exceeds the configured size limit")
        description = next(
            (line.partition(":")[2].strip() for line in header[1].splitlines() if line.startswith("description:")),
            "Task guidance for retrieval QA.",
        )
        entries[name] = (description, content)
    return entries


class RetrievalQAConfig(FunctionBaseConfig, name="retrieval_qa_agent"):
    """Single-question retrieval QA; separate from the production research agent."""

    llm: LLMRef
    tool_group: FunctionGroupRef = Field(default="robotics_chunk_tools")
    timeout_seconds: float | None = Field(default=None, gt=0)
    recursion_limit: int = Field(default=10000, ge=10)
    decision_instructions: str = Field(default=EVOLUTION_PLACEHOLDER, max_length=4000)
    request_context_template: str | None = Field(
        default=None, max_length=2000, description="Optional Jinja context template supplied with each question"
    )
    checkpoint_path: str | None = Field(
        default=None,
        description="Optional private SQLite path for LangGraph checkpoints; disabled unless explicitly configured",
    )
    active_snapshot_root: str | None = Field(
        default=None,
        description="Optional candidate snapshot root for an explicitly selected promoted version",
    )
    active_version_id: str | None = Field(
        default=None,
        max_length=100,
        description="Promoted candidate version to load; requires active_snapshot_root and promotion_record_path",
    )
    promotion_record_path: str | None = Field(
        default=None,
        description="Host supplied JSON promotion record for active_version_id",
    )


class RetrievalQAWorkflowConfig(FunctionBaseConfig, name="retrieval_qa_workflow"):
    """String-input workflow returning the answer and redacted tool trace as JSON."""


def resolve_qa_instructions(config: RetrievalQAConfig) -> tuple[str, str]:
    """Resolve the host-selected version for serving."""
    if config.active_version_id is not None:
        if config.active_snapshot_root is None or config.promotion_record_path is None:
            raise ValueError("active_version_id requires active_snapshot_root and promotion_record_path")
        return config.active_version_id, load_promoted_instructions(
            config.active_snapshot_root, config.active_version_id, config.promotion_record_path
        )
    if config.active_snapshot_root is not None:
        return load_active_instructions(Path(config.active_snapshot_root).expanduser())
    instructions = config.decision_instructions
    version = (
        BASELINE_VERSION
        if instructions == EVOLUTION_PLACEHOLDER
        else f"configured-{hashlib.sha256(instructions.encode('utf-8')).hexdigest()[:16]}"
    )
    return version, instructions


async def build_qa_runner_factory(config: RetrievalQAConfig, builder: Builder):
    """Resolve the NAT model and read-only tools for the native agent."""
    model = await builder.get_llm(config.llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    all_tools = await builder.get_tools(tool_names=[config.tool_group], wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    group = str(config.tool_group)
    names = {f"{group}__{suffix}" for suffix in ("search_chunks_hybrid", "list_sections", "read_section_chunks")}
    tools = [item for item in all_tools if item.name in names]
    if {item.name for item in tools} != names:
        raise ValueError(
            "retrieval QA requires the configured group's hybrid search, list sections and section read tools"
        )
    evidence_tools = {f"{group}__search_chunks_hybrid", f"{group}__read_section_chunks"}
    skills = load_builtin_skills()

    @tool("load_skill")
    async def load_skill(name: str) -> str:
        """Load the full instructions for one listed retrieval QA skill."""
        return skills.get(name, ("", "Skill is not registered."))[1]

    tools.append(load_skill)
    template = load_prompt(Path(__file__).parent / "prompts", "agent")
    context_builder = None
    if config.request_context_template is not None:
        context_template = config.request_context_template

        def context_builder(question: str) -> str:
            return render_prompt_template(context_template, question=question)

    def build(instructions: str, *, checkpointer=None):
        prompt = render_prompt_template(template, decision_instructions=instructions)
        if skills:
            catalog = "\n".join(f"- {name}: {description}" for name, (description, _) in skills.items())
            prompt += f"\n\nAvailable Skills (use load_skill when relevant):\n{catalog}"
        return RetrievalQARunner(
            model,
            tools,
            prompt,
            evidence_tools=evidence_tools,
            context_builder=context_builder,
            recursion_limit=config.recursion_limit,
            checkpointer=checkpointer,
            timeout_seconds=config.timeout_seconds,
        )

    return build


@register_function(config_type=RetrievalQAConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def retrieval_qa_agent(config: RetrievalQAConfig, builder: Builder):
    build_runner = await build_qa_runner_factory(config, builder)

    @asynccontextmanager
    async def checkpoint_scope():
        if config.checkpoint_path is None:
            yield None
            return
        checkpoint_path = Path(config.checkpoint_path).expanduser().absolute()
        if any(path.is_symlink() for path in (checkpoint_path, *checkpoint_path.parents)):
            raise ValueError("checkpoint path cannot contain symlinks")
        checkpoint_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not checkpoint_path.exists():
            try:
                write_new(checkpoint_path, b"")
            except FileExistsError:
                pass
        if checkpoint_path.is_symlink() or not checkpoint_path.is_file() or checkpoint_path.stat().st_mode & 0o077:
            raise ValueError("checkpoint must be a private file")
        async with AsyncSqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
            yield saver

    async def run(question: str) -> str:
        session_id = None
        actual_question = question
        if isinstance(question, str) and question.lstrip().startswith("{"):
            try:
                request = json.loads(question)
            except json.JSONDecodeError:
                request = None
            if isinstance(request, dict) and "question" in request:
                actual_question = request["question"]
                session_id = request.get("session_id")
                if session_id is not None and (
                    not isinstance(session_id, str) or not session_id or len(session_id) > 128
                ):
                    return json.dumps({"status": "error", "termination_reason": "invalid_session_id"})
        if config.checkpoint_path is not None and session_id is None:
            return json.dumps({"status": "error", "termination_reason": "session_id_required"})
        async with checkpoint_scope() as checkpointer:
            _, instructions = resolve_qa_instructions(config)
            runner = build_runner(instructions, checkpointer=checkpointer)
            with agent_scope("robotics_retrieval_qa") as lifecycle:
                result = await runner.run(actual_question, session_id=session_id)
                lifecycle.output = {
                    key: result[key] for key in ("status", "termination_reason", "model_calls", "tool_calls")
                }
        return json.dumps(result, ensure_ascii=False)

    yield FunctionInfo.from_fn(run, description="Answer one question from retrieved chunks and return a bounded trace.")


@register_function(config_type=RetrievalQAWorkflowConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def retrieval_qa_workflow(_config: RetrievalQAWorkflowConfig, builder: Builder):
    agent = await builder.get_function("retrieval_qa_agent")

    async def run(question: str) -> str:
        return str(await agent.ainvoke(question))

    yield FunctionInfo.from_fn(run, description="Run the single-question retrieval QA agent.")
