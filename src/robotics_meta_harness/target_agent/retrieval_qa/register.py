# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NAT registration of the isolated retrieval QA baseline."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import asynccontextmanager
from contextvars import ContextVar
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
from robotics_meta_harness.harness import AuditHook
from robotics_meta_harness.harness import AuditMiddleware
from robotics_meta_harness.harness.contracts import EVOLUTION_PLACEHOLDER
from robotics_meta_harness.harness.contracts import BoundedStopCondition
from robotics_meta_harness.harness.contracts import DefaultFeedbackValidator
from robotics_meta_harness.harness.contracts import HarnessComponents
from robotics_meta_harness.harness.contracts import InMemorySessionState
from robotics_meta_harness.harness.contracts import NoopOrchestrationHook
from robotics_meta_harness.harness.contracts import PromptContext
from robotics_meta_harness.harness.contracts import StaticToolRegistry
from robotics_meta_harness.harness.contracts import ToolExecutionEnvironment
from robotics_meta_harness.relay import agent_scope
from robotics_meta_harness.target_agent.retrieval_qa.runner import RetrievalResultProcessor

from .active_version import BASELINE_VERSION
from .active_version import load_active_instructions
from .active_version import load_promoted_instructions
from .runner import RetrievalQARunner
from .skills import load_builtin_skills


class RelayScopeObserver:
    """Collect sanitized event counts in the current async request context."""

    def __init__(self):
        self._counts: ContextVar[dict[str, int] | None] = ContextVar("retrieval_qa_event_counts", default=None)

    def begin(self):
        return self._counts.set({})

    def snapshot(self) -> dict[str, int]:
        return dict(self._counts.get() or {})

    def end(self, token) -> None:
        self._counts.reset(token)

    def emit(self, event: str, attributes: dict[str, object]) -> None:
        counts = self._counts.get()
        if counts is not None:
            counts[event] = counts.get(event, 0) + 1

    def audit(self, record: dict[str, object]) -> None:
        """Accept only audit metadata and aggregate it into the Relay-safe request counts."""
        event = record.get("event")
        if isinstance(event, str):
            self.emit(f"audit.{event}", {})


class RetrievalQAConfig(FunctionBaseConfig, name="retrieval_qa_agent"):
    """Single-question retrieval QA; separate from the production research agent."""

    llm: LLMRef
    tool_group: FunctionGroupRef = Field(default="robotics_chunk_tools")
    max_tool_calls: int | None = Field(default=5, ge=1)
    max_model_calls: int | None = Field(default=8, ge=1)
    timeout_seconds: float | None = Field(default=120, gt=0)
    recursion_limit: int = Field(default=10000, ge=10)
    recover_errors: bool = False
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
    """String-input workflow returning the answer and its sensitive execution trace as JSON."""


def resolve_qa_instructions(config: RetrievalQAConfig) -> tuple[str, str]:
    """Resolve the same host-selected version for serving, or once for a pinned game."""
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
    """Resolve shared QA dependencies for both serving and isolated trials."""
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
    skill_registry = load_builtin_skills()

    @tool("load_skill")
    async def load_skill(name: str) -> str:
        """Load the full instructions for one listed retrieval QA skill."""
        try:
            content = skill_registry.load_skill(name)
        except KeyError:
            return "Skill is not registered."
        if len(content.encode("utf-8")) > 64 * 1024:
            return "Skill exceeds the load limit."
        return content

    tools.append(load_skill)
    template = load_prompt(Path(__file__).parent / "prompts", "agent")
    context_builder = None
    if config.request_context_template is not None:
        context_template = config.request_context_template

        def context_builder(question: str) -> str:
            return render_prompt_template(context_template, question=question)

    def build(instructions: str, *, observer=None, checkpointer=None):
        observer = observer if observer is not None else RelayScopeObserver()
        prompt = render_prompt_template(template, decision_instructions=instructions)
        defaults = HarnessComponents.defaults(model=model, prompt=prompt, tools=tools)
        audit = AuditMiddleware(sink=observer.audit, agent="robotics_retrieval_qa")
        components = HarnessComponents(
            model=defaults.model,
            prompt_context=PromptContext(prompt, context_builder),
            tool_registry=StaticToolRegistry(
                tuple(tools),
                classes={item.name: ("special" if item.name == "load_skill" else "tool") for item in tools},
                budgeted_names=frozenset(item.name for item in tools if item.name != "load_skill"),
            ),
            skill_registry=skill_registry,
            execution_environment=ToolExecutionEnvironment({item.name: item for item in tools}),
            session_state_factory=InMemorySessionState,
            validator=DefaultFeedbackValidator(),
            approval_policy=defaults.approval_policy,
            observer=observer,
            stop_condition=BoundedStopCondition(config.timeout_seconds),
            hooks=(NoopOrchestrationHook(), AuditHook(audit)),
            middleware=(audit,),
            tool_result_processor=RetrievalResultProcessor(evidence_tools),
        )
        return RetrievalQARunner(
            model,
            tools,
            prompt,
            evidence_tools=evidence_tools,
            components=components,
            recursion_limit=config.recursion_limit,
            recover_errors=config.recover_errors,
            checkpointer=checkpointer,
            max_tool_calls=config.max_tool_calls,
            max_model_calls=config.max_model_calls,
            timeout_seconds=config.timeout_seconds,
        )

    return build


@register_function(config_type=RetrievalQAConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def retrieval_qa_agent(config: RetrievalQAConfig, builder: Builder):
    build_runner = await build_qa_runner_factory(config, builder)
    observer = RelayScopeObserver()

    @asynccontextmanager
    async def checkpoint_scope():
        if config.checkpoint_path is None:
            yield None
            return
        checkpoint_path = Path(config.checkpoint_path).expanduser().resolve(strict=False)
        checkpoint_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if checkpoint_path.exists() and checkpoint_path.is_symlink():
            raise ValueError("checkpoint path cannot be a symlink")
        async with AsyncSqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
            if checkpoint_path.exists():
                os.chmod(checkpoint_path, 0o600)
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
        event_token = observer.begin()
        try:
            async with checkpoint_scope() as checkpointer:
                _, instructions = resolve_qa_instructions(config)
                runner = build_runner(instructions, observer=observer, checkpointer=checkpointer)
                with agent_scope("robotics_retrieval_qa") as lifecycle:
                    result = await runner.run(actual_question, session_id=session_id)
                event_counts = observer.snapshot()
                lifecycle.output = {
                    "status": result["status"],
                    "termination_reason": result["termination_reason"],
                    "model_calls": result["model_calls"],
                    "tool_calls": result["tool_calls"],
                    "event_counts": event_counts,
                }
            return json.dumps(result, ensure_ascii=False)
        finally:
            observer.end(event_token)

    yield FunctionInfo.from_fn(run, description="Answer one question from retrieved chunks and return a bounded trace.")


@register_function(config_type=RetrievalQAWorkflowConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def retrieval_qa_workflow(_config: RetrievalQAWorkflowConfig, builder: Builder):
    agent = await builder.get_function("retrieval_qa_agent")

    async def run(question: str) -> str:
        return str(await agent.ainvoke(question))

    yield FunctionInfo.from_fn(run, description="Run the single-question retrieval QA agent.")
