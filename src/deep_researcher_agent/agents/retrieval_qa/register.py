# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NAT registration of the isolated retrieval QA baseline."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import Field

from deep_researcher_agent.common import load_prompt
from deep_researcher_agent.common import render_prompt_template
from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.component_ref import FunctionGroupRef
from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig

from .runner import RetrievalQARunner


class RetrievalQAConfig(FunctionBaseConfig, name="retrieval_qa_agent"):
    """Single-question retrieval QA; separate from the production research agent."""

    llm: LLMRef
    tool_group: FunctionGroupRef = Field(default="robotics_chunk_tools")
    max_tool_calls: int = Field(default=5, ge=1, le=50)
    max_model_calls: int = Field(default=8, ge=1, le=100)
    timeout_seconds: float = Field(default=120, gt=0, le=3600)
    decision_instructions: str = Field(
        default="Use the available tools to find sufficient evidence efficiently.", max_length=4000
    )


class RetrievalQAWorkflowConfig(FunctionBaseConfig, name="retrieval_qa_workflow"):
    """String-input workflow returning the answer and its sensitive execution trace as JSON."""


@register_function(config_type=RetrievalQAConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def retrieval_qa_agent(config: RetrievalQAConfig, builder: Builder):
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
    prompt = render_prompt_template(
        load_prompt(Path(__file__).parent / "prompts", "agent"), decision_instructions=config.decision_instructions
    )
    runner = RetrievalQARunner(
        model,
        tools,
        prompt,
        evidence_tools=evidence_tools,
        max_tool_calls=config.max_tool_calls,
        max_model_calls=config.max_model_calls,
        timeout_seconds=config.timeout_seconds,
    )

    async def run(question: str) -> str:
        return json.dumps(await runner.run(question), ensure_ascii=False)

    yield FunctionInfo.from_fn(run, description="Answer one question from retrieved chunks and return a bounded trace.")


@register_function(config_type=RetrievalQAWorkflowConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def retrieval_qa_workflow(_config: RetrievalQAWorkflowConfig, builder: Builder):
    agent = await builder.get_function("retrieval_qa_agent")

    async def run(question: str) -> str:
        return str(await agent.ainvoke(question))

    yield FunctionInfo.from_fn(run, description="Run the single-question retrieval QA agent.")
