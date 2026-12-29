# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NAT only integrates the independently configured model and the coding-session entrypoint."""

import json

from pydantic import Field

from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.component_ref import FunctionRef
from nat.data_models.function import FunctionBaseConfig

from .config import MetaHarnessConfig
from .config import SessionRequest
from .runtime import CodingSession


class MetaHarnessWorkflowConfig(FunctionBaseConfig, name="meta_harness_workflow"):
    agent: FunctionRef = Field(default="meta_harness")


@register_function(config_type=MetaHarnessConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def meta_harness(config: MetaHarnessConfig, builder: Builder):
    model = await builder.get_llm(config.llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    judge = await builder.get_llm(config.evaluation.judge_llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)

    async def run(request: str) -> str:
        payload = SessionRequest.model_validate_json(request)
        result = await CodingSession(config, payload.session_id, model, judge).run(payload)
        return json.dumps(result, ensure_ascii=False)

    yield FunctionInfo.from_fn(
        run, description="Run or continue an isolated autonomous coding session on a full Target repository."
    )


@register_function(config_type=MetaHarnessWorkflowConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def meta_harness_workflow(config: MetaHarnessWorkflowConfig, builder: Builder):
    agent = await builder.get_function(config.agent)

    async def run(request: str) -> str:
        return str(await agent.ainvoke(request))

    yield FunctionInfo.from_fn(run, description="Coding Agent Harness entrypoint; no predefined optimization workflow.")
