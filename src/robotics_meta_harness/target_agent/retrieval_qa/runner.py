# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrieval QA adapter for the generic registered-tool AgentLoop."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any
from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import model_validator

from robotics_meta_harness.common import decode_json_object
from robotics_meta_harness.harness.agent_loop import AgentLoop
from robotics_meta_harness.harness.agent_loop import LangGraphRuntime
from robotics_meta_harness.harness.contracts import DefaultToolResultProcessor
from robotics_meta_harness.harness.contracts import HarnessComponents
from robotics_meta_harness.harness.contracts import PromptContext
from robotics_meta_harness.harness.contracts import StaticToolRegistry


class Answer(BaseModel):
    """Retrieval QA output contract, owned by this target adapter."""

    model_config = ConfigDict(extra="ignore", strict=True)
    status: Literal["answered", "insufficient_evidence"]
    answer: str = Field(min_length=1, max_length=30000)
    citations: list[str] = Field(max_length=100)

    @model_validator(mode="after")
    def validate_citations(self):
        if self.status == "answered" and not self.citations:
            raise ValueError("answered requires at least one citation")
        if any(not item.strip() for item in self.citations) or len(set(self.citations)) != len(self.citations):
            raise ValueError("citations must be nonempty and unique")
        return self


class RetrievalFeedbackValidator:
    """Validate Retrieval QA citations against evidence observed by its result processor."""

    def validate(self, answer: Any, state: dict[str, Any]) -> str | None:
        observed = set(state.get("observed_chunks", {}))
        citations = answer.get("citations", []) if isinstance(answer, dict) else []
        return "unobserved_citation" if any(item not in observed for item in citations) else None


class RetrievalResultProcessor(DefaultToolResultProcessor):
    """Interpret only the retrieval tools explicitly registered as evidence producers."""

    def __init__(self, evidence_tool_names: set[str]):
        self.evidence_tool_names = frozenset(evidence_tool_names)

    def process(self, name: str, output: str, state: dict[str, Any]) -> str | None:
        if name not in self.evidence_tool_names:
            return None
        try:
            payload = json.loads(output)
        except (TypeError, ValueError):
            return "invalid_tool_result"
        if not isinstance(payload, dict) or not isinstance(payload.get("chunks"), list):
            return "invalid_tool_result"
        observed = state.setdefault("observed_chunks", {})
        for chunk in payload["chunks"]:
            if (
                isinstance(chunk, dict)
                and isinstance(chunk.get("id"), str)
                and chunk["id"]
                and chunk.get("kind") in {"text", "table"}
                and isinstance(chunk.get("text"), str)
                and chunk["text"].strip()
            ):
                observed[chunk["id"]] = chunk
        return None

    def parse_answer(self, content: Any, state: dict[str, Any]) -> dict[str, Any] | str:
        payload = decode_json_object(content)
        if not isinstance(payload, dict):
            return "invalid_answer"
        payload = dict(payload)
        if payload.get("status") not in {"answered", "insufficient_evidence"}:
            payload["status"] = "answered" if payload.get("citations") else "insufficient_evidence"
        if isinstance(payload.get("answer"), str):
            payload["answer"] = payload["answer"].strip()
        try:
            return Answer.model_validate(payload).model_dump()
        except (TypeError, ValueError):
            return "invalid_answer"


def _is_special_tool(components: HarnessComponents, name: str) -> bool:
    return components.tool_registry.tool_class(name) == "special"


class RetrievalQARunner(AgentLoop):
    """Bind the generic AgentLoop to the retrieval QA output and evidence contracts."""

    def __init__(
        self,
        model: Any,
        tools: list[Any],
        prompt: str,
        *,
        evidence_tools: set[str],
        max_tool_calls: int | None = 5,
        max_model_calls: int | None = 8,
        timeout_seconds: float | None = 120,
        recursion_limit: int = 10000,
        recover_errors: bool = False,
        components: HarnessComponents | None = None,
        runtime: Any | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
    ):
        if components is None:
            components = HarnessComponents.defaults(model=model, prompt=prompt, tools=tools)
        components = replace(
            components,
            tool_result_processor=RetrievalResultProcessor(evidence_tools),
            validator=RetrievalFeedbackValidator(),
            prompt_context=PromptContext(prompt),
            tool_registry=StaticToolRegistry(
                tuple(components.tool_registry.tools()),
                classes={
                    item.name: (
                        components.tool_registry.tool_class(item.name)
                        if components.tool_registry.tool_class(item.name) != "tool"
                        else "special"
                        if item.name == "load_skill"
                        else "tool"
                    )
                    for item in components.tool_registry.tools()
                },
                budgeted_names=frozenset(
                    item.name for item in components.tool_registry.tools() if item.name != "load_skill"
                ),
            ),
        )
        skill_names = components.skill_registry.list_skills()
        if skill_names:
            catalog = "\n".join(f"- {name}: {components.skill_registry.describe_skill(name)}" for name in skill_names)
            prompt = (
                f"{prompt}\n\nAvailable Skills:\n{catalog}\n"
                "Use the registered skill loading tool to read a skill when it applies."
            )
            components = replace(components, prompt_context=PromptContext(prompt))
        super().__init__(
            model,
            tools,
            prompt,
            max_tool_calls=max_tool_calls,
            max_model_calls=max_model_calls,
            timeout_seconds=timeout_seconds,
            recursion_limit=recursion_limit,
            recover_errors=recover_errors,
            components=components,
            runtime=runtime or LangGraphRuntime(),
            checkpointer=checkpointer,
        )

    async def run(self, question: str, *, session_id: str | None = None) -> dict[str, Any]:
        result = await super().run(question, session_id=session_id)
        domain_state = result.get("domain_state", {})
        parsed = result.get("result", {})
        return {
            "status": result["status"],
            "question": result["input"],
            "answer": parsed.get("answer", result.get("output", "")),
            "citations": parsed.get("citations", []),
            "termination_reason": result.get("termination_reason"),
            "trace": result.get("trace", []),
            "observed_chunk_ids": list(domain_state.get("observed_chunks", {})),
            "tool_calls": result.get("total_tool_calls", 0),
            "retrieval_calls": result.get("tool_calls", 0),
            "skill_calls": sum(
                1
                for event in result.get("trace", [])
                if event.get("type") == "tool" and _is_special_tool(self.components, event.get("name", ""))
            ),
            "model_calls": result.get("model_calls", 0),
            "elapsed_seconds": result.get("elapsed_seconds", 0),
        }
