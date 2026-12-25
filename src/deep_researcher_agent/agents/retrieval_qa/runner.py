# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded single-question tool loop; evidence and trace are scoped to one invocation."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any
from typing import Literal

from langchain_core.messages import HumanMessage
from langchain_core.messages import SystemMessage
from langchain_core.messages import ToolMessage
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import ValidationError
from pydantic import model_validator


class Answer(BaseModel):
    """Model-proposed answer; membership checks do not establish semantic support."""

    model_config = ConfigDict(extra="forbid", strict=True)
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


class RetrievalQARunner:
    """Execute an isolated invocation with fixed tools and a pre-execution call budget."""

    def __init__(
        self,
        model: Any,
        tools: list[Any],
        prompt: str,
        *,
        evidence_tools: set[str],
        max_tool_calls: int = 5,
        max_model_calls: int = 8,
        timeout_seconds: float = 120,
    ):
        self.model = model
        self.tools = {item.name: item for item in tools}
        if len(self.tools) != len(tools) or not evidence_tools <= self.tools.keys():
            raise ValueError("tool names must be unique and evidence tools must be available")
        self.evidence_tools = frozenset(evidence_tools)
        self.prompt = prompt
        self.max_tool_calls = max_tool_calls
        self.max_model_calls = max_model_calls
        self.timeout_seconds = timeout_seconds

    async def run(self, question: str) -> dict[str, Any]:
        """Return answer and execution record. The caller must protect the returned trace."""
        events: list[dict[str, Any]] = []
        seen: dict[str, dict[str, Any]] = {}
        counters = {"tool_calls": 0, "model_calls": 0}
        start = time.monotonic()

        def result(
            status: str, *, answer: str = "", citations: list[str] | None = None, reason: str | None = None
        ) -> dict[str, Any]:
            return {
                "status": status,
                "question": question if isinstance(question, str) else "",
                "answer": answer,
                "citations": citations or [],
                "termination_reason": reason,
                "trace": events,
                "observed_chunk_ids": list(seen),
                **counters,
                "elapsed_seconds": round(time.monotonic() - start, 6),
            }

        async def execute() -> dict[str, Any]:
            messages: list[Any] = [SystemMessage(content=self.prompt), HumanMessage(content=question)]
            bound_model = self.model.bind_tools(list(self.tools.values()))
            while counters["model_calls"] < self.max_model_calls:
                # Once the tool budget is exhausted, permit a final tool-free answer if model budget remains.
                model = bound_model if counters["tool_calls"] < self.max_tool_calls else self.model
                counters["model_calls"] += 1
                try:
                    response = await model.ainvoke(messages)
                except Exception as exc:  # noqa: BLE001 - do not expose provider error content
                    events.append({"type": "model_error", "error_type": type(exc).__name__})
                    return result("error", reason="model_error")
                usage = getattr(response, "usage_metadata", None)
                calls = getattr(response, "tool_calls", None) or []
                events.append({"type": "model", "content": response.content, "tool_calls": calls, "usage": usage})
                messages.append(response)
                if calls:
                    if len(calls) + counters["tool_calls"] > self.max_tool_calls:
                        return result("error", reason="tool_budget_exceeded")
                    if any(
                        call.get("name") not in self.tools
                        or not isinstance(call.get("args"), dict)
                        or not isinstance(call.get("id"), str)
                        or not call.get("id")
                        for call in calls
                    ):
                        return result("error", reason="invalid_tool_call")
                    if len({call["id"] for call in calls}) != len(calls):
                        return result("error", reason="invalid_tool_call")
                    for call in calls:
                        counters["tool_calls"] += 1
                        event = {
                            "type": "tool",
                            "name": call["name"],
                            "args": call["args"],
                            "call_id": call["id"],
                            "status": "started",
                        }
                        events.append(event)
                        tool_start = time.monotonic()
                        try:
                            output = await self.tools[call["name"]].ainvoke(call["args"])
                            if not isinstance(output, str):
                                raise ValueError("tool output must be text")
                            event.update(status="returned", output=output)
                        except Exception as exc:  # noqa: BLE001 - do not expose provider error content
                            event.update(status="error", error_type=type(exc).__name__)
                            return result("error", reason="tool_error")
                        finally:
                            event["elapsed_seconds"] = round(time.monotonic() - tool_start, 6)
                        if output.lstrip().lower().startswith("error:"):
                            event["status"] = "error"
                            return result("error", reason="tool_error")
                        if call["name"] in self.evidence_tools:
                            try:
                                payload = json.loads(output)
                            except (TypeError, ValueError):
                                payload = None
                            if not isinstance(payload, dict) or not isinstance(payload.get("chunks"), list):
                                event["status"] = "error"
                                return result("error", reason="invalid_tool_result")
                            for chunk in payload["chunks"]:
                                if (
                                    isinstance(chunk, dict)
                                    and isinstance(chunk.get("id"), str)
                                    and chunk["id"]
                                    and chunk.get("kind") in {"text", "table"}
                                    and isinstance(chunk.get("text"), str)
                                    and chunk["text"].strip()
                                ):
                                    seen[chunk["id"]] = chunk
                        messages.append(ToolMessage(content=output, tool_call_id=call["id"], name=call["name"]))
                    continue
                try:
                    answer = Answer.model_validate_json(response.content)
                except (ValidationError, TypeError, ValueError):
                    return result("error", reason="invalid_answer")
                if any(chunk_id not in seen for chunk_id in answer.citations):
                    return result("error", reason="unobserved_citation")
                return result(answer.status, answer=answer.answer, citations=answer.citations, reason="submitted")
            return result("error", reason="model_budget_exceeded")

        if not isinstance(question, str) or not question.strip() or len(question) > 10000:
            return result("error", reason="invalid_question")
        try:
            async with asyncio.timeout(self.timeout_seconds):
                return await execute()
        except TimeoutError:
            return result("error", reason="timeout")
