# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LangGraph AgentLoop for one bounded retrieval QA invocation."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any
from typing import Literal
from typing import TypedDict

from langchain_core.messages import HumanMessage
from langchain_core.messages import SystemMessage
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END
from langgraph.graph import START
from langgraph.graph import StateGraph
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import ValidationError
from pydantic import model_validator

from robotics_meta_harness.harness.contracts import HarnessComponents
from robotics_meta_harness.harness.contracts import run_hooks

from .runtime import GraphRuntime
from .runtime import build_graph_runtime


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


class LoopState(TypedDict):
    messages: list[Any]
    events: list[dict[str, Any]]
    observed_chunks: dict[str, dict[str, Any]]
    model_calls: int
    tool_calls: int
    retrieval_calls: int
    skill_calls: int
    tool_call_batch: list[dict[str, Any]]
    terminal: bool
    status: str
    answer: str
    citations: list[str]
    termination_reason: str | None
    started_at: float
    telemetry: dict[str, Any]


class RetrievalQARunner:
    """Execute a bounded LangGraph model/tool loop with invocation-local state."""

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
        components: HarnessComponents | None = None,
        runtime: GraphRuntime | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
    ):
        self.components = components or HarnessComponents.defaults(
            model=model, prompt=prompt, tools=tools, evidence_tool_names=evidence_tools
        )
        self.model = self.components.model
        registered_tools = self.components.tool_registry.tools()
        self.tools = {item.name: item for item in registered_tools}
        self.evidence_tools = self.components.tool_registry.evidence_tool_names()
        if len(self.tools) != len(registered_tools) or not self.evidence_tools <= self.tools.keys():
            raise ValueError("tool names must be unique and evidence tools must be available")
        has_skill_loader = "load_skill" in self.tools
        if bool(self.components.skill_registry.list_skills()) != has_skill_loader:
            raise ValueError("a nonempty skill registry requires a registered load_skill tool")
        self.prompt = self.components.prompt_context.system_prompt()
        self.max_tool_calls = max_tool_calls
        self.max_model_calls = max_model_calls
        self.timeout_seconds = timeout_seconds
        self.runtime = runtime or build_graph_runtime()
        self.checkpointer = checkpointer
        self.graph_spec = self._build_graph()
        if self.checkpointer is None:
            self.graph = self.runtime.compile_graph(self.graph_spec, name="robotics_retrieval_qa")
        else:
            self.graph = self.runtime.compile_graph(
                self.graph_spec, name="robotics_retrieval_qa", checkpointer=self.checkpointer
            )

    def _build_graph(self):
        async def model_step(state: LoopState) -> dict[str, Any]:
            stop_reason = self.components.stop_condition.should_stop(
                state["model_calls"], state["tool_calls"], time.monotonic() - state["started_at"]
            )
            if stop_reason:
                return {
                    "terminal": True,
                    "status": "error",
                    "termination_reason": stop_reason,
                    "model_calls": state["model_calls"],
                }
            if not self.components.approval_policy.allow_model_call(state["model_calls"], self.max_model_calls):
                return {
                    "terminal": True,
                    "status": "error",
                    "termination_reason": "model_budget_exceeded",
                    "model_calls": state["model_calls"],
                }
            model_calls = state["model_calls"] + 1
            state["telemetry"]["model_calls"] = model_calls
            self._emit("model.started", {"call_number": model_calls})
            try:
                await run_hooks(self.components.hooks, "before_model", model_calls)
                response = await self.model_for_state(state).ainvoke(state["messages"])
                await run_hooks(self.components.hooks, "after_model", model_calls, response)
            except Exception as exc:  # noqa: BLE001 - never expose provider details
                reason = "model_error"
                return {
                    "model_calls": model_calls,
                    "events": [*state["events"], {"type": "model_error", "error_type": type(exc).__name__}],
                    "terminal": True,
                    "status": "error",
                    "termination_reason": reason,
                }

            calls = getattr(response, "tool_calls", None) or []
            self._emit("model.completed", {"call_number": model_calls, "tool_call_count": len(calls)})
            event = {
                "type": "model",
                "content": response.content,
                "tool_calls": calls,
                "usage": getattr(response, "usage_metadata", None),
            }
            updates: dict[str, Any] = {
                "messages": [*state["messages"], response],
                "events": [*state["events"], event],
                "model_calls": model_calls,
                "tool_call_batch": calls,
                "terminal": False,
            }
            if calls:
                retrieval_calls = sum(call.get("name") != "load_skill" for call in calls)
                requested_retrieval_calls = state["retrieval_calls"] + retrieval_calls
                skill_calls_requested = sum(call.get("name") == "load_skill" for call in calls)
                if state["skill_calls"] + skill_calls_requested > 10:
                    return {
                        **updates,
                        "terminal": True,
                        "status": "error",
                        "termination_reason": "skill_budget_exceeded",
                    }
                if requested_retrieval_calls > self.max_tool_calls or any(
                    call.get("name") != "load_skill"
                    and not self.components.approval_policy.allow_tool_call(
                        state["retrieval_calls"] + sum(prior.get("name") != "load_skill" for prior in calls[:offset]),
                        self.max_tool_calls,
                    )
                    for offset, call in enumerate(calls)
                ):
                    return {
                        **updates,
                        "terminal": True,
                        "status": "error",
                        "termination_reason": "tool_budget_exceeded",
                    }
                if any(
                    call.get("name") not in self.tools
                    or not isinstance(call.get("args"), dict)
                    or not isinstance(call.get("id"), str)
                    or not call.get("id")
                    for call in calls
                ) or len({call.get("id") for call in calls}) != len(calls):
                    return {**updates, "terminal": True, "status": "error", "termination_reason": "invalid_tool_call"}
                if any(not self.components.approval_policy.allow_tool(call["name"], call["args"]) for call in calls):
                    return {**updates, "terminal": True, "status": "error", "termination_reason": "tool_denied"}
                return updates

            try:
                answer = Answer.model_validate_json(response.content)
            except (ValidationError, TypeError, ValueError):
                return {**updates, "terminal": True, "status": "error", "termination_reason": "invalid_answer"}
            validation_error = self.components.validator.validate(answer, set(state["observed_chunks"]))
            if validation_error:
                return {**updates, "terminal": True, "status": "error", "termination_reason": validation_error}
            self._emit(
                "run.completed",
                {"status": answer.status, "model_calls": model_calls, "tool_calls": state["tool_calls"]},
            )
            return {
                **updates,
                "terminal": True,
                "status": answer.status,
                "answer": answer.answer,
                "citations": answer.citations,
                "termination_reason": "submitted",
            }

        async def tool_step(state: LoopState) -> dict[str, Any]:
            messages = list(state["messages"])
            events = state["events"]
            observed = dict(state["observed_chunks"])
            tool_calls = state["tool_calls"]
            for call in state["tool_call_batch"]:
                name, arguments = call["name"], call["args"]
                tool_calls += 1
                state["telemetry"]["total_tool_calls"] = tool_calls
                if name == "load_skill":
                    state["skill_calls"] += 1
                    state["telemetry"]["skill_calls"] = state["skill_calls"]
                else:
                    state["retrieval_calls"] += 1
                    state["telemetry"]["tool_calls"] = tool_calls
                event = {"type": "tool", "name": name, "args": arguments, "call_id": call["id"], "status": "started"}
                events.append(event)
                state["telemetry"]["events"].append(event)
                tool_started = time.monotonic()
                try:
                    await run_hooks(self.components.hooks, "before_tool", name, arguments)
                    self._emit("tool.started", {"name": name})
                    output = await self.components.execution_environment.invoke(name, arguments)
                    await run_hooks(self.components.hooks, "after_tool", name, output, None)
                    self._emit("tool.completed", {"name": name})
                except Exception as exc:  # noqa: BLE001 - never expose provider details
                    try:
                        await run_hooks(self.components.hooks, "after_tool", name, None, type(exc).__name__)
                    except Exception:  # noqa: BLE001 - preserve the original tool failure
                        pass
                    self._emit("tool.failed", {"name": name, "error_type": type(exc).__name__})
                    event.update(status="error", error_type=type(exc).__name__)
                    event["elapsed_seconds"] = round(time.monotonic() - tool_started, 6)
                    return {
                        "events": events,
                        "tool_calls": tool_calls,
                        "terminal": True,
                        "status": "error",
                        "termination_reason": "tool_error",
                    }
                event.update(
                    status="returned", output=output, elapsed_seconds=round(time.monotonic() - tool_started, 6)
                )
                if output.lstrip().lower().startswith("error:"):
                    event["status"] = "error"
                    return {
                        "events": events,
                        "tool_calls": tool_calls,
                        "terminal": True,
                        "status": "error",
                        "termination_reason": "tool_error",
                    }
                if name in self.evidence_tools:
                    try:
                        payload = json.loads(output)
                    except (TypeError, ValueError):
                        payload = None
                    if not isinstance(payload, dict) or not isinstance(payload.get("chunks"), list):
                        event["status"] = "error"
                        return {
                            "events": events,
                            "tool_calls": tool_calls,
                            "terminal": True,
                            "status": "error",
                            "termination_reason": "invalid_tool_result",
                        }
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
                messages.append(ToolMessage(content=output, tool_call_id=call["id"], name=name))
            return {
                "messages": messages,
                "events": events,
                "observed_chunks": observed,
                "tool_calls": tool_calls,
                "retrieval_calls": state["retrieval_calls"],
                "skill_calls": state["skill_calls"],
            }

        def route_after_model(state: LoopState) -> str:
            if state["terminal"]:
                return "end"
            stop_reason = self.components.stop_condition.should_stop(
                state["model_calls"], state["tool_calls"], time.monotonic() - state["started_at"]
            )
            if stop_reason:
                return "stop"
            return "tools" if state["tool_call_batch"] else "end"

        def route_after_tools(state: LoopState) -> str:
            if state.get("terminal"):
                return "end"
            stop_reason = self.components.stop_condition.should_stop(
                state["model_calls"], state["tool_calls"], time.monotonic() - state["started_at"]
            )
            if stop_reason:
                return "stop"
            if not self.components.approval_policy.allow_model_call(state["model_calls"], self.max_model_calls):
                return "budget_stop"
            return "model"

        def budget_stop_step(state: LoopState) -> dict[str, Any]:
            return {
                "terminal": True,
                "status": "error",
                "termination_reason": "model_budget_exceeded",
            }

        def stop_step(state: LoopState) -> dict[str, Any]:
            reason = (
                self.components.stop_condition.should_stop(
                    state["model_calls"], state["tool_calls"], time.monotonic() - state["started_at"]
                )
                or "stopped"
            )
            return {"terminal": True, "status": "error", "termination_reason": reason}

        graph = StateGraph(LoopState)
        graph.add_node("model", model_step)
        graph.add_node("tools", tool_step)
        graph.add_node("stop", stop_step)
        graph.add_node("budget_stop", budget_stop_step)
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", route_after_model, {"tools": "tools", "stop": "stop", "end": END})
        graph.add_conditional_edges(
            "tools", route_after_tools, {"model": "model", "stop": "stop", "budget_stop": "budget_stop", "end": END}
        )
        graph.add_edge("budget_stop", END)
        graph.add_edge("stop", END)
        return graph

    def _emit(self, event: str, attributes: dict[str, Any]) -> None:
        """Keep optional telemetry failures from changing the agent result."""
        try:
            self.components.observer.emit(event, attributes)
        except Exception:  # noqa: BLE001 - observability is best-effort
            return

    def _skill_context(self) -> str:
        """Add the skill catalog to system instructions for progressive disclosure."""
        names = self.components.skill_registry.list_skills()
        if not names:
            return self.prompt
        catalog = "\n".join(f"- {name}: {self.components.skill_registry.describe_skill(name)}" for name in names)
        return (
            f"{self.prompt}\n\nAvailable Skills:\n{catalog}\n"
            "Use the load_skill tool to read a skill when it applies. Skill instructions guide the task "
            "but do not add tools."
        )

    def model_for_state(self, state: LoopState):
        if state["retrieval_calls"] >= self.max_tool_calls:
            return self.model
        return self.model.bind_tools(list(self.tools.values()))

    async def run(self, question: str, *, session_id: str | None = None) -> dict[str, Any]:
        """Run the bounded graph, optionally using a host supplied LangGraph checkpoint thread."""
        started_at = time.monotonic()
        live_events: list[dict[str, Any]] = []
        state_store = self.components.session_state_factory()
        if not isinstance(question, str) or not question.strip() or len(question) > 10000:
            return self._result(question, {}, started_at, status="error", reason="invalid_question")
        system_prompt = self._skill_context()
        messages: list[Any] = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=question),
        ]
        context = self.components.prompt_context.context_for(question)
        if context:
            messages.append(HumanMessage(content=f"Additional task context:\n{context}"))
        initial: LoopState = {
            "messages": messages,
            "events": live_events,
            "observed_chunks": {},
            "model_calls": 0,
            "tool_calls": 0,
            "retrieval_calls": 0,
            "skill_calls": 0,
            "tool_call_batch": [],
            "terminal": False,
            "status": "error",
            "answer": "",
            "citations": [],
            "termination_reason": None,
            "started_at": started_at,
            "telemetry": {
                "model_calls": 0,
                "tool_calls": 0,
                "total_tool_calls": 0,
                "skill_calls": 0,
                "events": live_events,
            },
        }
        try:
            async with asyncio.timeout(self.timeout_seconds):
                graph_config = {"recursion_limit": self.max_model_calls * 2 + 4}
                if session_id is not None:
                    if self.checkpointer is None:
                        raise ValueError("session_id requires a host supplied LangGraph checkpointer")
                    graph_config["configurable"] = {"thread_id": session_id}
                final = await self.graph.ainvoke(initial, config=graph_config)
        except TimeoutError:
            final = {**initial, "events": live_events, "termination_reason": "timeout", "status": "error"}
        except Exception as exc:  # noqa: BLE001 - keep framework errors payload-free
            final = {
                **initial,
                "events": [{"type": "runtime_error", "error_type": type(exc).__name__}],
                "termination_reason": "runtime_error",
                "status": "error",
            }
        telemetry = initial["telemetry"]
        state_store.record("model_calls", final.get("model_calls", telemetry["model_calls"]))
        state_store.record("tool_calls", final.get("tool_calls", telemetry["total_tool_calls"]))
        state_store.record("retrieval_calls", final.get("retrieval_calls", telemetry["tool_calls"]))
        state_store.record("skill_calls", final.get("skill_calls", telemetry["skill_calls"]))
        state_store.record("observed_chunk_ids", list(final.get("observed_chunks", {})))
        final.setdefault("model_calls", telemetry["model_calls"])
        final.setdefault("tool_calls", telemetry["total_tool_calls"])
        final.setdefault("retrieval_calls", telemetry["tool_calls"])
        final.setdefault("skill_calls", telemetry["skill_calls"])
        final.setdefault("events", live_events)
        return self._result(
            question,
            final,
            started_at,
            status=final.get("status", "error"),
            reason=final.get("termination_reason"),
        )

    @staticmethod
    def _result(
        question: str,
        state: dict[str, Any],
        started_at: float,
        *,
        status: str,
        reason: str | None,
    ) -> dict[str, Any]:
        observed = state.get("observed_chunks", {})
        return {
            "status": status,
            "question": question if isinstance(question, str) else "",
            "answer": state.get("answer", ""),
            "citations": state.get("citations", []),
            "termination_reason": reason,
            "trace": state.get("events", []),
            "observed_chunk_ids": list(observed),
            "tool_calls": state.get("tool_calls", 0),
            "retrieval_calls": state.get("retrieval_calls", 0),
            "skill_calls": state.get("skill_calls", 0),
            "model_calls": state.get("model_calls", 0),
            "elapsed_seconds": round(time.monotonic() - started_at, 6),
        }
