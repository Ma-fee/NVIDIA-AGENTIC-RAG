# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic LangGraph AgentLoop driven only by registered Harness components."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Annotated
from typing import Any
from typing import TypedDict

from httpx import TransportError
from langchain_core.messages import HumanMessage
from langchain_core.messages import SystemMessage
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END
from langgraph.graph import START
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from openai import APIConnectionError
from openai import APIStatusError

from .contracts import HarnessComponents
from .contracts import run_hooks


class LoopState(TypedDict):
    messages: Annotated[list[Any], add_messages]
    events: list[dict[str, Any]]
    domain_state: dict[str, Any]
    model_calls: int
    tool_calls: int
    total_tool_calls: int
    parsed_result: dict[str, Any]
    tool_call_batch: list[dict[str, Any]]
    terminal: bool
    status: str
    answer: str
    termination_reason: str | None
    started_at: float
    telemetry: dict[str, Any]


class LangGraphRuntime:
    """Compile the generic AgentLoop state graph with LangGraph."""

    def compile_graph(self, graph: Any, *, name: str, checkpointer: BaseCheckpointSaver | None = None) -> Any:
        return graph.compile(name=name, checkpointer=checkpointer)


class AgentLoop:
    """Execute a bounded registered-tool LangGraph loop with invocation-local state."""

    def __init__(
        self,
        model: Any,
        tools: list[Any],
        prompt: str,
        *,
        max_tool_calls: int | None = None,
        max_model_calls: int | None = None,
        timeout_seconds: float | None = None,
        recursion_limit: int = 10000,
        recover_errors: bool = False,
        max_input_chars: int = 10000,
        components: HarnessComponents | None = None,
        runtime: Any | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
    ):
        self.components = components or HarnessComponents.defaults(model=model, prompt=prompt, tools=tools)
        self.model = self.components.model
        registered_tools = self.components.tool_registry.tools()
        self.tools = {item.name: item for item in registered_tools}
        if len(self.tools) != len(registered_tools):
            raise ValueError("registered tool names must be unique")
        self.prompt = self.components.prompt_context.system_prompt()
        self.max_tool_calls = max_tool_calls
        self.max_model_calls = max_model_calls
        self.timeout_seconds = timeout_seconds
        self.recursion_limit = recursion_limit
        self.recover_errors = recover_errors
        if not 1 <= max_input_chars <= 1_000_000:
            raise ValueError("agent input limit must be between one and one million characters")
        self.max_input_chars = max_input_chars
        self.runtime = runtime or LangGraphRuntime()
        self.checkpointer = checkpointer
        self.graph_spec = self._build_graph()
        if self.checkpointer is None:
            self.graph = self.runtime.compile_graph(self.graph_spec, name="agent_loop")
        else:
            self.graph = self.runtime.compile_graph(self.graph_spec, name="agent_loop", checkpointer=self.checkpointer)
        # A small inspection surface for hosts that list the loop's model and registered tools.
        self.nodes = {
            "model": SimpleNamespace(),
            "tools": SimpleNamespace(bound=SimpleNamespace(tools_by_name=self.tools)),
        }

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
                transient = isinstance(exc, (APIConnectionError, TransportError)) or (
                    isinstance(exc, APIStatusError) and (exc.status_code in {408, 429} or exc.status_code >= 500)
                )
                event = {"type": "model_error", "error_type": type(exc).__name__}
                if self.recover_errors and transient:
                    previous = 0
                    for entry in reversed(state["events"]):
                        if entry.get("type") != "model_error":
                            break
                        previous += 1
                    await asyncio.sleep(min(30, 2 ** min(previous, 5)))
                    return {"model_calls": model_calls, "events": [*state["events"], event], "tool_call_batch": []}
                return {
                    "model_calls": model_calls,
                    "events": [*state["events"], event],
                    "terminal": True,
                    "status": "error",
                    "termination_reason": "model_error",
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
                budgeted_calls = [
                    call for call in calls if self.components.tool_registry.counts_toward_budget(call.get("name", ""))
                ]
                requested_tool_calls = state["tool_calls"] + len(budgeted_calls)
                if (self.max_tool_calls is not None and requested_tool_calls > self.max_tool_calls) or any(
                    not self.components.approval_policy.allow_tool_call(
                        state["tool_calls"] + offset, self.max_tool_calls
                    )
                    for offset, call in enumerate(budgeted_calls)
                ):
                    return {
                        **updates,
                        "terminal": True,
                        "status": "error",
                        "termination_reason": "tool_budget_exceeded",
                    }
                if any(
                    (call.get("name") not in self.tools and not self.recover_errors)
                    or not isinstance(call.get("args"), dict)
                    or not isinstance(call.get("id"), str)
                    or not call.get("id")
                    for call in calls
                ) or len({call.get("id") for call in calls}) != len(calls):
                    return {**updates, "terminal": True, "status": "error", "termination_reason": "invalid_tool_call"}
                if any(
                    call["name"] in self.tools
                    and not self.components.approval_policy.allow_tool(call["name"], call["args"])
                    for call in calls
                ):
                    return {**updates, "terminal": True, "status": "error", "termination_reason": "tool_denied"}
                return updates

            answer = self.components.tool_result_processor.parse_answer(response.content, state["domain_state"])
            validation_error = (
                answer if isinstance(answer, str) else self.components.validator.validate(answer, state["domain_state"])
            )
            if validation_error:
                if self.recover_errors:
                    updates["messages"].append(
                        HumanMessage(
                            content=(
                                f"Output validation failed: {validation_error}. "
                                "Correct the answer or continue using tools."
                            )
                        )
                    )
                    return updates
                return {**updates, "terminal": True, "status": "error", "termination_reason": validation_error}
            self._emit(
                "run.completed",
                {
                    "status": answer.get("status", "completed"),
                    "model_calls": model_calls,
                    "tool_calls": state["tool_calls"],
                },
            )
            return {
                **updates,
                "domain_state": state["domain_state"],
                "terminal": True,
                "status": answer.get("status", "completed"),
                "answer": answer.get("answer", ""),
                "parsed_result": answer,
                "termination_reason": "submitted",
            }

        async def tool_step(state: LoopState) -> dict[str, Any]:
            messages = list(state["messages"])
            events = state["events"]
            tool_calls = state["tool_calls"]
            total_tool_calls = state["total_tool_calls"]
            for call in state["tool_call_batch"]:
                name, arguments = call["name"], call["args"]
                if self.components.tool_registry.counts_toward_budget(name):
                    tool_calls += 1
                total_tool_calls += 1
                state["telemetry"]["total_tool_calls"] = total_tool_calls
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
                    if self.recover_errors:
                        messages.append(
                            ToolMessage(
                                content=f"Error: {type(exc).__name__}; correct the tool arguments or try another tool.",
                                tool_call_id=call["id"],
                                name=name,
                                status="error",
                            )
                        )
                        continue
                    return {
                        "events": events,
                        "tool_calls": tool_calls,
                        "total_tool_calls": total_tool_calls,
                        "terminal": True,
                        "status": "error",
                        "termination_reason": "tool_error",
                    }
                event.update(
                    status="returned", output=output, elapsed_seconds=round(time.monotonic() - tool_started, 6)
                )
                if output.lstrip().lower().startswith("error:"):
                    event["status"] = "error"
                    if self.recover_errors:
                        messages.append(ToolMessage(content=output, tool_call_id=call["id"], name=name, status="error"))
                        continue
                    return {
                        "events": events,
                        "tool_calls": tool_calls,
                        "total_tool_calls": total_tool_calls,
                        "terminal": True,
                        "status": "error",
                        "termination_reason": "tool_error",
                    }
                result_error = self.components.tool_result_processor.process(name, output, state["domain_state"])
                if result_error:
                    event["status"] = "error"
                    if self.recover_errors:
                        messages.append(
                            ToolMessage(
                                content=f"Error: {result_error}; correct the request or use another tool.",
                                tool_call_id=call["id"],
                                name=name,
                                status="error",
                            )
                        )
                        continue
                    return {
                        "events": events,
                        "tool_calls": tool_calls,
                        "total_tool_calls": total_tool_calls,
                        "terminal": True,
                        "status": "error",
                        "termination_reason": result_error,
                    }
                messages.append(ToolMessage(content=output, tool_call_id=call["id"], name=name))
            return {
                "messages": messages,
                "events": events,
                "domain_state": state["domain_state"],
                "tool_calls": tool_calls,
                "total_tool_calls": total_tool_calls,
            }

        def route_after_model(state: LoopState) -> str:
            if state["terminal"]:
                return "end"
            stop_reason = self.components.stop_condition.should_stop(
                state["model_calls"], state["tool_calls"], time.monotonic() - state["started_at"]
            )
            if stop_reason:
                return "stop"
            return "tools" if state["tool_call_batch"] else "model"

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
        graph.add_conditional_edges(
            "model", route_after_model, {"tools": "tools", "model": "model", "stop": "stop", "end": END}
        )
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

    def model_for_state(self, state: LoopState):
        tools = list(self.tools.values())
        if self.max_tool_calls is not None and state["tool_calls"] >= self.max_tool_calls:
            tools = [item for item in tools if not self.components.tool_registry.counts_toward_budget(item.name)]
        return self.model.bind_tools(tools) if tools else self.model

    async def run(self, question: str, *, session_id: str | None = None) -> dict[str, Any]:
        """Run the bounded graph, optionally using a host supplied LangGraph checkpoint thread."""
        started_at = time.monotonic()
        live_events: list[dict[str, Any]] = []
        state_store = self.components.session_state_factory()
        if not isinstance(question, str) or not question.strip() or len(question) > self.max_input_chars:
            return self._result(question, {}, started_at, status="error", reason="invalid_question")
        system_prompt = self.prompt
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
            "domain_state": {},
            "model_calls": 0,
            "tool_calls": 0,
            "total_tool_calls": 0,
            "parsed_result": {},
            "tool_call_batch": [],
            "terminal": False,
            "status": "error",
            "answer": "",
            "termination_reason": None,
            "started_at": started_at,
            "telemetry": {
                "model_calls": 0,
                "tool_calls": 0,
                "total_tool_calls": 0,
                "events": live_events,
            },
        }
        try:
            async with asyncio.timeout(self.timeout_seconds):
                graph_config = {"recursion_limit": self.recursion_limit}
                if session_id is not None:
                    if self.checkpointer is None:
                        raise ValueError("session_id requires a host supplied LangGraph checkpointer")
                    graph_config["configurable"] = {"thread_id": session_id}
                    checkpoint = await self.graph.aget_state(graph_config)
                    if checkpoint.values:
                        initial["messages"] = [HumanMessage(content=question)]
                        if context:
                            initial["messages"].append(HumanMessage(content=f"Additional task context:\n{context}"))
                        initial.pop("domain_state")
                final = await self.graph.ainvoke(initial, config=graph_config)
        except TimeoutError:
            final = {
                **initial,
                "events": live_events,
                "model_calls": initial["telemetry"]["model_calls"],
                "tool_calls": initial["telemetry"]["tool_calls"],
                "total_tool_calls": initial["telemetry"]["total_tool_calls"],
                "termination_reason": "timeout",
                "status": "error",
            }
        except Exception as exc:  # noqa: BLE001 - keep framework errors payload-free
            final = {
                **initial,
                "events": [{"type": "runtime_error", "error_type": type(exc).__name__}],
                "termination_reason": "runtime_error",
                "status": "error",
            }
        telemetry = initial["telemetry"]
        state_store.record("model_calls", final.get("model_calls", telemetry["model_calls"]))
        state_store.record("tool_calls", final.get("tool_calls", telemetry["tool_calls"]))
        state_store.record("total_tool_calls", final.get("total_tool_calls", telemetry["total_tool_calls"]))
        state_store.record("domain_state", final.get("domain_state", {}))
        final.setdefault("model_calls", telemetry["model_calls"])
        final.setdefault("tool_calls", telemetry["tool_calls"])
        final.setdefault("total_tool_calls", telemetry["total_tool_calls"])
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
        return {
            "status": status,
            "input": question if isinstance(question, str) else "",
            "output": state.get("answer", ""),
            "result": state.get("parsed_result", {}),
            "domain_state": state.get("domain_state", {}),
            "termination_reason": reason,
            "trace": state.get("events", []),
            "tool_calls": state.get("tool_calls", 0),
            "total_tool_calls": state.get("total_tool_calls", state.get("tool_calls", 0)),
            "model_calls": state.get("model_calls", 0),
            "parsed_result": state.get("parsed_result", {}),
            "elapsed_seconds": round(time.monotonic() - started_at, 6),
        }
