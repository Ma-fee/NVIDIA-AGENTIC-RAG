# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Composable Harness boundaries for the retrieval QA target agent.

The interfaces keep the target agent adaptable to the repository's NAT,
LangChain/LangGraph, DeepAgents, and NeMo Relay runtime without binding its
behavior to one concrete implementation.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Protocol

EVOLUTION_PLACEHOLDER = "<EVOLVE>"


class ModelClient(Protocol):
    """Chat model interface used by the agent loop."""

    def bind_tools(self, tools: list[Any]) -> Any: ...

    async def ainvoke(self, messages: list[Any], **kwargs: Any) -> Any: ...


class PromptContextProvider(Protocol):
    """Build system instructions and optional task context."""

    def system_prompt(self) -> str: ...

    def context_for(self, question: str) -> str | None: ...


class SkillRegistry(Protocol):
    """Discover and load versioned task guidance without granting extra tools."""

    def list_skills(self) -> list[str]: ...

    def describe_skill(self, name: str) -> str: ...

    def load_skill(self, name: str) -> str: ...


class ToolRegistry(Protocol):
    """Expose registered tools and generic execution classes for an invocation."""

    def tools(self) -> list[Any]: ...

    def tool_class(self, name: str) -> str: ...

    def counts_toward_budget(self, name: str) -> bool: ...


class ToolResultProcessor(Protocol):
    """Interpret tool results and validate final model output for a target domain."""

    def process(self, name: str, output: str, state: dict[str, Any]) -> str | None: ...

    def parse_answer(self, content: Any, state: dict[str, Any]) -> dict[str, Any] | str: ...


class ExecutionEnvironment(Protocol):
    """Invoke one registered tool under the runtime's execution policy."""

    async def invoke(self, name: str, arguments: dict[str, Any]) -> str: ...


class OrchestrationHook(Protocol):
    """Observe or wrap model and tool steps without changing their contracts."""

    async def before_model(self, call_number: int) -> None: ...

    async def after_model(self, call_number: int, response: Any) -> None: ...

    async def before_tool(self, name: str, arguments: dict[str, Any]) -> None: ...

    async def after_tool(self, name: str, output: str | None, error_type: str | None) -> None: ...


class SubagentRouter(Protocol):
    """Optional delegation or handoff boundary for a future LangGraph topology."""

    async def handoff(self, task: str, context: dict[str, Any]) -> dict[str, Any]: ...


class StopCondition(Protocol):
    """Decide whether a run should terminate before another model turn."""

    def should_stop(self, model_calls: int, tool_calls: int, elapsed_seconds: float) -> str | None: ...


class SessionState(Protocol):
    """Per-invocation state and optional checkpoint boundary."""

    def record(self, key: str, value: Any) -> None: ...

    def get(self, key: str, default: Any = None) -> Any: ...


class FeedbackValidator(Protocol):
    """Validate a model answer against evidence observed in this invocation."""

    def validate(self, answer: Any, state: dict[str, Any]) -> str | None: ...


class ApprovalPolicy(Protocol):
    """Apply host-owned permissions and resource limits."""

    def allow_tool(self, name: str, arguments: dict[str, Any]) -> bool: ...

    def allow_model_call(self, used: int, limit: int) -> bool: ...

    def allow_tool_call(self, used: int, limit: int) -> bool: ...


class Observer(Protocol):
    """Receive sanitized lifecycle events for tracing and metrics."""

    def emit(self, event: str, attributes: dict[str, Any]) -> None: ...


class CandidateEvaluator(Protocol):
    """Evaluate a run or compare a candidate against reviewed criteria."""

    def evaluate(self, result: dict[str, Any], reference_ids: set[str]) -> dict[str, Any]: ...


@dataclass
class InMemorySessionState:
    """Default invocation-local state; durable checkpointing can be injected by the host."""

    values: dict[str, Any]

    def __init__(self) -> None:
        self.values = {}

    def record(self, key: str, value: Any) -> None:
        self.values[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)


@dataclass(frozen=True)
class EmptySkillRegistry:
    """Default skill catalog; skills can be supplied by a host-owned registry."""

    def list_skills(self) -> list[str]:
        return []

    def describe_skill(self, name: str) -> str:
        raise KeyError("skill is not registered")

    def load_skill(self, name: str) -> str:
        raise KeyError("skill is not registered")


@dataclass(frozen=True)
class StaticSkillRegistry:
    """Immutable skill catalog with explicit names and instruction text."""

    skills: dict[str, str]
    descriptions: dict[str, str] = field(default_factory=dict)

    def list_skills(self) -> list[str]:
        return sorted(self.skills)

    def describe_skill(self, name: str) -> str:
        try:
            return self.descriptions.get(name, "Task guidance for retrieval QA.")
        except KeyError:
            raise KeyError("skill is not registered") from None

    def load_skill(self, name: str) -> str:
        try:
            return self.skills[name]
        except KeyError:
            raise KeyError("skill is not registered") from None


@dataclass(frozen=True)
class StaticToolRegistry:
    """Immutable allowlist and classifications supplied by the host."""

    registered_tools: tuple[Any, ...]
    classes: dict[str, str] = field(default_factory=dict)
    budgeted_names: frozenset[str] | None = None

    def tools(self) -> list[Any]:
        return list(self.registered_tools)

    def tool_class(self, name: str) -> str:
        return self.classes.get(name, "tool")

    def counts_toward_budget(self, name: str) -> bool:
        return name in self.budgeted_names if self.budgeted_names is not None else True


@dataclass(frozen=True)
class ToolExecutionEnvironment:
    """Execute tools from the host-provided allowlist."""

    registered_tools: dict[str, Any]

    async def invoke(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in self.registered_tools:
            raise ValueError("tool is not registered")
        output = await self.registered_tools[name].ainvoke(arguments)
        if isinstance(output, str):
            return output
        content = getattr(output, "content", None)
        if isinstance(content, str):
            return content
        raise ValueError("tool output must be text")


@dataclass(frozen=True)
class BasicApprovalPolicy:
    """Default host policy enforcing the runner's configured call limits."""

    allowed_tool_names: frozenset[str] = frozenset()

    def allow_tool(self, name: str, arguments: dict[str, Any]) -> bool:
        return name in self.allowed_tool_names and isinstance(arguments, dict)

    def allow_model_call(self, used: int, limit: int) -> bool:
        return used < limit

    def allow_tool_call(self, used: int, limit: int) -> bool:
        return used < limit


@dataclass(frozen=True)
class NullObserver:
    """No-op observer used when the host does not inject Relay or metrics hooks."""

    def emit(self, event: str, attributes: dict[str, Any]) -> None:
        return None


@dataclass(frozen=True)
class NoopOrchestrationHook:
    """Default hook slot for future LangGraph middleware and policy callbacks."""

    async def before_model(self, call_number: int) -> None:
        return None

    async def after_model(self, call_number: int, response: Any) -> None:
        return None

    async def before_tool(self, name: str, arguments: dict[str, Any]) -> None:
        return None

    async def after_tool(self, name: str, output: str | None, error_type: str | None) -> None:
        return None


@dataclass(frozen=True)
class DefaultToolResultProcessor:
    """Generic result processor that accepts text and structured JSON model output."""

    def process(self, name: str, output: str, state: dict[str, Any]) -> str | None:
        return None

    def parse_answer(self, content: Any, state: dict[str, Any]) -> dict[str, Any] | str:
        import json

        try:
            value = json.loads(content)
        except (TypeError, ValueError):
            return "invalid_answer"
        return value if isinstance(value, dict) else "invalid_answer"


class DefaultFeedbackValidator:
    """Accept structurally parsed output; targets inject domain-specific validation."""

    def validate(self, answer: Any, state: dict[str, Any]) -> str | None:
        return None


@dataclass(frozen=True)
class DefaultCandidateEvaluator:
    """Expose the current reviewed-reference proxy metric behind an evaluator interface."""

    def evaluate(self, result: dict[str, Any], reference_ids: set[str]) -> dict[str, Any]:
        cited = set(result.get("citations", []))
        return {
            "answered_with_reviewed_reference": result.get("status") == "answered" and bool(cited & reference_ids),
            "proxy_metric": True,
        }


@dataclass(frozen=True)
class PromptContext:
    """Static prompt plus an optional request-specific context builder."""

    prompt: str
    context_builder: Callable[[str], str | None] | None = None

    def system_prompt(self) -> str:
        return self.prompt

    def context_for(self, question: str) -> str | None:
        return self.context_builder(question) if self.context_builder else None


@dataclass(frozen=True)
class BoundedStopCondition:
    """Default stop policy backed by the same limits enforced by the runner."""

    max_elapsed_seconds: float = 3600

    def should_stop(self, model_calls: int, tool_calls: int, elapsed_seconds: float) -> str | None:
        return "timeout" if elapsed_seconds >= self.max_elapsed_seconds else None


@dataclass(frozen=True)
class HarnessComponents:
    """All Harness dependencies supplied to the target agent's bounded loop."""

    model: ModelClient
    prompt_context: PromptContextProvider
    tool_registry: ToolRegistry
    skill_registry: SkillRegistry
    execution_environment: ExecutionEnvironment
    session_state_factory: Callable[[], SessionState]
    validator: FeedbackValidator
    approval_policy: ApprovalPolicy
    observer: Observer
    evaluator: CandidateEvaluator
    stop_condition: StopCondition = field(default_factory=BoundedStopCondition)
    subagent_router: SubagentRouter | None = None
    hooks: tuple[OrchestrationHook, ...] = ()
    middleware: tuple[Any, ...] = ()
    tool_result_processor: ToolResultProcessor = field(default_factory=DefaultToolResultProcessor)

    @classmethod
    def defaults(cls, *, model: ModelClient, prompt: str, tools: list[Any]) -> HarnessComponents:
        registry = StaticToolRegistry(tuple(tools))
        indexed = {item.name: item for item in tools}
        return cls(
            model=model,
            prompt_context=PromptContext(prompt),
            tool_registry=registry,
            skill_registry=EmptySkillRegistry(),
            execution_environment=ToolExecutionEnvironment(indexed),
            session_state_factory=InMemorySessionState,
            validator=DefaultFeedbackValidator(),
            approval_policy=BasicApprovalPolicy(frozenset(indexed)),
            observer=NullObserver(),
            evaluator=DefaultCandidateEvaluator(),
            hooks=(NoopOrchestrationHook(),),
        )


async def run_hooks(hooks: tuple[OrchestrationHook, ...], method: str, *args: Any) -> None:
    """Call the configured orchestration hook stage in order."""
    for hook in hooks:
        callback = getattr(hook, method)
        value = callback(*args)
        if isinstance(value, Awaitable):
            await value


@dataclass
class TimedObserver:
    """Small local observer that can be adapted to Relay or metrics backends."""

    callback: Callable[[str, dict[str, Any]], None]

    def emit(self, event: str, attributes: dict[str, Any]) -> None:
        self.callback(event, {**attributes, "observed_at": time.monotonic()})
