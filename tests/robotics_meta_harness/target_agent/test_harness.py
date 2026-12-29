# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from robotics_meta_harness.harness.agent_loop import AgentLoop
from robotics_meta_harness.harness.contracts import BoundedStopCondition
from robotics_meta_harness.harness.contracts import EmptySkillRegistry
from robotics_meta_harness.harness.contracts import HarnessComponents
from robotics_meta_harness.harness.contracts import NoopOrchestrationHook
from robotics_meta_harness.harness.contracts import PromptContext
from robotics_meta_harness.harness.contracts import StaticSkillRegistry
from robotics_meta_harness.harness.contracts import StaticToolRegistry
from robotics_meta_harness.harness.contracts import ToolExecutionEnvironment
from robotics_meta_harness.target_agent.retrieval_qa.runner import RetrievalQARunner
from robotics_meta_harness.target_agent.retrieval_qa.runner import RetrievalResultProcessor
from robotics_meta_harness.target_agent.retrieval_qa.runtime import DeepAgentsRuntime
from robotics_meta_harness.target_agent.retrieval_qa.runtime import LangGraphRuntime
from robotics_meta_harness.target_agent.retrieval_qa.runtime import build_graph_runtime
from robotics_meta_harness.target_agent.retrieval_qa.runtime import readonly_skill_permissions
from robotics_meta_harness.target_agent.retrieval_qa.skills import load_builtin_skills


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, _messages):
        return next(self.responses)


@tool
async def retrieve(query: str) -> str:
    """Return one evidence chunk."""
    return json.dumps({"chunks": [{"id": "ref-1", "kind": "text", "text": f"evidence for {query}"}]})


@tool
async def load_skill(name: str) -> str:
    """Load one task skill."""
    return f"skill:{name}"


class RecordingObserver:
    def __init__(self):
        self.events = []

    def emit(self, event, attributes):
        self.events.append((event, attributes))


class DenyToolPolicy:
    def allow_tool(self, name, arguments):
        return False

    def allow_model_call(self, used, limit):
        return used < limit

    def allow_tool_call(self, used, limit):
        return used < limit


class StopImmediately:
    def should_stop(self, model_calls, tool_calls, elapsed_seconds):
        return "policy_stop"


class Hook(NoopOrchestrationHook):
    def __init__(self):
        self.calls = []

    async def before_model(self, call_number):
        self.calls.append(("before_model", call_number))

    async def after_model(self, call_number, response):
        self.calls.append(("after_model", call_number))

    async def before_tool(self, name, arguments):
        self.calls.append(("before_tool", name))

    async def after_tool(self, name, output, error_type):
        self.calls.append(("after_tool", name, error_type))


def components(
    model, *, prompt="system", observer=None, policy=None, stop=None, hooks=(), state_sink=None, with_skill=False
):
    tools = [retrieve, load_skill] if with_skill else [retrieve]
    defaults = HarnessComponents.defaults(model=model, prompt=prompt, tools=tools)
    observed_states = []

    def make_state():
        state = defaults.session_state_factory()
        observed_states.append(state)
        if state_sink is not None:
            state_sink.append(state)
        return state

    return HarnessComponents(
        model=model,
        prompt_context=PromptContext(prompt, lambda question: f"context:{question}"),
        tool_registry=StaticToolRegistry(
            tuple(tools), classes={item.name: ("special" if item.name == "load_skill" else "tool") for item in tools}
        ),
        skill_registry=(
            StaticSkillRegistry({"retrieval_policy": "Prefer direct evidence reads."})
            if with_skill
            else EmptySkillRegistry()
        ),
        execution_environment=ToolExecutionEnvironment({item.name: item for item in tools}),
        session_state_factory=make_state,
        validator=defaults.validator,
        tool_result_processor=RetrievalResultProcessor({"retrieve"}),
        approval_policy=policy or defaults.approval_policy,
        observer=observer or defaults.observer,
        stop_condition=stop or defaults.stop_condition,
        hooks=tuple(hooks),
    )


class RecordingRuntime:
    def __init__(self):
        self.graph = None
        self.name = None

    def compile_graph(self, graph, *, name):
        self.graph = graph
        self.name = name
        return graph.compile(name=name)


def tool_call():
    return AIMessage(content="", tool_calls=[{"name": "retrieve", "args": {"query": "q"}, "id": "1"}])


def answer():
    return AIMessage(content=json.dumps({"status": "answered", "answer": "supported", "citations": ["ref-1"]}))


@pytest.mark.asyncio
async def test_generic_agent_loop_uses_registered_non_retrieval_tools():
    @tool
    async def calculator(expression: str) -> str:
        """Evaluate a bounded expression."""
        return f"value:{expression}"

    model = FakeModel(
        [
            AIMessage(content="", tool_calls=[{"name": "calculator", "args": {"expression": "2+2"}, "id": "calc-1"}]),
            AIMessage(content=json.dumps({"value": 4, "unit": "count"})),
        ]
    )
    registered = HarnessComponents.defaults(model=model, prompt="Return a JSON object.", tools=[calculator])
    loop = AgentLoop(model, [calculator], "unused", components=registered)
    result = await loop.run("calculate")
    assert result["status"] == "completed"
    assert result["result"] == {"value": 4, "unit": "count"}
    assert [event["name"] for event in result["trace"] if event["type"] == "tool"] == ["calculator"]


@pytest.mark.asyncio
async def test_generic_input_cap_keeps_default_and_allows_bounded_structured_requests():
    model = FakeModel([AIMessage(content='{"ok":true}')])
    default = AgentLoop(model, [], "system", max_tool_calls=0)
    rejected = await default.run("x" * 10001)
    assert rejected["termination_reason"] == "invalid_question"
    assert rejected["model_calls"] == 0
    structured = AgentLoop(model, [], "system", max_tool_calls=0, max_input_chars=20000)
    result = await structured.run("x" * 10001)
    assert result["status"] == "completed"
    assert result["result"] == {"ok": True}
    assert (await structured.run("x" * 20001))["termination_reason"] == "invalid_question"


@pytest.mark.parametrize("limit", [0, 1_000_001])
def test_generic_input_cap_must_be_bounded(limit):
    with pytest.raises(ValueError, match="input limit"):
        AgentLoop(FakeModel([]), [], "system", max_input_chars=limit)


@pytest.mark.asyncio
async def test_injected_context_execution_hook_state_and_observer_are_connected():
    model = FakeModel([tool_call(), answer()])
    observer = RecordingObserver()
    hook = Hook()
    observed_states = []
    injected = components(model, observer=observer, hooks=(hook,), state_sink=observed_states)
    runtime = RecordingRuntime()
    runner = RetrievalQARunner(
        model, [retrieve], "unused", evidence_tools={"retrieve"}, components=injected, runtime=runtime
    )

    result = await runner.run("question")

    assert result["status"] == "answered"
    assert injected.skill_registry.list_skills() == []
    assert runtime.name == "agent_loop"
    assert set(runtime.graph.nodes) >= {"model", "tools", "stop"}
    assert observed_states[-1].get("model_calls") == 2
    assert observed_states[-1].get("tool_calls") == 1
    assert observed_states[-1].get("domain_state")["observed_chunks"] == {
        "ref-1": {"id": "ref-1", "kind": "text", "text": "evidence for q"}
    }
    assert [event for event, _ in observer.events] == [
        "model.started",
        "model.completed",
        "tool.started",
        "tool.completed",
        "model.started",
        "model.completed",
        "run.completed",
    ]
    assert [item[0] for item in hook.calls] == [
        "before_model",
        "after_model",
        "before_tool",
        "after_tool",
        "before_model",
        "after_model",
    ]


@pytest.mark.asyncio
async def test_skill_loading_does_not_consume_retrieval_tool_budget():
    model = FakeModel(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "load_skill", "args": {"name": "retrieval_policy"}, "id": "s1"}],
            ),
            tool_call(),
            answer(),
        ]
    )
    states = []
    runner = RetrievalQARunner(
        model,
        [retrieve, load_skill],
        "system",
        evidence_tools={"retrieve"},
        max_tool_calls=1,
        components=components(model, with_skill=True, state_sink=states),
    )
    result = await runner.run("question")
    assert result["status"] == "answered"
    assert result["tool_calls"] == 2
    assert states[-1].get("tool_calls") == 1
    assert result["skill_calls"] == 1


@pytest.mark.asyncio
async def test_permission_policy_denies_tool_before_execution():
    model = FakeModel([tool_call()])
    runner = RetrievalQARunner(
        model,
        [retrieve],
        "system",
        evidence_tools={"retrieve"},
        components=components(model, policy=DenyToolPolicy()),
    )
    result = await runner.run("question")
    assert result["termination_reason"] == "tool_denied"
    assert result["tool_calls"] == 0


@pytest.mark.asyncio
async def test_stop_condition_and_runtime_boundaries_are_available():
    model = FakeModel([answer()])
    runner = RetrievalQARunner(
        model,
        [retrieve],
        "system",
        evidence_tools={"retrieve"},
        components=components(model, stop=StopImmediately()),
    )
    assert (await runner.run("question"))["termination_reason"] == "policy_stop"
    assert BoundedStopCondition(0).should_stop(0, 0, 0) == "timeout"
    assert isinstance(LangGraphRuntime(), LangGraphRuntime)
    assert isinstance(build_graph_runtime(), LangGraphRuntime)
    with pytest.raises(ValueError, match="requires the langgraph runtime"):
        build_graph_runtime("deepagents")


def test_deepagents_runtime_compiles_with_progressive_skills_middleware():
    agent = DeepAgentsRuntime().compile_agent(
        model=FakeListChatModel(responses=["done"]),
        tools=[retrieve],
        system_prompt="Use retrieved evidence.",
        name="retrieval_qa_skill_test",
        skill_registry=load_builtin_skills(),
    )
    assert "SkillsMiddleware.before_agent" in agent.nodes
    assert "model" in agent.nodes and "tools" in agent.nodes
    with pytest.raises(ValueError, match="explicit read-only backend"):
        DeepAgentsRuntime().compile_agent(
            model=FakeListChatModel(responses=["done"]),
            tools=[retrieve],
            system_prompt="Use retrieved evidence.",
            name="invalid_skill_backend",
            skill_sources=["/skills/"],
        )
    permissions = readonly_skill_permissions()
    assert any(item.mode == "deny" and "write" in item.operations for item in permissions)
    assert all(item.mode == "deny" for item in permissions if item.paths == ["/**"])
