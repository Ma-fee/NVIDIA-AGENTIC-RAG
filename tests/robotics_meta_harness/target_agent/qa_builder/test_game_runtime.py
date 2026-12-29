# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise real AgentLoops and the formal QA factory with only model/retrieval I/O stubbed."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool

from robotics_meta_harness.meta_harness.contracts import PromotionDecision
from robotics_meta_harness.meta_harness.runtime.active_records import write_promoted_record
from robotics_meta_harness.meta_harness.runtime.candidate_snapshots import save_candidate_snapshot
from robotics_meta_harness.target_agent.qa_builder import register as qa_register
from robotics_meta_harness.target_agent.qa_builder.adversarial import runtime as game_runtime
from robotics_meta_harness.target_agent.qa_builder.adversarial.config import AdversarialQAGameConfig
from robotics_meta_harness.target_agent.qa_builder.adversarial.runtime import build_game_factory
from robotics_meta_harness.target_agent.qa_builder.register import qa_adversarial_game
from robotics_meta_harness.target_agent.retrieval_qa.register import RetrievalQAConfig
from tests.robotics_meta_harness.test_candidate_snapshot import _candidate

from .test_game import challenge_result
from .test_game import judgment_result
from .test_game import solver_response


class FakeModel:
    def __init__(self, role, on_solver=None):
        self.role = role
        self.requests = []
        self.on_solver = on_solver
        self.solver_runs = 0
        self.questions = []

    def bind_tools(self, tools):
        async def invoke(messages):
            return await self.respond(messages, {item.name for item in tools})

        return SimpleNamespace(ainvoke=invoke)

    async def ainvoke(self, messages):
        return await self.respond(messages, set())

    async def respond(self, messages, tool_names):
        self.requests.append((messages, tool_names))
        if "QA Builder in judge mode" in messages[0].content:
            assert self.role == "builder" and not tool_names
            assert "PRIVATE_CHUNK_BODY" not in messages[-1].content
            return AIMessage(content=json.dumps(judgment_result()["result"]))
        if isinstance(messages[-1], ToolMessage):
            payload = (
                challenge_result()["result"]
                if self.role == "builder"
                else {key: solver_response()[key] for key in ("status", "answer", "citations")}
            )
            if self.role == "builder":
                payload["question"] = self.questions[-1]
            return AIMessage(content=json.dumps(payload))
        if self.role == "builder":
            self.questions.append(f"What maintenance interval applies to operating scenario {len(self.questions) + 1}?")
        if self.role == "solver":
            self.solver_runs += 1
            if self.on_solver is not None:
                self.on_solver(self.solver_runs)
        name = "search_chunks_hybrid" if self.role == "builder" else "robotics_chunk_tools__search_chunks_hybrid"
        assert name in tool_names
        return AIMessage(content="", tool_calls=[{"name": name, "args": {"query": "maintenance"}, "id": "search-1"}])


class FakeClient:
    def __init__(self, *_args, **_kwargs):
        pass

    async def search(self, *_args, **_kwargs):
        return json.dumps({"chunks": list(challenge_result()["domain_state"]["observed_chunks"].values())})


class FakeBuilder:
    def __init__(self, on_solver=None):
        self.builder_model = FakeModel("builder")
        self.solver_model = FakeModel("solver", on_solver)
        self.tool_requests = []

    async def get_llm(self, reference, **_kwargs):
        return self.builder_model if str(reference) == "builder_model" else self.solver_model

    async def get_tools(self, *, tool_names, wrapper_type):
        self.tool_requests.append(tool_names)
        assert wrapper_type is not None

        async def inspect(query: str = "") -> str:
            return await FakeClient().search(query)

        return [
            StructuredTool.from_function(
                coroutine=inspect, name=f"robotics_chunk_tools__{name}", description="Inspect curated chunks."
            )
            for name in ("search_chunks_hybrid", "list_sections", "read_section_chunks", "search_chunks_dense")
        ]


def config(tmp_path, **updates):
    return AdversarialQAGameConfig(
        llm="builder_model",
        solver=RetrievalQAConfig(llm="solver_model", active_snapshot_root=str(tmp_path / "active")),
        output_directory=str(tmp_path / "output"),
        max_rounds=2,
        target_samples=2,
        solver_attempts=3,
        **updates,
    )


def select_test_promoted_version(root: Path):
    """Host fixture only: tests do not grant publication tools to either game agent."""
    directory = root / save_candidate_snapshot(_candidate("Host-selected second Solver instructions."), root)
    manifest = json.loads((directory / "manifest.json").read_text())
    version = manifest["version_id"]
    write_promoted_record(
        PromotionDecision(
            case_id="case-1",
            candidate_version_id=version,
            parent_version="placeholder-0",
            status="promoted",
            reasons=["Explicit host fixture selection."],
            trial_report_id="host-fixture",
        ),
        root,
    )
    (root / "active" / "current.json").write_text(json.dumps({"version_id": version}))
    return version


async def test_real_game_pins_active_version_across_rounds_and_new_game_loads_new_version(tmp_path, monkeypatch):
    monkeypatch.setattr(game_runtime, "ChunkSearchClient", FakeClient)
    root = tmp_path / "active"
    selected = []

    def host_changes_pointer(run):
        if run == 1:
            selected.append(select_test_promoted_version(root))

    builder = FakeBuilder(host_changes_pointer)
    create = await build_game_factory(config(tmp_path), builder)
    first = create(output_directory=tmp_path / "game-a", max_rounds=2, target_samples=2)
    assert first.retrieval_qa.max_tool_calls == 5 and first.retrieval_qa.max_model_calls == 8
    assert "load_skill" in first.retrieval_qa.tools
    assert first.qa_builder.model is first.judge.model is builder.builder_model
    assert first.judge.tools == {} and first.qa_builder.tools
    assert first.retrieval_qa.checkpointer is None
    assert first.sampling_plan.solver_attempts == 3
    assert first.curriculum_enabled is True
    assert first.retrieval_qa.components.middleware  # The formal QA audit middleware is retained.
    result_a = await first.run("maintenance")
    assert result_a.status == "target_reached"
    assert len(result_a.turns) == 6
    assert result_a.solver.version_id == "placeholder-0"
    assert selected
    assert all("<EVOLVE>" in messages[0].content for messages, _ in builder.solver_model.requests)
    assert all(
        "Host-selected second Solver instructions." not in messages[0].content
        for messages, _ in builder.solver_model.requests
    )
    for messages, _ in builder.solver_model.requests:
        assert "reference_answer" not in messages[1].content
        assert messages[1].content in builder.builder_model.questions
    # Graph state is invocation-local: the first call of each question has no prior ToolMessage.
    initial_calls = [
        messages for messages, _ in builder.solver_model.requests if not isinstance(messages[-1], ToolMessage)
    ]
    assert len(initial_calls) == 6
    assert all(len(messages) == 2 for messages in initial_calls)

    second = create(output_directory=tmp_path / "game-b", max_rounds=1, target_samples=1)
    result_b = await second.run("maintenance")
    assert result_b.status == "target_reached"
    assert result_b.solver.version_id == selected[0]
    assert "Host-selected second Solver instructions." in builder.solver_model.requests[-1][0][0].content
    assert all("retrieval-evidence" in messages[0].content for messages, _ in builder.solver_model.requests)


@pytest.mark.parametrize("checkpoint_enabled", [False, True])
async def test_builder_session_directory_does_not_require_checkpoint(tmp_path, monkeypatch, checkpoint_enabled):
    calls = []

    class FakeRunner:
        def __init__(self, *_args, output_directory, checkpointer, **_kwargs):
            self.directory = output_directory
            self.checkpointer = checkpointer

        async def run(self, _question, *, session_id=None):
            calls.append((self.directory, self.checkpointer, session_id))
            return {"generated_candidates": 0}

    monkeypatch.setattr(qa_register, "QABuilderRunner", FakeRunner)
    cfg = qa_register.QABuilderAgentConfig(
        llm="builder_model",
        output_directory=str(tmp_path / "output"),
        checkpoint_path=str(tmp_path / "checkpoint.sqlite") if checkpoint_enabled else None,
    )
    registration = qa_register.qa_builder_agent.__wrapped__(cfg, FakeBuilder())
    try:
        fn = (await anext(registration)).single_fn
        await fn(json.dumps({"question": "Find evidence.", "session_id": "builder-session"}))
    finally:
        await registration.aclose()
    directory, checkpointer, session_id = calls[0]
    assert directory.parent == tmp_path / "output"
    assert directory.name.startswith("session-")
    assert (checkpointer is not None) == checkpoint_enabled
    assert session_id == ("builder-session" if checkpoint_enabled else None)


async def test_registration_enforces_host_limits_and_isolates_output_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(game_runtime, "ChunkSearchClient", FakeClient)
    builder = FakeBuilder()
    cfg = config(tmp_path)
    registration = qa_adversarial_game.__wrapped__(cfg, builder)
    try:
        fn = (await anext(registration)).single_fn
        for request in ["not json", '{"topic":"x","max_rounds":true}', '{"topic":"x","solver":{}}']:
            result = json.loads(await fn(request))
            assert result["termination_reason"] == "invalid_game_request"
        result = json.loads(await fn('{"topic":"x","max_rounds":3}'))
        assert result["termination_reason"] == "game_limit_exceeded"
        assert not builder.builder_model.requests
        for session in ["first", "second"]:
            result = json.loads(
                await fn(
                    json.dumps(
                        {
                            "topic": "maintenance",
                            "session_id": session,
                            "max_rounds": 1,
                            "target_samples": 1,
                        }
                    )
                )
            )
            assert result["status"] == "target_reached"
        directories = list((tmp_path / "output").glob("session-*"))
        assert len(directories) == 2
        assert all((directory / "game.json").exists() for directory in directories)
        result = json.loads(await fn('{"topic":"maintenance","session_id":"first"}'))
        assert result["termination_reason"] == "game_artifact_conflict"
    finally:
        await registration.aclose()


async def test_registration_rejects_symlink_base_before_creating_session_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(game_runtime, "ChunkSearchClient", FakeClient)
    target = tmp_path / "outside"
    target.mkdir()
    link = tmp_path / "linked-output"
    link.symlink_to(target, target_is_directory=True)
    cfg = config(tmp_path)
    cfg.output_directory = str(link)
    registration = qa_adversarial_game.__wrapped__(cfg, FakeBuilder())
    try:
        fn = (await anext(registration)).single_fn
        result = json.loads(await fn('{"topic":"maintenance","session_id":"new-session"}'))
        assert result["termination_reason"] == "game_integrity_error"
        assert not list(target.iterdir())
    finally:
        await registration.aclose()


def test_judge_cannot_gain_tools_and_solver_cannot_enable_shared_checkpoint(tmp_path):
    with pytest.raises(ValueError):
        AdversarialQAGameConfig.model_validate(
            {
                "llm": "builder_model",
                "solver": {"llm": "solver_model"},
                "judge": {"tools": ["search_chunks_hybrid"]},
            }
        )
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        AdversarialQAGameConfig.model_validate(
            {
                "llm": "builder_model",
                "solver": {"llm": "solver_model"},
                "max_tool_calls": 20,
            }
        )
    with pytest.raises(ValueError, match="checkpoints must be disabled"):
        AdversarialQAGameConfig(
            llm="builder_model",
            solver=RetrievalQAConfig(llm="solver_model", checkpoint_path=str(tmp_path / "cp.db")),
        )


async def test_yaml_prompt_file_variables_and_tool_descriptions_are_applied(tmp_path, monkeypatch):
    monkeypatch.setattr(game_runtime, "ChunkSearchClient", FakeClient)
    prompt = tmp_path / "challenge.j2"
    prompt.write_text("{{ label }} {% for tool in tools %}{{ tool.name }}: {{ tool.description }}{% endfor %}")
    cfg = config(tmp_path)
    cfg.challenge.prompt_file = str(prompt)
    cfg.challenge.prompt_variables = {"label": "Configured challenge"}
    cfg.challenge.tools = ["search_chunks_hybrid"]
    cfg.challenge.evidence_tools = ["search_chunks_hybrid"]
    cfg.challenge.tool_descriptions = {"search_chunks_hybrid": "Use approved hybrid evidence."}
    create = await build_game_factory(cfg, FakeBuilder())
    instance = create(output_directory=tmp_path / "output", max_rounds=1, target_samples=1)
    assert "Configured challenge" in instance.qa_builder.prompt
    assert "Use approved hybrid evidence." in instance.qa_builder.prompt
    assert set(instance.qa_builder.tools) == {"search_chunks_hybrid"}
    assert "QA Builder in judge mode" in instance.judge.prompt
    assert not instance.judge.tools
