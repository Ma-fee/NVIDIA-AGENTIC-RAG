# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import csv
import hashlib
import json
import stat
from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage

from robotics_meta_harness.target_agent.qa_builder.adversarial.artifacts import canonical_json
from robotics_meta_harness.target_agent.qa_builder.adversarial.contracts import QuestionChallenge
from robotics_meta_harness.target_agent.qa_builder.adversarial.contracts import SolverProfile
from robotics_meta_harness.target_agent.qa_builder.adversarial.orchestrator import AdversarialQAGame
from robotics_meta_harness.target_agent.qa_builder.adversarial.orchestrator import ChallengeResultProcessor
from robotics_meta_harness.target_agent.qa_builder.adversarial.orchestrator import JudgeResultProcessor
from robotics_meta_harness.target_agent.qa_builder.adversarial.orchestrator import build_judge_loop


class FakeAgent:
    def __init__(self, results):
        self.results = iter(results)
        self.requests = []

    async def run(self, request, *, session_id=None):
        parsed = json.loads(request) if isinstance(request, str) and request.startswith("{") else request
        self.requests.append((parsed, session_id))
        return deepcopy(next(self.results))


def challenge_result():
    return {
        "status": "completed",
        "termination_reason": "submitted",
        "result": {
            "question": "What is the maintenance interval?",
            "reference_answer": "Every 12 months under normal operating conditions.",
            "reference_chunk_ids": ["chunk-1"],
            "difficulty_group": "general",
        },
        "domain_state": {
            "observed_chunks": {
                "chunk-1": {
                    "id": "chunk-1",
                    "kind": "text",
                    "text": "PRIVATE_CHUNK_BODY: every 12 months under normal operating conditions.",
                }
            }
        },
    }


def solver_response(**updates):
    return {
        "status": "answered",
        "termination_reason": "submitted",
        "answer": "Under normal operating conditions, service every 12 months.",
        "citations": ["chunk-1"],
        "observed_chunk_ids": ["chunk-1", "chunk-2"],
        "retrieval_calls": 1,
        "tool_calls": 2,
        "model_calls": 3,
        **updates,
    }


def judgment_result(**updates):
    return {
        "status": "completed",
        "termination_reason": "submitted",
        "result": {
            "accepted": True,
            "reason": "The frozen answer requirements are satisfied; source review remains pending.",
            **updates,
        },
    }


def solver_profile():
    return SolverProfile(
        version_id="placeholder-0",
        decision_instructions_sha256=hashlib.sha256(b"<EVOLVE>").hexdigest(),
        llm="solver_model",
        tool_group="robotics_chunk_tools",
        max_tool_calls=5,
        max_model_calls=8,
        timeout_seconds=120.0,
        request_context_sha256=hashlib.sha256(b"").hexdigest(),
    )


def game(builder, qa, judge, **kwargs):
    return AdversarialQAGame(builder, qa, judge=judge, solver_profile=solver_profile(), **kwargs)


async def test_game_commits_standard_before_solving_and_never_uses_solver_answer_as_gold(tmp_path):
    class InspectingSolver(FakeAgent):
        async def run(self, request, **kwargs):
            [path] = list((tmp_path / "challenges").glob("*.json"))
            packet = json.loads(path.read_text())
            assert (
                packet["payload"]["challenge"]["reference_answer"] == challenge_result()["result"]["reference_answer"]
            )
            assert packet["payload"]["solver"]["version_id"] == "placeholder-0"
            assert packet["sha256"] == hashlib.sha256(canonical_json(packet["payload"]).encode()).hexdigest()
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
            return await super().run(request, **kwargs)

    builder = FakeAgent([challenge_result()])
    qa = InspectingSolver([solver_response()])
    judge = FakeAgent([judgment_result()])
    result = await game(builder, qa, judge, output_directory=tmp_path, max_rounds=1, target_samples=1).run(
        "maintenance"
    )

    assert result.status == "target_reached"
    assert result.accepted_samples[0]["answer"] == challenge_result()["result"]["reference_answer"]
    assert result.accepted_samples[0]["solver_answer"] == solver_response()["answer"]
    assert result.turns[0].tool_calls == 2
    assert (tmp_path / "qrels.txt").read_text() == "qa-000001 Q0 chunk-1 1\n"
    with (tmp_path / "topics.tsv").open(newline="") as stream:
        assert (
            list(csv.DictReader(stream, delimiter="\t"))[0]["answer"]
            == challenge_result()["result"]["reference_answer"]
        )
    assert qa.requests == [(challenge_result()["result"]["question"], None)]
    request = judge.requests[0][0]
    assert request["challenge"]["reference_answer"] == challenge_result()["result"]["reference_answer"]
    assert "PRIVATE_CHUNK_BODY" not in json.dumps(request)
    assert "chunk-2" not in request["retrieval_response"]["observed_chunk_ids"]
    metadata = json.loads((tmp_path / "dataset.json").read_text())
    assert metadata["status"] == "pending_review" and metadata["schema_version"] == 3
    assert metadata["game_result"] == "game_result.json"
    assert json.loads((tmp_path / "game_result.json").read_text())["solver"]["max_tool_calls"] == 5
    result_document = json.loads((tmp_path / "game_result.json").read_text())
    assert result_document["target_samples"] == result_document["max_rounds"] == 1
    assert result_document["challenge_reports"][0]["planned_attempts"] == 1
    assert result_document["curriculum"]["schema_version"] == 2
    assert "solver_profile_sha256" not in result_document["curriculum"]
    assert "topic_sha256" not in result_document["curriculum"]
    with pytest.raises(FileExistsError):
        await game(builder, qa, judge, output_directory=tmp_path, max_rounds=1).run("repeat")
    assert len(builder.requests) == 1


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"citations": ["unobserved"]}, "unobserved_citation"),
        ({"citations": ["chunk-2"]}, "reference_not_cited"),
        ({"citations": ["chunk-2"], "observed_chunk_ids": ["chunk-2"]}, "reference_not_observed"),
        ({"status": "error", "termination_reason": "tool_budget_exceeded"}, "solver_execution_error"),
        ({"termination_reason": "timeout"}, "solver_execution_error"),
        ({"status": "error", "termination_reason": "invalid_answer"}, "answer_contract_error"),
        ({"status": "error", "termination_reason": "unobserved_citation"}, "unobserved_citation"),
        ({"status": "insufficient_evidence", "citations": []}, "not_answered"),
        ({"citations": None}, "answer_contract_error"),
    ],
)
async def test_hard_failures_skip_judge_and_preserve_pre_answer_standard(tmp_path, updates, reason):
    judge = FakeAgent([])
    result = await game(
        FakeAgent([challenge_result()]),
        FakeAgent([solver_response(**updates)]),
        judge,
        output_directory=tmp_path,
        max_rounds=1,
        target_samples=1,
    ).run("maintenance")
    assert result.status == "review_incomplete"
    assert result.accepted_samples == []
    assert result.turns[0].rejection_reason == reason
    assert result.turns[0].judge is None
    assert judge.requests == []
    [failure] = json.loads((tmp_path / "rejected_questions.json").read_text())
    assert failure["reference_answer"] == challenge_result()["result"]["reference_answer"]
    assert failure["reference_chunk_ids"] == ["chunk-1"]
    assert failure["reason"] == reason
    assert failure["challenge_sha256"] == result.turns[0].challenge_sha256
    assert (tmp_path / "qrels.txt").read_text() == ""


async def test_judge_rejection_is_recorded_without_changing_the_committed_standard():
    judge = FakeAgent([judgment_result(accepted=False, reason="Applicability condition is absent.")])
    result = await game(
        FakeAgent([challenge_result()]),
        FakeAgent([solver_response(answer="Every 12 months.")]),
        judge,
        max_rounds=1,
    ).run("maintenance")
    assert result.turns[0].rejection_reason == "judge_rejected"
    assert not result.accepted_samples


@pytest.mark.parametrize("follow_ups", [0, 1])
async def test_follow_up_context_only_reaches_builder_and_creates_new_commit(follow_ups, tmp_path):
    revised = challenge_result()
    revised["result"]["question"] = "Under normal conditions, how often should maintenance be performed?"
    builder = FakeAgent([challenge_result(), revised])
    qa = FakeAgent([solver_response(status="insufficient_evidence", citations=[])] * 2)
    result = await game(
        builder,
        qa,
        FakeAgent([]),
        output_directory=tmp_path,
        max_rounds=2,
        max_follow_ups=follow_ups,
    ).run("maintenance")
    feedback = builder.requests[1][0]["follow_up"]
    if follow_ups:
        assert feedback["reason"] == "not_answered"
        assert feedback["challenge_id"] == result.turns[0].challenge_id
    else:
        assert feedback is None
    assert qa.requests == [(challenge_result()["result"]["question"], None), (revised["result"]["question"], None)]
    packets = [json.loads(path.read_text())["payload"] for path in (tmp_path / "challenges").glob("*.json")]
    assert len(packets) == 2
    assert len({turn.challenge_id for turn in result.turns}) == 2
    assert next(packet for packet in packets if packet["turn_id"] == 2)["parent_challenge_id"] == (
        result.turns[0].challenge_id if follow_ups else None
    )


@pytest.mark.parametrize("bad_kind", ["invalid_output", "missing_reason"])
async def test_judgment_protocol_retry_keeps_same_standard_and_does_not_rerun_solver(bad_kind):
    bad = judgment_result()
    if bad_kind == "invalid_output":
        bad = {"status": "error", "termination_reason": "invalid_challenge_judgment", "result": {}}
    else:
        bad["result"].pop("reason")
    judge = FakeAgent([bad, judgment_result()])
    qa = FakeAgent([solver_response()])
    result = await game(FakeAgent([challenge_result()]), qa, judge, max_rounds=1, target_samples=1).run("maintenance")
    assert result.status == "target_reached"
    assert len(qa.requests) == 1
    assert result.turns[0].judge_attempts == 2
    first, second = [request for request, _ in judge.requests]
    assert first["challenge"] == second["challenge"]
    assert "challenge_sha256" not in first and "challenge_sha256" not in second
    assert first["protocol_repair"] is False and second["protocol_repair"] is True


async def test_judgment_failure_is_not_mislabeled_as_solver_failure_and_retry_is_bounded():
    judge = FakeAgent([{"status": "error", "termination_reason": "invalid_challenge_judgment"}] * 2)
    result = await game(
        FakeAgent([challenge_result()]),
        FakeAgent([solver_response()]),
        judge,
        max_rounds=1,
        judge_retries=1,
        judge_max_model_calls=4,
    ).run("maintenance")
    assert result.turns[0].rejection_reason == "invalid_judgment"
    assert result.turns[0].retrieval_status == "answered"
    assert result.turns[0].judge_attempts == 2
    assert len(result.rejected_questions) == 1
    assert result.rounds == 1  # A judge retry is not a new challenge round.


async def test_provider_error_does_not_spend_protocol_retry():
    judge = FakeAgent([{"status": "error", "termination_reason": "model_error"}])
    result = await game(
        FakeAgent([challenge_result()]),
        FakeAgent([solver_response()]),
        judge,
        max_rounds=1,
        judge_retries=2,
    ).run("maintenance")
    assert result.turns[0].judge_attempts == 1
    assert result.turns[0].judge_termination_reason == "model_error"
    assert result.rejected_attempts == ["round 1: judgment model_error attempts=1"]


async def test_nonempty_legacy_output_is_rejected_before_generating_a_challenge(tmp_path):
    (tmp_path / "topics.tsv").write_text("old dataset")
    builder = FakeAgent([])
    with pytest.raises(FileExistsError, match="must be empty"):
        await game(builder, FakeAgent([]), FakeAgent([]), output_directory=tmp_path, max_rounds=1).run("maintenance")
    assert not builder.requests
    assert not (tmp_path / "game.json").exists()
    assert (tmp_path / "topics.tsv").read_text() == "old dataset"


async def test_output_directory_symlink_is_rejected_without_writing_target(tmp_path):
    destination = tmp_path / "destination"
    destination.mkdir()
    link = tmp_path / "link"
    link.symlink_to(destination, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        await game(FakeAgent([]), FakeAgent([]), FakeAgent([]), output_directory=link, max_rounds=1).run("maintenance")
    assert not list(destination.iterdir())


async def test_unobserved_reference_never_invokes_solver_or_creates_commitment(tmp_path):
    challenge = challenge_result()
    challenge["domain_state"]["observed_chunks"].clear()
    qa = FakeAgent([])
    result = await game(
        FakeAgent([challenge]),
        qa,
        FakeAgent([]),
        output_directory=tmp_path,
        max_rounds=1,
    ).run("maintenance")
    assert not qa.requests and not result.turns
    assert result.rounds == 1
    assert not (tmp_path / "challenges").exists()
    assert result.status == "review_incomplete"


async def test_changed_commitment_stops_before_judging_or_exporting_dataset(tmp_path):
    class TamperingSolver(FakeAgent):
        async def run(self, request, **kwargs):
            [path] = list((tmp_path / "challenges").glob("*.json"))
            path.write_text("[]")
            return await super().run(request, **kwargs)

    judge = FakeAgent([])
    with pytest.raises(ValueError, match="commitment has changed"):
        await game(
            FakeAgent([challenge_result()]),
            TamperingSolver([solver_response()]),
            judge,
            output_directory=tmp_path,
            max_rounds=1,
        ).run("maintenance")
    assert judge.requests == []
    assert not (tmp_path / "dataset.json").exists()


async def test_judge_has_no_tools_even_when_model_attempts_retrieval():
    class ToolCallingModel:
        def bind_tools(self, tools):
            pytest.fail("tool-free judge must not bind tools")

        async def ainvoke(self, messages):
            return AIMessage(content="", tool_calls=[{"name": "search_chunks_hybrid", "args": {}, "id": "call-1"}])

    judge = build_judge_loop(ToolCallingModel(), "Judge only.")
    assert judge.tools == {}
    assert judge.components.execution_environment.registered_tools == {}
    assert not judge.components.approval_policy.allow_tool("search_chunks_hybrid", {})
    result = await judge.run("Compare the answer.")
    assert result["status"] == "error"
    assert not any(event["type"] == "tool" for event in result["trace"])


async def test_large_judge_request_uses_bounded_input_without_truncating_answer():
    class Model:
        def __init__(self):
            self.requests = []

        async def ainvoke(self, messages):
            self.requests.append(messages)
            return AIMessage(content=json.dumps(judgment_result()["result"]))

    model = Model()
    judge = build_judge_loop(model, "Judge only.")
    answer = "Context. " * 1500 + solver_response()["answer"]
    result = await game(
        FakeAgent([challenge_result()]),
        FakeAgent([solver_response(answer=answer)]),
        judge,
        max_rounds=1,
        target_samples=1,
    ).run("maintenance")
    assert result.status == "target_reached"
    payload = json.loads(model.requests[0][-1].content)
    assert len(model.requests[0][-1].content) > 10000
    assert payload["retrieval_response"]["answer"] == answer
    assert "PRIVATE_CHUNK_BODY" not in model.requests[0][-1].content


@pytest.mark.parametrize("untrusted_tool", ["list_sections", "unknown_tool"])
def test_challenge_processor_only_accepts_registered_evidence(untrusted_tool):
    processor = ChallengeResultProcessor({"search_chunks_hybrid"})
    state = {}
    output = json.dumps({"chunks": list(challenge_result()["domain_state"]["observed_chunks"].values())})
    processor.process(untrusted_tool, output, state)
    assert not state.get("observed_chunks")
    assert processor.parse_answer(json.dumps(challenge_result()["result"]), state) == "challenge_reference_not_observed"
    processor.process("search_chunks_hybrid", output, state)
    assert isinstance(processor.parse_answer(json.dumps(challenge_result()["result"]), state), dict)
    assert "PRIVATE_CHUNK_BODY" in state["observed_chunks"]["chunk-1"]["text"]


def test_role_parsers_do_not_accept_each_others_outputs():
    challenge = ChallengeResultProcessor({"search"})
    judge = JudgeResultProcessor()
    assert challenge.parse_answer(json.dumps(judgment_result()["result"]), {}) == "invalid_challenge"
    assert challenge.parse_answer("not json", {}) == "invalid_challenge"
    assert judge.parse_answer(json.dumps(challenge_result()["result"]), {}) == "invalid_challenge_judgment"


def test_pre_answer_contract_only_requires_question_answer_and_evidence():
    payload = challenge_result()["result"]
    del payload["reference_answer"]
    with pytest.raises(ValueError):
        QuestionChallenge.model_validate(payload)
    payload = challenge_result()["result"]
    payload["unused_note"] = "ignored"
    assert QuestionChallenge.model_validate(payload).question
