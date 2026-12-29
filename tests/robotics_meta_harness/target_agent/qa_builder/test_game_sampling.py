# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Repeated solves retain every denominator and feed only completed-question summaries to Builder."""

import asyncio
import json
import stat

import pytest

from robotics_meta_harness.target_agent.qa_builder.adversarial.artifacts import ChallengeCommit
from robotics_meta_harness.target_agent.qa_builder.adversarial.contracts import AdversarialGameResult
from robotics_meta_harness.target_agent.qa_builder.adversarial.contracts import GameTurn
from robotics_meta_harness.target_agent.qa_builder.adversarial.contracts import SamplingPlan
from robotics_meta_harness.target_agent.qa_builder.adversarial.curriculum import summarize_challenge

from .test_game import FakeAgent
from .test_game import challenge_result
from .test_game import game
from .test_game import judgment_result
from .test_game import solver_response


def passing_judgment():
    return {**judgment_result(), "model_calls": 1, "total_tool_calls": 0}


def read_commit(directory):
    [path] = list((directory / "challenges").glob("*.json"))
    packet = json.loads(path.read_text())
    return ChallengeCommit(packet["challenge_id"], packet["sha256"], path.read_text(), path)


@pytest.mark.parametrize("count", [1, 3, 5])
async def test_all_planned_attempts_finish_before_target_stop_and_artifacts_are_incremental(tmp_path, count):
    class InspectingSolver(FakeAgent):
        async def run(self, request, **kwargs):
            commit = read_commit(tmp_path)
            assert json.loads(commit.content)["payload"]["sampling_plan"]["solver_attempts"] == count
            assert len(list((tmp_path / "attempts").glob("*.json"))) == len(self.requests)
            assert not (tmp_path / "challenge_reports").exists()
            assert not (tmp_path / "curriculum").exists()
            return await super().run(request, **kwargs)

    qa = InspectingSolver([solver_response()] * count)
    judge = FakeAgent([passing_judgment()] * count)
    result = await game(
        FakeAgent([challenge_result()]),
        qa,
        judge,
        output_directory=tmp_path,
        max_rounds=1,
        target_samples=1,
        solver_attempts=count,
        challenge_max_tool_calls=7,
        challenge_max_model_calls=9,
        judge_max_model_calls=2,
    ).run("maintenance")
    assert result.status == "target_reached"
    assert len(result.accepted_samples) == 1  # Never count n solves as n generated questions.
    assert len(result.turns) == len(qa.requests) == len(judge.requests) == count
    assert qa.requests == [(challenge_result()["result"]["question"], None)] * count
    [report] = result.challenge_reports
    assert report.planned_attempts == report.completed_attempts == report.scored_attempts == report.successes == count
    assert report.bucket == ("mastered" if count > 1 else "single_attempt")
    assert report.difficulty_reward == 0
    assert report.acceptance_rate_over_planned == 1
    assert len(set(report.attempt_ids)) == count
    assert report.supporting_attempt_id == result.turns[0].attempt_id
    assert result.usage.judge_model_calls == result.usage.judge_invocations == count
    limits = json.loads((tmp_path / "game.json").read_text())["resource_limits"]
    assert limits["solver_model_calls"] == count * 8
    assert limits["builder_challenge_model_calls"] == 9
    assert limits["judge_model_calls"] == count * 4
    assert limits["judge_tool_calls"] == 0
    assert (tmp_path / "qrels.txt").read_text() == "qa-000001 Q0 chunk-1 1\n"
    assert AdversarialGameResult.model_validate_json((tmp_path / "game_result.json").read_text()) == result
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
            assert "PRIVATE_CHUNK_BODY" not in path.read_text()


async def test_frontier_retains_failed_attempts_without_relabeling_solver_answer_as_gold(tmp_path):
    qa = FakeAgent(
        [
            solver_response(),
            solver_response(citations=["chunk-2"]),
            solver_response(citations=["chunk-2"]),
        ]
    )
    result = await game(
        FakeAgent([challenge_result()]),
        qa,
        FakeAgent([passing_judgment()]),
        output_directory=tmp_path,
        max_rounds=1,
        target_samples=1,
        solver_attempts=3,
    ).run("maintenance")
    [report] = result.challenge_reports
    assert (report.planned_attempts, report.scored_attempts, report.successes, report.failures) == (3, 3, 1, 2)
    assert report.bucket == "frontier" and report.difficulty_reward == 1
    assert report.acceptance_rate_over_planned == pytest.approx(1 / 3)
    assert result.accepted_samples[0]["answer"] == challenge_result()["result"]["reference_answer"]
    [failed] = json.loads((tmp_path / "rejected_questions.json").read_text())
    assert failed["reason"] == "mixed_attempt_results"
    assert failed["successful_attempts"] == 1 and failed["planned_attempts"] == 3
    assert failed["failed_attempt_ids"] == [item.attempt_id for item in result.turns[1:]]
    assert failed["reference_chunk_ids"] == ["chunk-1"]
    assert result.curriculum.recent[0].rejection_counts == {"reference_not_cited": 2}


async def test_all_failed_questions_are_unresolved_not_rewarded_or_exported_as_positive_qrels(tmp_path):
    result = await game(
        FakeAgent([challenge_result()]),
        FakeAgent([solver_response(citations=["chunk-2"], observed_chunk_ids=["chunk-1", "chunk-2", "extra"])] * 3),
        FakeAgent([]),
        output_directory=tmp_path,
        max_rounds=1,
        solver_attempts=3,
    ).run("maintenance")
    [report] = result.challenge_reports
    assert report.bucket == "unresolved" and report.difficulty_reward == 0
    assert report.planned_attempts == report.scored_attempts == report.failures == 3
    assert report.successes == 0 and report.supporting_attempt_id is None
    assert not result.accepted_samples and not (tmp_path / "qrels.txt").read_text()
    [failed] = result.rejected_questions
    assert failed["reference_answer"] == challenge_result()["result"]["reference_answer"]
    assert len(failed["failed_attempt_ids"]) == 3


async def test_solver_and_judge_faults_quarantine_question_without_shrinking_denominator(tmp_path):
    challenge = {**challenge_result(), "model_calls": 4, "total_tool_calls": 3}
    responses = [
        solver_response(),
        solver_response(citations=["chunk-2"]),
        solver_response(status="error", termination_reason="tool_budget_exceeded", model_calls=8, tool_calls=5),
        solver_response(),
        solver_response(citations=["chunk-2"]),
    ]
    judge = FakeAgent([passing_judgment(), {"status": "error", "termination_reason": "model_error", "model_calls": 2}])
    result = await game(
        FakeAgent([challenge]),
        FakeAgent(responses),
        judge,
        output_directory=tmp_path,
        max_rounds=1,
        solver_attempts=5,
    ).run("maintenance")
    [report] = result.challenge_reports
    assert (report.planned_attempts, report.completed_attempts, report.scored_attempts, report.successes) == (
        5,
        5,
        3,
        1,
    )
    assert report.solver_faults == report.judge_faults == 1
    assert report.bucket == "operational_fault" and report.difficulty_reward == 0
    assert report.acceptance_rate_over_planned == 0.2  # Never present 1/3 as difficulty after dropping faults.
    assert report.supporting_attempt_id is None and not result.accepted_samples
    assert [turn.assessment for turn in result.turns] == ["passed", "failed", "solver_fault", "judge_fault", "failed"]
    assert result.usage.builder_model_calls == 4 and result.usage.builder_tool_calls == 3
    assert result.usage.solver_model_calls == sum(item["model_calls"] for item in responses)
    assert result.usage.solver_tool_calls == sum(item["tool_calls"] for item in responses)
    assert result.usage.judge_model_calls == 3 and result.usage.judge_invocations == 2
    assert not (tmp_path / "qrels.txt").read_text()


async def test_judge_protocol_repair_is_counted_without_becoming_an_extra_solver_attempt():
    invalid = {"status": "error", "termination_reason": "invalid_challenge_judgment", "model_calls": 1}
    qa = FakeAgent([solver_response()] * 3)
    judge = FakeAgent([invalid, passing_judgment(), passing_judgment(), passing_judgment()])
    result = await game(
        FakeAgent([challenge_result()]),
        qa,
        judge,
        max_rounds=1,
        solver_attempts=3,
        target_samples=1,
    ).run("maintenance")
    assert len(qa.requests) == 3 and len(judge.requests) == 4
    assert result.usage.planned_solver_attempts == result.usage.scored_solver_attempts == 3
    assert result.usage.judge_invocations == result.usage.judge_model_calls == 4
    assert [item.judge_attempts for item in result.turns] == [2, 1, 1]
    assert result.challenge_reports[0].bucket == "mastered"
    assert all(request["challenge"] == judge.requests[0][0]["challenge"] for request, _ in judge.requests)
    assert all("challenge_sha256" not in request for request, _ in judge.requests)


async def test_unhandled_runner_exception_is_private_fault_not_a_reason_to_stop_or_drop_attempts(tmp_path):
    class FailingOnceSolver(FakeAgent):
        async def run(self, request, **kwargs):
            if not self.requests:
                self.requests.append((request, None))
                raise RuntimeError("PRIVATE_EXCEPTION_WITH_SECRET_AND_REQUEST")
            return await super().run(request, **kwargs)

    qa = FailingOnceSolver([solver_response(), solver_response(citations=["chunk-2"])])
    result = await game(
        FakeAgent([challenge_result()]),
        qa,
        FakeAgent([passing_judgment()]),
        output_directory=tmp_path,
        max_rounds=1,
        solver_attempts=3,
    ).run("maintenance")
    assert len(qa.requests) == 3
    assert result.turns[0].termination_reason == "runtime_error"
    assert result.challenge_reports[0].bucket == "operational_fault"
    assert "PRIVATE_EXCEPTION_WITH_SECRET_AND_REQUEST" not in result.model_dump_json()
    assert not result.accepted_samples


async def test_cancelled_run_keeps_committed_n_and_completed_attempts_but_exports_no_partial_success(tmp_path):
    class InterruptedSolver(FakeAgent):
        async def run(self, request, **kwargs):
            if self.requests:
                raise asyncio.CancelledError
            return await super().run(request, **kwargs)

    with pytest.raises(asyncio.CancelledError):
        await game(
            FakeAgent([challenge_result()]),
            InterruptedSolver([solver_response()]),
            FakeAgent([passing_judgment()]),
            output_directory=tmp_path,
            max_rounds=1,
            target_samples=1,
            solver_attempts=3,
        ).run("maintenance")
    assert not (tmp_path / "dataset.json").exists() and not (tmp_path / "game_result.json").exists()
    started = sorted((tmp_path / "attempts" / "started").glob("*.json"))
    completed = sorted((tmp_path / "attempts").glob("challenge-*-attempt-*.json"))
    assert len(started) == 2 and len(completed) == 1
    assert all(json.loads(path.read_text())["sampling_plan"]["solver_attempts"] == 3 for path in started)
    attempt = GameTurn.model_validate(json.loads(completed[0].read_text())["attempt"])
    commit = read_commit(tmp_path)
    report = summarize_challenge(commit, [attempt], SamplingPlan(solver_attempts=3))
    assert report.bucket == "incomplete" and report.difficulty_reward == 0
    assert report.planned_attempts == 3 and report.completed_attempts == report.scored_attempts == 1
    assert report.acceptance_rate_over_planned == pytest.approx(1 / 3)
    assert report.supporting_attempt_id is None
    with pytest.raises(ValueError, match="sampling plan does not match"):
        summarize_challenge(commit, [attempt], SamplingPlan(solver_attempts=1))
    with pytest.raises(FileExistsError):
        await game(FakeAgent([]), FakeAgent([]), FakeAgent([]), output_directory=tmp_path).run("maintenance")


async def test_curriculum_is_bounded_persistent_game_local_and_only_sent_to_builder(tmp_path):
    challenges = []
    for index in range(5):
        challenge = challenge_result()
        challenge["result"]["question"] = f"What maintenance interval applies in scenario {index + 1}?"
        challenge["result"]["difficulty_group"] = f"group-{index + 1}"
        challenges.append(challenge)
    builder, qa, judge = (
        FakeAgent(challenges),
        FakeAgent([solver_response()] * 15),
        FakeAgent([passing_judgment()] * 15),
    )
    result = await game(
        builder,
        qa,
        judge,
        output_directory=tmp_path,
        max_rounds=5,
        target_samples=5,
        solver_attempts=3,
        curriculum_recent_challenges=2,
        curriculum_max_groups=2,
        challenge_max_model_calls=12,
        challenge_max_tool_calls=16,
    ).run("maintenance")
    assert result.status == "target_reached" and result.usage.completed_solver_attempts == 15
    for index, (request, _) in enumerate(builder.requests):
        feedback = request["curriculum"]
        assert feedback["completed_challenges"] == index
        assert len(feedback["recent"]) == len(feedback["groups"]) == min(index, 2)
        text = json.dumps(feedback)
        assert "PRIVATE_CHUNK_BODY" not in text
        assert "reference_answer" not in text and "reference_chunk_ids" not in text
        assert solver_response()["answer"] not in text
        if index:
            assert feedback["recent"][-1]["question"] == challenges[index - 1]["result"]["question"]
    assert result.curriculum.omitted_groups == result.curriculum.omitted_recent == 3
    assert result.curriculum.bucket_counts == {"mastered": 5}
    assert [group.planned_attempts for group in result.curriculum.groups] == [3, 3]
    assert len(list((tmp_path / "curriculum").glob("*.json"))) == 5
    assert json.loads((tmp_path / "curriculum.json").read_text()) == result.curriculum.model_dump(mode="json")
    assert all("curriculum" not in request and "follow_up" not in request for request, _ in judge.requests)
    assert qa.requests == [(item["result"]["question"], None) for item in challenges for _ in range(3)]


async def test_disabled_curriculum_does_not_inject_context_or_change_attempt_count():
    builder = FakeAgent([challenge_result()])
    result = await game(
        builder,
        FakeAgent([solver_response()] * 3),
        FakeAgent([passing_judgment()] * 3),
        max_rounds=1,
        target_samples=1,
        solver_attempts=3,
        curriculum_enabled=False,
        challenge_max_model_calls=12,
        challenge_max_tool_calls=16,
    ).run("maintenance")
    assert builder.requests[0][0]["curriculum"] is None
    assert result.curriculum.enabled is False and result.curriculum.recent == result.curriculum.groups == []
    assert result.usage.completed_solver_attempts == 3


async def test_challenge_failure_logs_only_termination_reason(tmp_path):
    bad = {
        "status": "error",
        "termination_reason": "tool_error",
        "result": {},
        "trace": [
            {
                "type": "tool",
                "name": "search_chunks_hybrid",
                "status": "error",
                "args": {"query": "PRIVATE_QUERY"},
                "output": "PRIVATE_CHUNK_BODY",
            },
            {"type": "model", "content": "PRIVATE_MODEL_OUTPUT"},
            {"type": "model_error", "error_type": "ProviderError", "message": "PRIVATE_SECRET"},
        ],
    }
    result = await game(FakeAgent([bad]), FakeAgent([]), FakeAgent([]), max_rounds=1, output_directory=tmp_path).run(
        "maintenance"
    )
    assert result.rejected_attempts == ["round 1: challenge tool_error"]
    assert "PRIVATE_QUERY" not in json.dumps(result.model_dump() if hasattr(result, "model_dump") else result)


async def test_normalized_duplicate_question_cannot_inflate_dataset_or_trigger_more_solver_calls():
    duplicate = challenge_result()
    duplicate["result"]["question"] = "  WHAT IS   THE MAINTENANCE INTERVAL?  "
    qa = FakeAgent([solver_response()] * 3)
    result = await game(
        FakeAgent([challenge_result(), duplicate]),
        qa,
        FakeAgent([passing_judgment()] * 3),
        max_rounds=2,
        target_samples=2,
        solver_attempts=3,
    ).run("maintenance")
    assert result.status == "review_incomplete" and len(result.accepted_samples) == 1
    assert len(qa.requests) == 3 and len(result.challenge_reports) == 1
    assert result.rejected_attempts == ["round 2: duplicate_challenge"]


async def test_qrels_use_first_passing_attempt_not_union_or_majority_evidence(tmp_path):
    challenge = challenge_result()
    challenge["result"]["reference_chunk_ids"].append("chunk-2")
    challenge["domain_state"]["observed_chunks"]["chunk-2"] = {
        "id": "chunk-2",
        "kind": "table",
        "text": "Every 12 months under normal operating conditions.",
    }
    responses = [
        solver_response(citations=[ref], observed_chunk_ids=[ref]) for ref in ["chunk-1", "chunk-2", "chunk-2"]
    ]
    result = await game(
        FakeAgent([challenge]),
        FakeAgent(responses),
        FakeAgent([passing_judgment()] * 3),
        output_directory=tmp_path,
        max_rounds=1,
        target_samples=1,
        solver_attempts=3,
    ).run("maintenance")
    assert result.challenge_reports[0].successes == 3
    assert result.accepted_samples[0]["evidence_chunk_ids"] == ["chunk-1"]
    assert result.accepted_samples[0]["supporting_attempt_id"] == result.turns[0].attempt_id
    assert (tmp_path / "qrels.txt").read_text() == "qa-000001 Q0 chunk-1 1\n"
