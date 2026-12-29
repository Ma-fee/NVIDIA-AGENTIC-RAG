# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A bounded two-agent game with committed standards and a tool-free Builder judge mode."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from robotics_meta_harness.common import decode_json_object
from robotics_meta_harness.harness.agent_loop import AgentLoop
from robotics_meta_harness.harness.contracts import DefaultToolResultProcessor
from robotics_meta_harness.harness.contracts import HarnessComponents

from ..artifacts import write_dataset
from .artifacts import ChallengeCommit
from .artifacts import canonical_json
from .artifacts import commit_challenge
from .artifacts import write_game_artifact
from .contracts import AdversarialGameResult
from .contracts import ChallengeJudge
from .contracts import ChallengeReport
from .contracts import CurriculumSnapshot
from .contracts import GameTurn
from .contracts import QuestionChallenge
from .contracts import SamplingPlan
from .contracts import SolverProfile
from .contracts import assessment_for_reason
from .curriculum import curriculum_snapshot
from .curriculum import game_usage
from .curriculum import summarize_challenge


def _check_challenge_evidence(challenge: QuestionChallenge, observed: dict[str, Any]) -> str | None:
    if not set(challenge.reference_chunk_ids) <= observed.keys():
        return "challenge_reference_not_observed"
    if any(
        not isinstance(observed[ref], dict)
        or observed[ref].get("kind") not in {"text", "table"}
        or not isinstance(observed[ref].get("text"), str)
        or not observed[ref]["text"].strip()
        for ref in challenge.reference_chunk_ids
    ):
        return "challenge_reference_not_observed"
    return None


class ChallengeResultProcessor(DefaultToolResultProcessor):
    """Collect only explicitly registered text/table evidence, then validate the proposed standard."""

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
        try:
            challenge = QuestionChallenge.model_validate(decode_json_object(content))
        except (TypeError, ValueError):
            return "invalid_challenge"
        error = _check_challenge_evidence(challenge, state.get("observed_chunks", {}))
        return error or challenge.model_dump(mode="json")


class JudgeResultProcessor(DefaultToolResultProcessor):
    """Accept only an accept/reject judgment with a reason."""

    def parse_answer(self, content: Any, state: dict[str, Any]) -> dict[str, Any] | str:
        try:
            return ChallengeJudge.model_validate(decode_json_object(content)).model_dump(mode="json")
        except (TypeError, ValueError):
            return "invalid_challenge_judgment"


def build_challenge_loop(
    model: Any,
    tools: list[Any],
    prompt: str,
    *,
    evidence_tool_names: set[str],
    max_tool_calls: int = 16,
    max_model_calls: int = 12,
    timeout_seconds: float = 120,
    max_input_chars: int = 64000,
) -> AgentLoop:
    base = HarnessComponents.defaults(model=model, prompt=prompt, tools=tools)
    return AgentLoop(
        model,
        tools,
        prompt,
        components=replace(base, tool_result_processor=ChallengeResultProcessor(evidence_tool_names)),
        max_tool_calls=max_tool_calls,
        max_model_calls=max_model_calls,
        timeout_seconds=timeout_seconds,
        max_input_chars=max_input_chars,
    )


def build_judge_loop(
    model: Any,
    prompt: str,
    *,
    max_model_calls: int = 1,
    timeout_seconds: float = 60,
    max_input_chars: int = 128000,
) -> AgentLoop:
    # Separate invocation mode of the SAME Builder. No retrieval, filesystem, delegation or shell tools.
    base = HarnessComponents.defaults(model=model, prompt=prompt, tools=[])
    return AgentLoop(
        model,
        [],
        prompt,
        components=replace(base, tool_result_processor=JudgeResultProcessor()),
        max_tool_calls=0,
        max_model_calls=max_model_calls,
        timeout_seconds=timeout_seconds,
        max_input_chars=max_input_chars,
    )


def _response_error(challenge: QuestionChallenge, response: dict[str, Any]) -> str | None:
    termination = response.get("termination_reason")
    if termination == "invalid_answer":
        return "answer_contract_error"
    if termination == "unobserved_citation":
        return "unobserved_citation"
    if response.get("status") == "error" or termination in {
        "timeout",
        "tool_error",
        "model_error",
        "runtime_error",
        "tool_budget_exceeded",
        "model_budget_exceeded",
        "invalid_tool_result",
        "invalid_tool_call",
        "tool_denied",
    }:
        return "solver_execution_error"
    status = response.get("status")
    answer = response.get("answer")
    citations = response.get("citations")
    observed = response.get("observed_chunk_ids")
    if (
        response.get("termination_reason") != "submitted"
        or status not in {"answered", "insufficient_evidence"}
        or not isinstance(answer, str)
        or not isinstance(citations, list)
        or any(not isinstance(item, str) for item in citations)
        or not isinstance(observed, list)
        or any(not isinstance(item, str) for item in observed)
    ):
        return "answer_contract_error"
    cited, observed = set(citations), set(observed)
    if not cited <= observed:
        return "unobserved_citation"
    if status != "answered":
        return "not_answered"
    if not set(challenge.reference_chunk_ids) & observed:
        return "reference_not_observed"
    if not set(challenge.reference_chunk_ids) & cited:
        return "reference_not_cited"
    return None


def _ids(response: dict[str, Any], name: str) -> list[str]:
    value = response.get(name)
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _count(response: dict[str, Any], name: str) -> int:
    value = response.get(name, 0)
    return value if type(value) is int and value >= 0 else 0


async def _invoke_loop(agent: Any, request: str) -> dict[str, Any]:
    try:
        result = await agent.run(request)
    except Exception:
        # Never serialize provider exceptions: their messages may contain private requests or secrets.
        return {"status": "error", "termination_reason": "runtime_error"}
    return result if isinstance(result, dict) else {"status": "error", "termination_reason": "runtime_error"}


class AdversarialQAGame:
    """Pinned Solver versus Builder, with complete repeated-attempt denominators and bounded feedback.

    No training, publication, evaluation-split changes or Meta Harness orchestration permissions.
    Repeated invocations have isolated graph state, not a claim of statistically independent sampling.
    """

    def __init__(
        self,
        qa_builder: AgentLoop,
        retrieval_qa: Any,
        *,
        judge: AgentLoop,
        solver_profile: SolverProfile,
        output_directory: str | Path | None = None,
        max_rounds: int = 10,
        target_samples: int = 5,
        max_follow_ups: int = 2,
        judge_retries: int = 1,
        solver_attempts: int = 1,
        challenge_max_tool_calls: int = 16,
        challenge_max_model_calls: int = 12,
        judge_max_model_calls: int = 1,
        curriculum_enabled: bool = True,
        curriculum_recent_challenges: int = 4,
        curriculum_max_groups: int = 8,
    ):
        if not 1 <= max_rounds <= 100 or not 1 <= target_samples <= 1000:
            raise ValueError("game round and sample limits are invalid")
        if not 0 <= max_follow_ups <= 20 or not 0 <= judge_retries <= 2:
            raise ValueError("game follow-up and judgment retry limits are invalid")
        if not 1 <= challenge_max_tool_calls <= 50 or not 1 <= challenge_max_model_calls <= 100:
            raise ValueError("game challenge budgets are invalid")
        if not 1 <= judge_max_model_calls <= 4:
            raise ValueError("game judge budget is invalid")
        if not 0 <= curriculum_recent_challenges <= 8 or not 1 <= curriculum_max_groups <= 16:
            raise ValueError("game curriculum context limits are invalid")
        self.sampling_plan = SamplingPlan(solver_attempts=solver_attempts, judge_protocol_retries=judge_retries)
        if getattr(retrieval_qa, "checkpointer", None) is not None:
            raise ValueError("game Solver checkpoints must be disabled")
        self.challenge_max_tool_calls = challenge_max_tool_calls
        self.challenge_max_model_calls = challenge_max_model_calls
        self.judge_max_model_calls = judge_max_model_calls
        self.curriculum_enabled = curriculum_enabled
        self.curriculum_recent_challenges = curriculum_recent_challenges
        self.curriculum_max_groups = curriculum_max_groups
        self.qa_builder = qa_builder
        self.retrieval_qa = retrieval_qa
        self.judge = judge
        self.solver_profile = solver_profile.model_copy(deep=True)
        self.output_directory = Path(output_directory).expanduser() if output_directory is not None else None
        self.max_rounds = max_rounds
        self.target_samples = target_samples
        self.max_follow_ups = max_follow_ups
        self.judge_retries = judge_retries

    async def run(self, topic: str) -> AdversarialGameResult:
        turns: list[GameTurn] = []
        reports: list[ChallengeReport] = []
        questions: dict[str, str] = {}
        seen_questions: set[str] = set()
        accepted: list[dict[str, Any]] = []
        rejected_attempts: list[str] = []
        rejected_questions: list[dict[str, Any]] = []
        follow_up = None
        follow_ups = 0
        builder_model_calls, builder_tool_calls = 0, 0
        curriculum = self._curriculum(reports, questions)
        if self.output_directory is not None:
            write_game_artifact(
                self.output_directory / "game.json",
                canonical_json(
                    {
                        "schema_version": 3,
                        "status": "pending_review",
                        "solver": self.solver_profile.model_dump(mode="json"),
                        "sampling_plan": self.sampling_plan.model_dump(mode="json"),
                        "curriculum": {
                            "enabled": self.curriculum_enabled,
                            "recent_challenges": self.curriculum_recent_challenges,
                            "max_groups": self.curriculum_max_groups,
                        },
                        "resource_limits": {
                            "solver_attempts": self.max_rounds * self.sampling_plan.solver_attempts,
                            "builder_challenge_model_calls": self.max_rounds * self.challenge_max_model_calls,
                            "builder_challenge_tool_calls": self.max_rounds * self.challenge_max_tool_calls,
                            "solver_model_calls": self.max_rounds
                            * self.sampling_plan.solver_attempts
                            * self.solver_profile.max_model_calls,
                            "solver_tool_calls": self.max_rounds
                            * self.sampling_plan.solver_attempts
                            * self.solver_profile.max_tool_calls,
                            "judge_model_calls": self.max_rounds
                            * self.sampling_plan.solver_attempts
                            * (self.judge_retries + 1)
                            * self.judge_max_model_calls,
                            "judge_tool_calls": 0,
                        },
                        "limits": {
                            "max_rounds": self.max_rounds,
                            "target_samples": self.target_samples,
                            "max_follow_ups": self.max_follow_ups,
                            "judge_retries": self.judge_retries,
                        },
                    }
                ),
                require_empty_directory=True,
            )
        for turn_id in range(1, self.max_rounds + 1):
            challenge_result = await _invoke_loop(
                self.qa_builder, self._challenge_request(topic, follow_up, curriculum)
            )
            builder_model_calls += _count(challenge_result, "model_calls")
            builder_tool_calls += _count(challenge_result, "total_tool_calls")
            parent = follow_up["challenge_id"] if follow_up is not None else None
            follow_up = None
            challenge = self._parse_challenge(challenge_result)
            if challenge is None:
                rejected_attempts.append(
                    f"round {turn_id}: challenge {challenge_result.get('termination_reason', 'invalid_output')}"
                )
                continue
            question_key = " ".join(challenge.question.split()).casefold()
            if question_key in seen_questions:
                rejected_attempts.append(f"round {turn_id}: duplicate_challenge")
                continue
            seen_questions.add(question_key)
            observed = challenge_result["domain_state"]["observed_chunks"]
            commit = commit_challenge(
                challenge,
                self.solver_profile,
                turn_id=turn_id,
                parent_challenge_id=parent,
                directory=self.output_directory,
                observed_chunks=observed,
                sampling_plan=self.sampling_plan,
            )
            attempts = []
            # No early success stop, attempt-specific hints, shared sessions or adaptive budget changes.
            for number in range(1, self.sampling_plan.solver_attempts + 1):
                attempt_id = f"{commit.challenge_id}-attempt-{number}"
                self._save(
                    f"attempts/started/{attempt_id}.json",
                    {
                        "schema_version": 3,
                        "challenge_id": commit.challenge_id,
                        "challenge_sha256": commit.sha256,
                        "attempt_id": attempt_id,
                        "attempt_number": number,
                        "sampling_plan": self.sampling_plan.model_dump(mode="json"),
                    },
                )
                turn = await self._solve_attempt(commit, turn_id=turn_id, number=number)
                attempts.append(turn)
                turns.append(turn)
                self._save(
                    f"attempts/{turn.attempt_id}.json",
                    {
                        "schema_version": 3,
                        "solver": self.solver_profile.model_dump(mode="json"),
                        "sampling_plan": self.sampling_plan.model_dump(mode="json"),
                        "attempt": turn.model_dump(mode="json"),
                    },
                )
                if turn.assessment == "judge_fault":
                    rejected_attempts.append(
                        f"round {turn_id}: judgment {turn.judge_termination_reason} attempts={turn.judge_attempts}"
                    )
            report = summarize_challenge(commit, attempts, self.sampling_plan)
            reports.append(report)
            questions[commit.challenge_id] = commit.challenge.question
            self._save(f"challenge_reports/{commit.challenge_id}.json", report.model_dump(mode="json"))
            # The next Builder challenge sees only bounded, whole-question feedback, never Solver answers.
            curriculum = self._curriculum(reports, questions)
            self._save(f"curriculum/after-round-{turn_id:03d}.json", curriculum.model_dump(mode="json"))
            if report.supporting_attempt_id is not None:
                supporting = next(item for item in attempts if item.attempt_id == report.supporting_attempt_id)
                accepted.append(self._accepted_sample(commit, report, supporting, qid=f"qa-{len(accepted) + 1:06d}"))
            failures = [item for item in attempts if item.rejection_reason is not None]
            if failures:
                reason = (
                    "mixed_attempt_results"
                    if report.successes
                    else next(iter(report.rejection_counts))
                    if len(report.rejection_counts) == 1
                    else "mixed_attempt_failures"
                )
                rejected_questions.append(self._rejected_question(commit, report, failures, reason=reason))
                first = failures[0]
                wants_follow_up = report.bucket != "operational_fault" and (
                    not first.judge.accepted if first.judge is not None else True
                )
                if wants_follow_up and follow_ups < self.max_follow_ups and turn_id < self.max_rounds:
                    follow_ups += 1
                    follow_up = {
                        "challenge_id": commit.challenge_id,
                        "question": commit.challenge.question,
                        "reason": reason,
                        "judge_feedback": first.judge.reason if first.judge is not None else reason,
                    }
            if len(accepted) >= self.target_samples:
                break
        result = AdversarialGameResult(
            status="target_reached" if len(accepted) >= self.target_samples else "review_incomplete",
            solver=self.solver_profile,
            sampling_plan=self.sampling_plan,
            target_samples=self.target_samples,
            max_rounds=self.max_rounds,
            turns=turns,
            challenge_reports=reports,
            usage=game_usage(
                reports, turns, builder_model_calls=builder_model_calls, builder_tool_calls=builder_tool_calls
            ),
            curriculum=curriculum,
            accepted_samples=accepted,
            rejected_attempts=rejected_attempts,
            rejected_questions=rejected_questions,
            rounds=turn_id,
        )
        self._save("game_result.json", result.model_dump(mode="json"))
        self._save("curriculum.json", curriculum.model_dump(mode="json"))
        if self.output_directory is not None:
            write_dataset(self.output_directory, accepted, rejected_questions, game_artifacts=True)
        return result

    def _save(self, relative_path: str, value: dict[str, Any]) -> None:
        if self.output_directory is not None:
            write_game_artifact(self.output_directory / relative_path, canonical_json(value))

    def _curriculum(self, reports: list[ChallengeReport], questions: dict[str, str]) -> CurriculumSnapshot:
        return curriculum_snapshot(
            reports,
            questions,
            plan=self.sampling_plan,
            enabled=self.curriculum_enabled,
            recent_limit=self.curriculum_recent_challenges,
            group_limit=self.curriculum_max_groups,
        )

    async def _solve_attempt(self, commit: ChallengeCommit, *, turn_id: int, number: int) -> GameTurn:
        challenge = commit.challenge
        response = await _invoke_loop(self.retrieval_qa, challenge.question)
        commit.verify()
        reason = _response_error(challenge, response)
        judge, invocations, termination, model_calls, tool_calls = None, 0, None, 0, 0
        if reason is None:
            judge, invocations, termination, model_calls, tool_calls = await self._judge(commit, response)
            reason = "invalid_judgment" if judge is None else None if judge.accepted else "judge_rejected"
        commit.verify()
        return GameTurn(
            turn_id=turn_id,
            attempt_id=f"{commit.challenge_id}-attempt-{number}",
            attempt_number=number,
            assessment=assessment_for_reason(reason),
            challenge_id=commit.challenge_id,
            challenge_sha256=commit.sha256,
            retrieval_status=str(response.get("status", "error")),
            termination_reason=response.get("termination_reason"),
            answer=response.get("answer") if isinstance(response.get("answer"), str) else "",
            citations=_ids(response, "citations"),
            observed_chunk_ids=_ids(response, "observed_chunk_ids"),
            retrieval_calls=_count(response, "retrieval_calls"),
            tool_calls=_count(response, "tool_calls"),
            model_calls=_count(response, "model_calls"),
            judge=judge,
            judge_attempts=invocations,
            judge_termination_reason=termination,
            judge_model_calls=model_calls,
            judge_tool_calls=tool_calls,
            rejection_reason=reason,
        )

    @staticmethod
    def _accepted_sample(
        commit: ChallengeCommit, report: ChallengeReport, supporting: GameTurn, *, qid: str
    ) -> dict[str, Any]:
        challenge = commit.challenge
        return {
            "qid": qid,
            "challenge_id": commit.challenge_id,
            "challenge_sha256": commit.sha256,
            "question": challenge.question,
            "answer": challenge.reference_answer,
            "solver_answer": supporting.answer,
            "supporting_attempt_id": supporting.attempt_id,
            "planned_attempts": report.planned_attempts,
            "successful_attempts": report.successes,
            "difficulty_bucket": report.bucket,
            "evidence_chunk_ids": sorted(
                set(challenge.reference_chunk_ids) & set(supporting.observed_chunk_ids) & set(supporting.citations)
            ),
        }

    @staticmethod
    def _rejected_question(
        commit: ChallengeCommit, report: ChallengeReport, failures: list[GameTurn], *, reason: str
    ) -> dict[str, Any]:
        challenge = commit.challenge
        return {
            "round": report.turn_id,
            "challenge_id": commit.challenge_id,
            "challenge_sha256": commit.sha256,
            "question": challenge.question,
            "reference_answer": challenge.reference_answer,
            "reference_chunk_ids": challenge.reference_chunk_ids,
            "reason": reason,
            "difficulty_bucket": report.bucket,
            "planned_attempts": report.planned_attempts,
            "scored_attempts": report.scored_attempts,
            "successful_attempts": report.successes,
            "failed_attempt_ids": [item.attempt_id for item in failures],
            "rejection_counts": report.rejection_counts,
            "termination_reason": failures[0].termination_reason,
            "judge_termination_reason": failures[0].judge_termination_reason,
        }

    async def _judge(
        self, commit: ChallengeCommit, response: dict[str, Any]
    ) -> tuple[ChallengeJudge | None, int, str, int, int]:
        termination = "invalid_challenge_judgment"
        model_calls, tool_calls = 0, 0
        for attempt in range(self.judge_retries + 1):
            result = await _invoke_loop(self.judge, self._judge_request(commit, response, retry=attempt > 0))
            model_calls += _count(result, "model_calls")
            tool_calls += _count(result, "total_tool_calls")
            try:
                judge = ChallengeJudge.model_validate(result.get("result"))
            except (TypeError, ValueError):
                judge = None
            if result.get("status") == "completed":
                if judge is not None:
                    return judge, attempt + 1, "submitted", model_calls, tool_calls
                termination = "invalid_challenge_judgment"
            else:
                termination = result.get("termination_reason") or "invalid_challenge_judgment"
                if termination != "invalid_challenge_judgment":
                    # Provider/tool/runtime failures are not reasons to spend a protocol-repair retry.
                    break
        return None, attempt + 1, termination, model_calls, tool_calls

    @staticmethod
    def _challenge_request(topic: str, follow_up: dict[str, str] | None, curriculum: CurriculumSnapshot) -> str:
        return json.dumps(
            {
                "mode": "challenge",
                "topic": topic,
                "follow_up": follow_up,
                "curriculum": curriculum.model_dump(mode="json") if curriculum.enabled else None,
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _judge_request(commit: ChallengeCommit, response: dict[str, Any], *, retry: bool) -> str:
        challenge = commit.challenge
        relevant = set(challenge.reference_chunk_ids) | set(response["citations"])
        return json.dumps(
            {
                "mode": "judge",
                "challenge": challenge.model_dump(mode="json"),
                "retrieval_response": {
                    "status": response["status"],
                    "answer": response["answer"],  # Never truncate an answer to make it appear correct.
                    "citations": response["citations"],
                    "observed_chunk_ids": sorted(relevant & set(response["observed_chunk_ids"])),
                },
                "protocol_repair": retry,
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _parse_challenge(result: dict[str, Any]) -> QuestionChallenge | None:
        if result.get("status") != "completed":
            return None
        try:
            challenge = QuestionChallenge.model_validate(result.get("result"))
            domain = result.get("domain_state", {})
            observed = domain.get("observed_chunks", {}) if isinstance(domain, dict) else None
            if not isinstance(observed, dict) or _check_challenge_evidence(challenge, observed):
                return None
            return challenge
        except (KeyError, TypeError, ValueError):
            return None


__all__ = [
    "AdversarialGameResult",
    "AdversarialQAGame",
    "ChallengeJudge",
    "ChallengeResultProcessor",
    "GameTurn",
    "JudgeResultProcessor",
    "QuestionChallenge",
    "build_challenge_loop",
    "build_judge_loop",
]
