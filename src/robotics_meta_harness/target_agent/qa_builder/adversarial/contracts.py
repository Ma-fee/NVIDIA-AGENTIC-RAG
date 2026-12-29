# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pre-answer standards and private, reviewable two-agent game results."""

from __future__ import annotations

from collections import Counter
from typing import Annotated
from typing import Any
from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import StringConstraints
from pydantic import model_validator

ChunkId = Annotated[str, StringConstraints(min_length=1, max_length=128, strip_whitespace=True)]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
AttemptOutcome = Literal["passed", "failed", "solver_fault", "judge_fault"]
RejectionReason = Literal[
    "solver_execution_error",
    "answer_contract_error",
    "unobserved_citation",
    "not_answered",
    "reference_not_observed",
    "reference_not_cited",
    "judge_rejected",
    "invalid_judgment",
]
DifficultyBucket = Literal["single_attempt", "mastered", "frontier", "unresolved", "operational_fault", "incomplete"]


class GameContract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True, frozen=True)


class QuestionChallenge(GameContract):
    """One frozen question, answer and evidence pointer, declared before any Solver attempt."""

    model_config = ConfigDict(extra="ignore", strict=True, str_strip_whitespace=True, frozen=True)

    question: str = Field(min_length=1, max_length=5000)
    reference_answer: str = Field(min_length=1, max_length=6000)
    reference_chunk_ids: list[ChunkId] = Field(min_length=1, max_length=20)
    difficulty_group: str = Field(default="general", min_length=1, max_length=80)


class ChallengeJudge(GameContract):
    """Advisory accept/reject against the answer standard already committed by the host."""

    model_config = ConfigDict(extra="ignore", strict=True, str_strip_whitespace=True, frozen=True)

    accepted: bool
    reason: str = Field(min_length=1, max_length=2000)


class SolverProfile(GameContract):
    """Safe provenance for the Solver pinned for the entire game, not provider secrets."""

    version_id: str = Field(min_length=1, max_length=100)
    decision_instructions_sha256: Digest
    llm: str = Field(min_length=1, max_length=200)
    tool_group: str = Field(min_length=1, max_length=200)
    max_tool_calls: int = Field(ge=1, le=50)
    max_model_calls: int = Field(ge=1, le=100)
    timeout_seconds: float = Field(gt=0, le=3600)
    request_context_sha256: Digest
    environment_id: str = Field(default="unversioned", min_length=1, max_length=200)


class SamplingPlan(GameContract):
    """Host-approved repeat count; never selected by either agent or an input request."""

    solver_attempts: int = Field(default=1, ge=1, le=5)
    judge_protocol_retries: int = Field(default=1, ge=0, le=2)


def assessment_for_reason(reason: str | None) -> AttemptOutcome:
    if reason is None:
        return "passed"
    if reason == "solver_execution_error":
        return "solver_fault"
    if reason == "invalid_judgment":
        return "judge_fault"
    return "failed"


def difficulty_bucket(planned: int, completed: int, successes: int, faults: int) -> DifficultyBucket:
    if completed < planned:
        return "incomplete"
    if faults:
        return "operational_fault"
    if planned == 1:
        return "single_attempt"
    if successes == planned:
        return "mastered"
    return "frontier" if successes else "unresolved"


class GameTurn(GameContract):
    """One private Solver attempt, not one question; turn_id identifies the challenge round."""

    turn_id: int = Field(ge=1)
    attempt_id: str = Field(pattern=r"^challenge-[0-9a-f]{16}-attempt-[1-5]$")
    attempt_number: int = Field(ge=1, le=5)
    assessment: AttemptOutcome
    challenge_id: str
    challenge_sha256: Digest
    retrieval_status: str
    termination_reason: str | None
    answer: str
    citations: list[str]
    observed_chunk_ids: list[str]
    retrieval_calls: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    model_calls: int = Field(ge=0)
    judge: ChallengeJudge | None
    judge_attempts: int = Field(ge=0)
    judge_termination_reason: str | None
    judge_model_calls: int = Field(ge=0)
    judge_tool_calls: int = Field(ge=0)
    rejection_reason: RejectionReason | None

    @model_validator(mode="after")
    def validate_assessment(self):
        if self.assessment != assessment_for_reason(self.rejection_reason):
            raise ValueError("attempt assessment does not match its rejection reason")
        if self.attempt_id != f"{self.challenge_id}-attempt-{self.attempt_number}":
            raise ValueError("attempt id does not match the challenge and attempt number")
        if self.assessment == "passed":
            if self.judge is None or not self.judge.accepted or self.judge_attempts < 1:
                raise ValueError("a passed attempt requires an accepted completed judgment")
            if self.judge_termination_reason != "submitted":
                raise ValueError("a passed attempt requires a submitted judgment")
        elif self.assessment == "judge_fault":
            if self.judge is not None or self.judge_attempts < 1:
                raise ValueError("a judge fault requires a failed judgment invocation")
        elif self.judge is not None and self.rejection_reason != "judge_rejected":
            raise ValueError("a Solver failure cannot also contain a judgment")
        return self


class ChallengeReport(GameContract):
    """Complete denominators and a diagnostic difficulty score, never a promotion metric."""

    turn_id: int = Field(ge=1, le=100)
    challenge_id: str
    challenge_sha256: Digest
    difficulty_group: str = Field(min_length=1, max_length=80)
    planned_attempts: int = Field(ge=1, le=5)
    completed_attempts: int = Field(ge=0, le=5)
    scored_attempts: int = Field(ge=0, le=5)
    successes: int = Field(ge=0, le=5)
    failures: int = Field(ge=0, le=5)
    solver_faults: int = Field(ge=0, le=5)
    judge_faults: int = Field(ge=0, le=5)
    acceptance_rate_over_planned: float = Field(ge=0, le=1)
    bucket: DifficultyBucket
    difficulty_reward: float = Field(ge=0, le=1)
    attempt_ids: list[str] = Field(max_length=5)
    supporting_attempt_id: str | None
    rejection_counts: dict[str, Annotated[int, Field(ge=1, le=5)]] = Field(default_factory=dict, max_length=20)

    @model_validator(mode="after")
    def validate_denominators(self):
        if not self.scored_attempts == self.successes + self.failures:
            raise ValueError("scored denominator must include every scored success and failure")
        if self.completed_attempts != self.scored_attempts + self.solver_faults + self.judge_faults:
            raise ValueError("completed denominator must include every fault")
        if self.completed_attempts > self.planned_attempts or len(self.attempt_ids) != self.completed_attempts:
            raise ValueError("completed attempt count does not match the sampling plan")
        if len(set(self.attempt_ids)) != len(self.attempt_ids):
            raise ValueError("attempt ids must be unique")
        if sum(self.rejection_counts.values()) != self.completed_attempts - self.successes:
            raise ValueError("rejection counts must include every failed and faulty attempt")
        if self.rejection_counts.get("solver_execution_error", 0) != self.solver_faults:
            raise ValueError("solver fault count does not match its rejection reason")
        if self.rejection_counts.get("invalid_judgment", 0) != self.judge_faults:
            raise ValueError("judge fault count does not match its rejection reason")
        if self.rejection_counts.get("judge_rejected", 0) > self.failures:
            raise ValueError("judge rejections cannot exceed scored answer failures")
        bucket = difficulty_bucket(
            self.planned_attempts, self.completed_attempts, self.successes, self.solver_faults + self.judge_faults
        )
        if self.bucket != bucket:
            raise ValueError("difficulty bucket does not match the full denominators")
        reward = (self.planned_attempts - self.successes) / (self.planned_attempts - 1) if bucket == "frontier" else 0
        if abs(self.difficulty_reward - reward) > 1e-12:
            raise ValueError("faulty, incomplete and single-attempt questions cannot receive difficulty reward")
        if abs(self.acceptance_rate_over_planned - self.successes / self.planned_attempts) > 1e-12:
            raise ValueError("acceptance rate must retain the planned denominator")
        eligible = self.successes > 0 and bucket not in {"operational_fault", "incomplete"}
        if eligible != (self.supporting_attempt_id is not None):
            raise ValueError("only a completed fault-free question can have a supporting attempt")
        if self.supporting_attempt_id is not None and self.supporting_attempt_id not in self.attempt_ids:
            raise ValueError("supporting attempt is not part of this challenge")
        return self


class CurriculumEntry(GameContract):
    challenge_id: str
    question: str = Field(min_length=1, max_length=5000)
    difficulty_group: str = Field(min_length=1, max_length=80)
    bucket: DifficultyBucket
    planned_attempts: int = Field(ge=1, le=5)
    scored_attempts: int = Field(ge=0, le=5)
    successes: int = Field(ge=0, le=5)
    solver_faults: int = Field(ge=0, le=5)
    judge_faults: int = Field(ge=0, le=5)
    difficulty_reward: float = Field(ge=0, le=1)
    rejection_counts: dict[str, int] = Field(default_factory=dict, max_length=20)


class CurriculumGroup(GameContract):
    name: str = Field(min_length=1, max_length=80)
    completed_challenges: int = Field(ge=0)
    planned_attempts: int = Field(ge=0)
    scored_attempts: int = Field(ge=0)
    successes: int = Field(ge=0)
    faults: int = Field(ge=0)
    bucket_counts: dict[str, int] = Field(max_length=6)


class CurriculumSnapshot(GameContract):
    """Bounded feedback derived ONLY from this game's generated challenges, not evaluation splits."""

    schema_version: Literal[2] = 2
    origin: Literal["current_game_generated_challenges"] = "current_game_generated_challenges"
    enabled: bool
    sampling_plan: SamplingPlan
    completed_challenges: int = Field(ge=0, le=100)
    bucket_counts: dict[str, int] = Field(max_length=6)
    recent: list[CurriculumEntry] = Field(max_length=8)
    groups: list[CurriculumGroup] = Field(max_length=16)
    omitted_recent: int = Field(ge=0)
    omitted_groups: int = Field(ge=0)


class GameUsage(GameContract):
    """Reported runtime counters, including protocol retries; not provider billing or a quota increase."""

    planned_solver_attempts: int = Field(ge=0)
    completed_solver_attempts: int = Field(ge=0)
    scored_solver_attempts: int = Field(ge=0)
    solver_successes: int = Field(ge=0)
    solver_faults: int = Field(ge=0)
    judge_faults: int = Field(ge=0)
    builder_model_calls: int = Field(ge=0)
    builder_tool_calls: int = Field(ge=0)
    solver_model_calls: int = Field(ge=0)
    solver_tool_calls: int = Field(ge=0)
    solver_retrieval_calls: int = Field(ge=0)
    judge_invocations: int = Field(ge=0)
    judge_model_calls: int = Field(ge=0)
    judge_tool_calls: int = Field(ge=0)


class AdversarialGameResult(GameContract):
    schema_version: Literal[3] = 3
    status: Literal["target_reached", "review_incomplete"]
    solver: SolverProfile
    sampling_plan: SamplingPlan
    target_samples: int = Field(ge=1, le=1000)
    max_rounds: int = Field(ge=1, le=100)
    turns: list[GameTurn] = Field(max_length=500)
    challenge_reports: list[ChallengeReport] = Field(max_length=100)
    usage: GameUsage
    curriculum: CurriculumSnapshot
    accepted_samples: list[dict[str, Any]]
    rejected_attempts: list[str] = Field(default_factory=list, max_length=500)
    rejected_questions: list[dict[str, Any]] = Field(default_factory=list, max_length=100)
    rounds: int = Field(ge=0, le=100)

    @model_validator(mode="after")
    def validate_result_aggregates(self):
        reports = {item.challenge_id: item for item in self.challenge_reports}
        if len(reports) != len(self.challenge_reports):
            raise ValueError("challenge reports must have unique IDs")
        if any(item.planned_attempts != self.sampling_plan.solver_attempts for item in reports.values()):
            raise ValueError("challenge reports must use the committed game sampling plan")
        grouped: dict[str, list[GameTurn]] = {}
        for turn in self.turns:
            grouped.setdefault(turn.challenge_id, []).append(turn)
        if set(grouped) != set(reports):
            raise ValueError("every completed challenge must have one report and every report needs attempts")
        for challenge_id, attempts in grouped.items():
            report = reports[challenge_id]
            ordered = sorted(attempts, key=lambda item: item.attempt_number)
            if report.attempt_ids != [item.attempt_id for item in ordered]:
                raise ValueError("challenge report attempt IDs do not match the attempt records")
            if report.challenge_sha256 != ordered[0].challenge_sha256 or report.turn_id != ordered[0].turn_id:
                raise ValueError("challenge report lineage does not match its attempts")
            outcomes = Counter(item.assessment for item in ordered)
            if (
                report.successes != outcomes["passed"]
                or report.failures != outcomes["failed"]
                or report.solver_faults != outcomes["solver_fault"]
                or report.judge_faults != outcomes["judge_fault"]
            ):
                raise ValueError("challenge report assessments do not match its attempt records")
            rejection_counts = Counter(item.rejection_reason for item in ordered if item.rejection_reason is not None)
            if report.rejection_counts != dict(rejection_counts):
                raise ValueError("challenge report rejection counts do not match its attempt records")
        if self.usage.planned_solver_attempts != sum(item.planned_attempts for item in reports.values()):
            raise ValueError("game planned attempt count does not match challenge reports")
        if self.usage.completed_solver_attempts != len(self.turns):
            raise ValueError("game completed attempt count does not match attempt records")
        if self.usage.scored_solver_attempts != sum(item.scored_attempts for item in reports.values()):
            raise ValueError("game scored attempt count does not match challenge reports")
        if self.usage.solver_successes != sum(item.successes for item in reports.values()):
            raise ValueError("game success count does not match challenge reports")
        if self.usage.solver_faults != sum(item.solver_faults for item in reports.values()):
            raise ValueError("game Solver fault count does not match challenge reports")
        if self.usage.judge_faults != sum(item.judge_faults for item in reports.values()):
            raise ValueError("game judge fault count does not match challenge reports")
        if self.usage.solver_model_calls != sum(item.model_calls for item in self.turns):
            raise ValueError("game Solver model call count does not match attempts")
        if self.usage.solver_tool_calls != sum(item.tool_calls for item in self.turns):
            raise ValueError("game Solver tool call count does not match attempts")
        if self.usage.solver_retrieval_calls != sum(item.retrieval_calls for item in self.turns):
            raise ValueError("game retrieval call count does not match attempts")
        if self.usage.judge_invocations != sum(item.judge_attempts for item in self.turns):
            raise ValueError("game judge invocation count does not match attempts")
        if self.usage.judge_model_calls != sum(item.judge_model_calls for item in self.turns):
            raise ValueError("game judge model call count does not match attempts")
        if self.usage.judge_tool_calls != sum(item.judge_tool_calls for item in self.turns):
            raise ValueError("game judge tool call count does not match attempts")
        if self.curriculum.sampling_plan != self.sampling_plan:
            raise ValueError("curriculum sampling plan does not match the game")
        if self.curriculum.completed_challenges != len(reports):
            raise ValueError("curriculum challenge count does not match reports")
        if self.curriculum.bucket_counts != dict(Counter(item.bucket for item in reports.values())):
            raise ValueError("curriculum bucket counts do not match reports")
        if len(self.accepted_samples) > len(reports):
            raise ValueError("accepted samples cannot outnumber unique generated challenges")
        accepted_challenges = [item.get("challenge_id") for item in self.accepted_samples]
        if len(set(accepted_challenges)) != len(accepted_challenges) or not set(accepted_challenges) <= set(reports):
            raise ValueError("accepted samples must reference unique generated challenges")
        turn_by_id = {item.attempt_id: item for item in self.turns}
        for sample in self.accepted_samples:
            supporting = turn_by_id.get(sample.get("supporting_attempt_id"))
            if supporting is None or supporting.assessment != "passed":
                raise ValueError("accepted sample requires one of its own passing Solver attempts")
            if supporting.challenge_id != sample["challenge_id"]:
                raise ValueError("accepted sample supporting attempt belongs to another challenge")
        expected_status = "target_reached" if len(self.accepted_samples) >= self.target_samples else "review_incomplete"
        if self.status != expected_status:
            raise ValueError("game status does not match the host target sample count")
        if self.rounds > self.max_rounds:
            raise ValueError("completed game rounds exceed the host limit")
        if any(item.turn_id > self.rounds for item in self.challenge_reports):
            raise ValueError("challenge report turn exceeds completed game rounds")
        if len(reports) > self.max_rounds or len(self.turns) > self.max_rounds * self.sampling_plan.solver_attempts:
            raise ValueError("game results exceed the committed round and attempt limits")
        return self
