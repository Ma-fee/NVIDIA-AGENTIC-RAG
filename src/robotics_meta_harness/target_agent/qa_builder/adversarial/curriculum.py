# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure aggregation of committed attempts and bounded, Builder-only curriculum feedback."""

from __future__ import annotations

import json
from collections import Counter
from collections import defaultdict

from .artifacts import ChallengeCommit
from .contracts import ChallengeReport
from .contracts import CurriculumEntry
from .contracts import CurriculumGroup
from .contracts import CurriculumSnapshot
from .contracts import GameTurn
from .contracts import GameUsage
from .contracts import SamplingPlan
from .contracts import difficulty_bucket


def summarize_challenge(commit: ChallengeCommit, attempts: list[GameTurn], plan: SamplingPlan) -> ChallengeReport:
    """Never shrink n after a failure, reward a fault, or combine evidence across attempts."""
    challenge = commit.challenge
    payload = json.loads(commit.content)["payload"]
    if payload["sampling_plan"] != plan.model_dump(mode="json"):
        raise ValueError("sampling plan does not match the pre-answer commitment")
    if any(
        item.challenge_id != commit.challenge_id
        or item.challenge_sha256 != commit.sha256
        or item.turn_id != payload["turn_id"]
        for item in attempts
    ):
        raise ValueError("attempt does not belong to the committed challenge")
    if [item.attempt_number for item in attempts] != list(range(1, len(attempts) + 1)):
        raise ValueError("challenge attempts must have consecutive unique numbers")
    outcomes = Counter(item.assessment for item in attempts)
    successes = outcomes["passed"]
    faults = outcomes["solver_fault"] + outcomes["judge_fault"]
    bucket = difficulty_bucket(plan.solver_attempts, len(attempts), successes, faults)
    eligible = successes > 0 and bucket not in {"incomplete", "operational_fault"}
    supporting = next((item.attempt_id for item in attempts if item.assessment == "passed"), None) if eligible else None
    return ChallengeReport(
        turn_id=payload["turn_id"],
        challenge_id=commit.challenge_id,
        challenge_sha256=commit.sha256,
        difficulty_group=challenge.difficulty_group,
        planned_attempts=plan.solver_attempts,
        completed_attempts=len(attempts),
        scored_attempts=successes + outcomes["failed"],
        successes=successes,
        failures=outcomes["failed"],
        solver_faults=outcomes["solver_fault"],
        judge_faults=outcomes["judge_fault"],
        acceptance_rate_over_planned=successes / plan.solver_attempts,
        bucket=bucket,
        difficulty_reward=(plan.solver_attempts - successes) / (plan.solver_attempts - 1)
        if bucket == "frontier"
        else 0.0,
        attempt_ids=[item.attempt_id for item in attempts],
        supporting_attempt_id=supporting,
        rejection_counts=dict(Counter(item.rejection_reason for item in attempts if item.rejection_reason is not None)),
    )


def curriculum_snapshot(
    reports: list[ChallengeReport],
    questions: dict[str, str],
    *,
    plan: SamplingPlan,
    enabled: bool,
    recent_limit: int,
    group_limit: int,
) -> CurriculumSnapshot:
    """Retain full counters but bound contextual questions/groups; never include answers or chunk bodies."""
    grouped: dict[str, list[ChallengeReport]] = defaultdict(list)
    for report in reports:
        grouped[report.difficulty_group].append(report)
    # Recently encountered groups first. No host-coded selection of the next task/difficulty.
    names = list(dict.fromkeys(item.difficulty_group for item in reversed(reports)))
    selected = names[:group_limit] if enabled else []
    recent = reports[-recent_limit:] if enabled and recent_limit else []
    return CurriculumSnapshot(
        enabled=enabled,
        sampling_plan=plan,
        completed_challenges=len(reports),
        bucket_counts=dict(Counter(item.bucket for item in reports)),
        recent=[
            CurriculumEntry(
                challenge_id=item.challenge_id,
                question=questions[item.challenge_id],
                difficulty_group=item.difficulty_group,
                bucket=item.bucket,
                planned_attempts=item.planned_attempts,
                scored_attempts=item.scored_attempts,
                successes=item.successes,
                solver_faults=item.solver_faults,
                judge_faults=item.judge_faults,
                difficulty_reward=item.difficulty_reward,
                rejection_counts=item.rejection_counts,
            )
            for item in recent
        ],
        groups=[
            CurriculumGroup(
                name=name,
                completed_challenges=len(grouped[name]),
                planned_attempts=sum(item.planned_attempts for item in grouped[name]),
                scored_attempts=sum(item.scored_attempts for item in grouped[name]),
                successes=sum(item.successes for item in grouped[name]),
                faults=sum(item.solver_faults + item.judge_faults for item in grouped[name]),
                bucket_counts=dict(Counter(item.bucket for item in grouped[name])),
            )
            for name in selected
        ],
        omitted_recent=len(reports) - len(recent),
        omitted_groups=len(names) - len(selected),
    )


def game_usage(
    reports: list[ChallengeReport], turns: list[GameTurn], *, builder_model_calls: int, builder_tool_calls: int
) -> GameUsage:
    return GameUsage(
        planned_solver_attempts=sum(item.planned_attempts for item in reports),
        completed_solver_attempts=len(turns),
        scored_solver_attempts=sum(item.scored_attempts for item in reports),
        solver_successes=sum(item.successes for item in reports),
        solver_faults=sum(item.solver_faults for item in reports),
        judge_faults=sum(item.judge_faults for item in reports),
        builder_model_calls=builder_model_calls,
        builder_tool_calls=builder_tool_calls,
        solver_model_calls=sum(item.model_calls for item in turns),
        solver_tool_calls=sum(item.tool_calls for item in turns),
        solver_retrieval_calls=sum(item.retrieval_calls for item in turns),
        judge_invocations=sum(item.judge_attempts for item in turns),
        judge_model_calls=sum(item.judge_model_calls for item in turns),
        judge_tool_calls=sum(item.judge_tool_calls for item in turns),
    )
