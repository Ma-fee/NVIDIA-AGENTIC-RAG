# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Registered, parameterized experiment definitions for the Meta Harness."""

from __future__ import annotations

from ..contracts import ExperimentSpec
from ..contracts import WorkbenchError

EXPERIMENTS: dict[str, ExperimentSpec] = {
    "identifier-spacing-v1": ExperimentSpec(
        experiment_id="identifier-spacing-v1",
        kind="diagnostic",
        description="Compare canonical and one-space identifier queries on a reviewed document.",
        required_attribution="index",
        surface="chunk-search",
        metric="reference chunk recall at fixed top_k",
        parameters={"top_k": 5, "query_variant": "insert_one_space_after_two_characters"},
        read_only=True,
    ),
    "retrieval-recall-v1": ExperimentSpec(
        experiment_id="retrieval-recall-v1",
        kind="diagnostic",
        description="Compare a reviewed query against a fixed reference chunk set on the configured retrieval surface.",
        required_attribution="retrieval",
        surface="chunk-search",
        metric="reference chunk recall at fixed top_k",
        parameters={"top_k": 5, "ranking": "hybrid"},
        read_only=True,
    ),
    "decision-instructions-v1": ExperimentSpec(
        experiment_id="decision-instructions-v1",
        kind="candidate",
        description="Compare baseline and candidate Retrieval QA decision instructions on a reviewed case set.",
        required_attribution="planning",
        surface="retrieval-qa",
        metric="answered cases with observed and cited reference evidence",
        parameters={"max_cases": 20},
        read_only=True,
    ),
}


def get_experiment(experiment_id: str) -> ExperimentSpec:
    try:
        return EXPERIMENTS[experiment_id]
    except KeyError as exc:
        raise WorkbenchError("experiment is not registered") from exc
