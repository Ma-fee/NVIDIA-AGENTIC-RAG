# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layer 4: Pure isolated evaluation, bounded diagnostics, statistical/cost gating, and replication."""

from robotics_meta_harness.dataset.cases import Case
from robotics_meta_harness.dataset.cases import check_disjoint
from robotics_meta_harness.dataset.cases import load_cases

from .config import QUALITY
from .config import TRUSTED_METRICS
from .config import EvaluationConfig
from .diagnostics import classify_failure_stage
from .diagnostics import compare_case_outcomes
from .diagnostics import parse_candidate_diagnostics
from .evaluator import Evaluator
from .gate import acceptance
from .gate import aggregate
from .gate import noise_band_from_std
from .gate import relative_cost_growth
from .replication import run_replication
from .task import CandidateTaskError
from .task import RetrievalQATask

__all__ = [
    "CandidateTaskError",
    "Case",
    "EvaluationConfig",
    "Evaluator",
    "QUALITY",
    "RetrievalQATask",
    "TRUSTED_METRICS",
    "acceptance",
    "aggregate",
    "check_disjoint",
    "classify_failure_stage",
    "compare_case_outcomes",
    "load_cases",
    "noise_band_from_std",
    "parse_candidate_diagnostics",
    "relative_cost_growth",
    "run_replication",
]
