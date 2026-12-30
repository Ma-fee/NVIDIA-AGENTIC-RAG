# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-owned evaluation and statistical/cost gate configuration contracts."""

import os
from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_validator

from nat.data_models.component_ref import LLMRef

QUALITY = ("answer_correctness", "groundedness", "completeness", "citation_quality")

TRUSTED_METRICS = frozenset(
    {
        *QUALITY,
        "citation_validity",
        "citation_recall",
        "task_success_rate",
        "reliability",
        "contract_rate",
        "judge_accept_rate",
        "latency_seconds",
        "model_calls",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "estimated_cost_usd",
    }
)


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    development_dataset: str
    holdout_dataset: str
    gate_dataset: str | None = None
    benchmark_manifest: str | None = None
    judge_llm: LLMRef
    command: str = "bash run_candidate.sh"
    corpus_snapshot: str | None = Field(default_factory=lambda: os.environ.get("META_CORPUS_SNAPSHOT"))
    case_timeout: int = Field(default=1800, ge=1)
    max_concurrency: int = Field(default=1, ge=1, le=64)
    minimum_improvement: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    primary_metric: str = "judge_accept_rate"
    direction: str = Field(default="maximize", pattern=r"^(maximize|minimize)$")
    non_regression_metrics: dict[str, Literal["maximize", "minimize"]] = Field(
        default_factory=lambda: {"task_success_rate": "maximize", "reliability": "maximize"}
    )
    replication_count: int = Field(default=3, ge=1, le=20)
    # RRSI noise-band & compute-cost regularization plus DarwinX stable-pass protection (enabled by default).
    noise_band_sigma: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)
    max_relative_cost_growth: float | None = Field(default=0.25, ge=0.0, allow_inf_nan=False)
    cost_gain_slope: float = Field(default=2.0, ge=0.0, allow_inf_nan=False)
    max_stable_pass_regressions: int | None = Field(default=0, ge=0)

    @field_validator("primary_metric")
    @classmethod
    def trusted_primary_metric(cls, value: str) -> str:
        if value not in TRUSTED_METRICS:
            raise ValueError("objective must use a host-measured metric, not untrusted candidate telemetry")
        return value

    @field_validator("non_regression_metrics")
    @classmethod
    def trusted_guard_metrics(cls, value: dict[str, Literal["maximize", "minimize"]]):
        if not set(value) <= TRUSTED_METRICS:
            raise ValueError("guardrails must use host-measured metrics, not untrusted candidate telemetry")
        return value
