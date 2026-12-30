# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-owned execution settings, not an optimization strategy."""

import os
from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import SecretStr
from pydantic import field_validator

from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig
from robotics_meta_harness.sandbox_service.config import default_socket


class SandboxConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_socket: str = Field(default_factory=default_socket)
    command_timeout: int = Field(default=1800, ge=1)
    snapshot_timeout: int = Field(default=1800, ge=1)
    max_snapshot_bytes: int = Field(default=512 * 1024 * 1024, ge=1024)


class ModelResource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    base_url: str
    api_key: SecretStr | None = None
    input_usd_per_million: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    output_usd_per_million: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    endpoints: tuple[Literal["chat/completions", "responses", "embeddings", "rerank"], ...] = Field(
        default=("chat/completions", "responses"), min_length=1
    )


class TargetAccess(ModelResource):
    """Host-defined upstreams; candidate supplies an alias and native request parameters."""

    retrieval_url: str | None = None  # Optional coding-only document/image resource, never used by evaluation.
    request_timeout: float = Field(default=600, gt=0)
    max_request_bytes: int = Field(default=32 * 1024 * 1024, ge=1024)
    max_connections: int = Field(default=64, ge=1, le=1024)
    model_resources: dict[str, ModelResource] = Field(default_factory=dict)


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    development_dataset: str
    holdout_dataset: str
    benchmark_manifest: str | None = None
    judge_llm: LLMRef
    # Candidate may edit this implementation, but cannot replace this host-selected invocation.
    command: str = "bash scripts/robotics/run_candidate.sh"
    corpus_snapshot: str | None = Field(default_factory=lambda: os.environ.get("META_CORPUS_SNAPSHOT"))
    case_timeout: int = Field(default=1800, ge=1)
    minimum_improvement: float = Field(default=0.0, ge=0)
    primary_metric: str = "judge_accept_rate"
    direction: str = Field(default="maximize", pattern=r"^(maximize|minimize)$")
    non_regression_metrics: dict[str, Literal["maximize", "minimize"]] = Field(
        default_factory=lambda: {"task_success_rate": "maximize", "reliability": "maximize"}
    )
    replication_count: int = Field(default=3, ge=1, le=20)

    @field_validator("primary_metric")
    @classmethod
    def trusted_primary_metric(cls, value):
        allowed = {
            "answer_correctness",
            "groundedness",
            "completeness",
            "citation_quality",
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
        if value not in allowed:
            raise ValueError("objective must use a host-measured metric, not untrusted candidate telemetry")
        return value

    @field_validator("non_regression_metrics")
    @classmethod
    def trusted_guard_metrics(cls, value):
        allowed = {
            "answer_correctness",
            "groundedness",
            "completeness",
            "citation_quality",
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
        if not set(value) <= allowed:
            raise ValueError("guardrails must use host-measured metrics, not untrusted candidate telemetry")
        return value


class MetaHarnessConfig(FunctionBaseConfig, name="meta_harness"):
    """One Deep Agents coding session over an isolated full repository checkout."""

    model_config = ConfigDict(extra="forbid")

    llm: LLMRef
    repository: str = "."
    baseline_ref: str = "HEAD"
    sessions_root: str = "artifacts_out_meta/coding"
    recursion_limit: int = Field(default=10000, ge=10)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    target: TargetAccess
    evaluation: EvaluationConfig
    skills: list[str] = Field(default_factory=list)
    memory: list[str] = Field(default_factory=list)


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    session_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    task: str | None = Field(default=None, min_length=1)  # Omit to resume the last interrupted graph.
