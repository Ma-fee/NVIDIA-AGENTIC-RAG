# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-owned execution settings, not an optimization strategy."""

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import SecretStr

from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig
from robotics_meta_harness.sandbox_service.config import default_socket


class SandboxConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service_socket: str = Field(default_factory=default_socket)
    command_timeout: int = Field(default=300, ge=1)
    max_snapshot_bytes: int = Field(default=256 * 1024 * 1024, ge=1024)


class TargetAccess(BaseModel):
    """Credential-free candidate access to a model-pinning host gateway."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)  # Exact deployed version, never inferred from a provider alias.
    base_url: str
    api_key: SecretStr | None = None
    retrieval_url: str = "http://127.0.0.1:8765"
    request_timeout: float = Field(default=90, gt=0)


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    development_dataset: str
    holdout_dataset: str
    judge_llm: LLMRef
    # Candidate may edit this implementation, but cannot replace this host-selected invocation.
    command: str = "python -m robotics_meta_harness.target_agent.retrieval_qa.cli"
    case_timeout: int = Field(default=600, ge=1)
    minimum_improvement: float = Field(default=0.0, ge=0)


class MetaHarnessConfig(FunctionBaseConfig, name="meta_harness"):
    """One Deep Agents coding session over an isolated full repository checkout."""

    model_config = ConfigDict(extra="forbid")

    llm: LLMRef
    repository: str = "."
    baseline_ref: str = "HEAD"
    sessions_root: str = "artifacts_out_meta/coding"
    recursion_limit: int = Field(default=1000, ge=10)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    target: TargetAccess
    evaluation: EvaluationConfig
    skills: list[str] = Field(default_factory=list)
    memory: list[str] = Field(default_factory=list)


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    session_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    task: str = Field(min_length=1)
