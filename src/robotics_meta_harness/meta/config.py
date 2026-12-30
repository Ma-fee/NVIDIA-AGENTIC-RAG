# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-owned configuration schema composing seed initialization, runtime, evaluation, and session settings."""

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import model_validator

from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig
from robotics_meta_harness.evaluation.config import EvaluationConfig
from robotics_meta_harness.runtime.config import ModelResource
from robotics_meta_harness.runtime.config import SandboxConfig
from robotics_meta_harness.runtime.config import TargetAccess


class MetaHarnessConfig(FunctionBaseConfig, name="meta_harness"):
    """One Deep Agents Meta-Harness session over an isolated Target seed project."""

    model_config = ConfigDict(extra="forbid")

    llm: LLMRef
    seed_path: str | None = "seeds/robotics_rag"
    repository: str | None = None
    baseline_ref: str = "HEAD"
    sessions_root: str = "artifacts_out_meta/coding"
    recursion_limit: int = Field(default=10000, ge=10)
    prewarm_baseline: bool = True
    enable_experience: bool = True
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    target: TargetAccess
    evaluation: EvaluationConfig
    skills: list[str] = Field(default_factory=list)
    memory: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_seed_source(self):
        if not self.seed_path and not self.repository:
            raise ValueError("configure seed_path (recommended) or an external target repository")
        return self


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    session_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    task: str | None = Field(default=None, min_length=1)


__all__ = [
    "EvaluationConfig",
    "MetaHarnessConfig",
    "ModelResource",
    "SandboxConfig",
    "SessionRequest",
    "TargetAccess",
]
