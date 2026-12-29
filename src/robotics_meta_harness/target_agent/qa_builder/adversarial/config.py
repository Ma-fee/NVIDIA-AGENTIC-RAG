# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-owned budgets and mode-specific assembly for the two-agent game."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import model_validator

from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig
from robotics_meta_harness.target_agent.retrieval_qa.register import RetrievalQAConfig


class BuilderChallengeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_file: str | None = None
    prompt_variables: dict[str, Any] = Field(default_factory=dict)
    tools: list[str] = Field(
        default_factory=lambda: ["list_documents", "list_sections", "search_chunks_hybrid", "read_section_chunks"]
    )
    evidence_tools: list[str] = Field(default_factory=lambda: ["search_chunks_hybrid", "read_section_chunks"])
    tool_descriptions: dict[str, str] = Field(default_factory=dict)
    max_tool_calls: int = Field(default=16, ge=1, le=50)
    max_model_calls: int = Field(default=12, ge=1, le=100)
    timeout_seconds: float = Field(default=120, gt=0, le=3600)
    max_input_chars: int = Field(default=64000, ge=1000, le=200000)

    @model_validator(mode="after")
    def validate_evidence_tools(self):
        if len(set(self.tools)) != len(self.tools):
            raise ValueError("Builder tool names must be unique")
        if not self.evidence_tools or not set(self.evidence_tools) <= set(self.tools):
            raise ValueError("Builder evidence tools must be a nonempty subset of its configured tools")
        return self


class BuilderJudgeConfig(BaseModel):
    """There is intentionally no tools field: judge permissions cannot be expanded by a prompt."""

    model_config = ConfigDict(extra="forbid")

    prompt_file: str | None = None
    prompt_variables: dict[str, Any] = Field(default_factory=dict)
    max_model_calls: int = Field(default=1, ge=1, le=4)
    timeout_seconds: float = Field(default=60, gt=0, le=3600)
    max_input_chars: int = Field(default=128000, ge=1000, le=200000)
    protocol_retries: int = Field(default=1, ge=0, le=2)


class GameCurriculumConfig(BaseModel):
    """Only completed challenges from this game; no implicit cross-session/evaluation history."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    recent_challenges: int = Field(default=4, ge=0, le=8)
    max_groups: int = Field(default=8, ge=1, le=16)


class AdversarialQAGameConfig(FunctionBaseConfig, name="qa_adversarial_game"):
    """The Solver has the SAME configuration contract and factory as standalone Retrieval QA."""

    model_config = ConfigDict(extra="forbid")

    llm: LLMRef = Field(description="One Builder model shared by its challenge and tool-free judge modes")
    solver: RetrievalQAConfig
    challenge: BuilderChallengeConfig = Field(default_factory=BuilderChallengeConfig)
    judge: BuilderJudgeConfig = Field(default_factory=BuilderJudgeConfig)
    solver_attempts: int = Field(
        default=1, ge=1, le=5, description="Independent Solver invocations per committed question"
    )
    curriculum: GameCurriculumConfig = Field(default_factory=GameCurriculumConfig)
    retrieval_url: str = "http://127.0.0.1:8765"
    output_directory: str = "artifacts_out_meta/qa_game"
    max_rounds: int = Field(default=10, ge=1, le=100)
    target_samples: int = Field(default=5, ge=1, le=1000)
    max_follow_ups: int = Field(default=2, ge=0, le=20)
    search_top_k: int = Field(default=8, ge=1, le=50)
    timeout_seconds: float = Field(default=30, gt=0, le=3600, description="Builder retrieval HTTP timeout")
    max_content_chars: int = Field(default=12000, ge=100)
    environment_id: str = Field(
        default="unversioned",
        min_length=1,
        max_length=200,
        description="Host label for the retrieval/index environment; not an enforced index snapshot",
    )

    @model_validator(mode="after")
    def reject_shared_checkpoint(self):
        if self.solver.checkpoint_path is not None:
            raise ValueError("game Solver checkpoints must be disabled to isolate challenge attempts")
        return self


class GameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    topic: str = Field(min_length=1, max_length=5000)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    max_rounds: int | None = Field(default=None, ge=1, le=100)
    target_samples: int | None = Field(default=None, ge=1, le=1000)
