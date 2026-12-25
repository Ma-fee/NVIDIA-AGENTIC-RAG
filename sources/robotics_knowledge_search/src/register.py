# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NAT registration for the local robotics library retrieval source tool."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import Field
from pydantic import field_validator

from nat.builder.builder import Builder
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig

from .search import RoboticsKnowledgeSearchClient

DEFAULT_RETRIEVAL_URL = "http://127.0.0.1:8765"


class RoboticsKnowledgeSearchConfig(FunctionBaseConfig, name="robotics_knowledge_search"):
    """Configuration for the local robotics library source tool."""

    retrieval_url: str = Field(
        default_factory=lambda: os.environ.get("ROBOTICS_RETRIEVAL_URL") or DEFAULT_RETRIEVAL_URL,
        description="Local robotics retrieval service base URL.",
    )
    top_k: int = Field(default=5, ge=1, le=50, description="Number of results to request per modality.")
    modality: Literal["text", "image", "both"] = Field(
        default="text",
        description="Retrieval modality. Use text for cited text/table evidence; image results lack captions today.",
    )
    timeout_seconds: float = Field(default=30.0, gt=0, description="HTTP request timeout in seconds.")
    max_content_chars: int = Field(default=4000, ge=100, description="Maximum characters per rendered result.")

    @field_validator("retrieval_url")
    @classmethod
    def _validate_retrieval_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("retrieval_url must use http:// or https://")
        return value


@register_function(config_type=RoboticsKnowledgeSearchConfig)
async def robotics_knowledge_search(config: RoboticsKnowledgeSearchConfig, _builder: Builder):
    """Register the local robotics library search tool."""
    client = RoboticsKnowledgeSearchClient(
        config.retrieval_url,
        top_k=config.top_k,
        modality=config.modality,
        timeout_seconds=config.timeout_seconds,
        max_content_chars=config.max_content_chars,
    )

    async def search(query: str) -> str:
        """Search the local ABB robotics manual library for maintenance, installation, operation, and safety evidence.

        Covers error codes, part numbers, tables, and images. Returns ranked excerpts with document
        filename and page citations in Source/Citation format. Use this for internal robotics
        documentation questions; if the topic is not in the robotics library, fall back to other
        available sources.
        """
        return await client.search(query)

    yield FunctionInfo.from_fn(search, description=search.__doc__)


# Import the function group from this registered plugin module so NAT discovers both components.
from .register_agent_tools import robotics_chunk_tools  # noqa: E402,F401
