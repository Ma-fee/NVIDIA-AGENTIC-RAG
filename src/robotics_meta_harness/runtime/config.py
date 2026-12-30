# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime configuration contracts for sandbox execution and allowlisted model gateways."""

from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import SecretStr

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

    retrieval_url: str | None = None
    request_timeout: float = Field(default=600, gt=0)
    max_request_bytes: int = Field(default=32 * 1024 * 1024, ge=1024)
    max_connections: int = Field(default=64, ge=1, le=1024)
    model_resources: dict[str, ModelResource] = Field(default_factory=dict)
