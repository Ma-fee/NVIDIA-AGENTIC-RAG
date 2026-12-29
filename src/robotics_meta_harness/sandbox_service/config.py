# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operator-owned pool policy; clients cannot select images, mounts or permissions."""

import os
from pathlib import Path

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field


def default_root() -> str:
    return f"/tmp/robotics-sandbox-{os.getuid()}"


def default_socket() -> str:
    return os.environ.get("META_SANDBOX_SOCKET") or str(Path(default_root()) / "control.sock")


class PoolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: str = Field(default_factory=default_root)
    image: str = "robotics-sandbox-runtime:local"
    corpus_snapshot: str | None = Field(default_factory=lambda: os.environ.get("META_CORPUS_SNAPSHOT"))
    embedding_model: str | None = Field(default_factory=lambda: os.environ.get("META_EMBEDDING_MODEL"))
    coding_workers: int = Field(default=1, ge=1, le=32)
    evaluation_workers: int = Field(default=1, ge=1, le=32)
    cpus: float = Field(default=2, gt=0)
    memory_mb: int = Field(default=8192, ge=256)
    max_processes: int = Field(default=256, ge=16)
    max_file_bytes: int = Field(default=1024 * 1024 * 1024, ge=1024)
    max_output_bytes: int = Field(default=2 * 1024 * 1024, ge=1024)
    max_workspace_bytes: int = Field(default=8 * 1024 * 1024 * 1024, ge=1024)
    max_snapshot_bytes: int = Field(default=512 * 1024 * 1024, ge=1024)
    max_command_seconds: int = Field(default=7200, ge=1)
    max_snapshot_seconds: int = Field(default=1800, ge=1)
    proxy_timeout: int = Field(default=900, ge=1)
    max_gateway_request_bytes: int = Field(default=32 * 1024 * 1024, ge=1024)
    max_gateway_connections: int = Field(default=64, ge=1, le=1024)
    tmpfs_mb: int = Field(default=1024, ge=16)
