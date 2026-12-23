# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for SiliconFlow embedding transport retry behavior."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from robotics_knowledge.domain.errors import EmbeddingProviderError
from robotics_knowledge.infrastructure.config import Settings
from robotics_knowledge.infrastructure.embeddings import SiliconFlowEmbedder


def _settings() -> Settings:
    return Settings(
        repo_root=None,  # type: ignore[arg-type]
        data_root=None,  # type: ignore[arg-type]
        database_url="",
        s3_endpoint="",
        s3_region="us-east-1",
        s3_bucket="",
        s3_access_key="",
        s3_secret_key="",
        index_dir=None,  # type: ignore[arg-type]
        siliconflow_key="test-key",
        siliconflow_base_url="https://api.example.test/v1",
        embed_model="Qwen/Qwen3-VL-Embedding-8B",
        embed_concurrency=1,
        queue_size=1,
        api_timeout=1.0,
    )


@pytest.mark.asyncio
async def test_retries_transient_protocol_error():
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.RemoteProtocolError("peer closed connection")
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = SiliconFlowEmbedder(_settings(), client)
        vector = await embedder.embed("test")

    assert attempts == 2
    assert vector == [0.1, 0.2]


@pytest.mark.asyncio
async def test_repeated_transport_error_becomes_provider_error(monkeypatch):
    async def no_sleep(_delay):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)

    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = SiliconFlowEmbedder(_settings(), client)
        with pytest.raises(EmbeddingProviderError):
            await embedder.embed("test")
