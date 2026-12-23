# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from typing import Any

import httpx

from robotics_knowledge.domain.errors import EmbeddingProviderError
from robotics_knowledge.infrastructure.config import Settings


class SiliconFlowEmbedder:
    """SiliconFlow multimodal embedding adapter."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.base_url = settings.siliconflow_base_url
        self.key = settings.siliconflow_key
        self.model = settings.embed_model
        self.timeout = settings.api_timeout
        self.client = client
        self.limit = asyncio.Semaphore(settings.embed_concurrency)

    async def embed(self, content: Any) -> list[float]:
        if not self.key:
            raise EmbeddingProviderError("SILICONFLOW_API_KEY is not configured")
        body = {"model": self.model, "input": content, "encoding_format": "float"}
        async with self.limit:
            for attempt in range(4):
                try:
                    response = await self.client.post(
                        f"{self.base_url}/embeddings",
                        headers={"Authorization": f"Bearer {self.key}"},
                        json=body,
                        timeout=self.timeout,
                    )
                    if response.status_code in {429, 500, 502, 503, 504} and attempt < 3:
                        await asyncio.sleep(min(2**attempt, 8))
                        continue
                    if response.status_code != 200:
                        raise EmbeddingProviderError(f"Embedding API returned HTTP {response.status_code}")
                    payload = response.json()
                    vector = payload["data"][0]["embedding"]
                    if (
                        not isinstance(vector, list)
                        or not vector
                        or not all(isinstance(x, (int, float)) for x in vector)
                    ):
                        raise EmbeddingProviderError("Embedding API returned an invalid vector")
                    return vector
                except httpx.TransportError as exc:
                    if attempt == 3:
                        raise EmbeddingProviderError("Embedding API network request failed") from exc
                    await asyncio.sleep(min(2**attempt, 8))
                except (KeyError, IndexError, ValueError, TypeError) as exc:
                    raise EmbeddingProviderError("Embedding API returned an invalid response") from exc
        raise EmbeddingProviderError("Embedding API request failed")
