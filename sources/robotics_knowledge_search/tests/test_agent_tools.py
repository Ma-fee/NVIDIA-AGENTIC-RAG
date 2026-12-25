# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
from robotics_knowledge_search.agent_tools import RoboticsChunkToolsClient


@pytest.mark.asyncio
async def test_ranked_chunk_search_sends_ranking_and_seen_ids():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"chunks": [{"id": "chunk-2", "document_id": "doc", "kind": "text", "pages": [3], "text": "motor"}]},
        )

    client = RoboticsChunkToolsClient("http://localhost:8765", transport=httpx.MockTransport(handler))
    output = await client.search("motor", 4, "hybrid", seen_chunk_ids=["chunk-1"])

    assert seen == {
        "url": "http://localhost:8765/chunk-search",
        "payload": {
            "query": "motor",
            "top_k": 4,
            "ranking": "hybrid",
            "exclude_chunk_ids": ["chunk-1"],
        },
    }
    assert json.loads(output)["chunks"][0]["id"] == "chunk-2"


@pytest.mark.asyncio
async def test_search_fetch_returns_candidate_tocs_and_section_reader_is_direct():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path, json.loads(request.content) if request.content else None))
        if request.url.path == "/chunk-search":
            return httpx.Response(
                200,
                json={
                    "chunks": [
                        {"id": "chunk-1", "document_id": "d" * 64, "kind": "text", "pages": [2], "text": "motor"}
                    ]
                },
            )
        if request.url.path.endswith("/sections"):
            return httpx.Response(200, json=[{"id": "s2", "number": "2", "title": "Motor"}])
        if request.url.path == "/section-chunks":
            return httpx.Response(
                200,
                json={
                    "chunks": [
                        {"id": "chunk-1", "document_id": "d" * 64, "kind": "text", "pages": [2], "text": "motor"}
                    ],
                    "total": 1,
                    "offset": 0,
                    "limit": 12,
                    "has_more": False,
                },
            )
        raise AssertionError(request.url.path)

    client = RoboticsChunkToolsClient("http://localhost:8765", transport=httpx.MockTransport(handler))
    search_output = json.loads(await client.search_fetch("motor", 3, "hybrid"))
    section_output = json.loads(await client.read_section("d" * 64, "s2", limit=12))

    assert search_output["table_of_contents"][0]["sections"][0]["title"] == "Motor"
    assert section_output["operation"] == "read_section"
    assert requests[0][2]["ranking"] == "hybrid"
    assert requests[2][1] == "/section-chunks"
    assert requests[2][2] == {
        "document_id": "d" * 64,
        "section_id": "s2",
        "offset": 0,
        "limit": 12,
        "include_descendants": True,
    }
