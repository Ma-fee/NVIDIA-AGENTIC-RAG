# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest

from deep_researcher_agent.agents.qa_builder.chunks import ChunkSearchClient
from deep_researcher_agent.agents.qa_builder.runtime import new_session
from deep_researcher_agent.agents.qa_builder.runtime import reset_session
from deep_researcher_agent.agents.qa_builder.runtime import set_session


@pytest.mark.asyncio
async def test_browse_toc_and_search_section_records_only_chunks(tmp_path):
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path == "/documents":
            return httpx.Response(
                200,
                json=[
                    {"id": "doc1", "title": "Manual", "status": "ready", "internal_marker": "not exposed"},
                    {"id": "doc2", "title": "Incomplete", "status": "partial"},
                ],
            )
        if request.url.path == "/documents/doc1/sections":
            return httpx.Response(
                200,
                json=[
                    {"id": "s1", "title": "Root", "parent_id": None, "pages": [1]},
                    {"id": "s2", "title": "Child", "parent_id": "s1", "pages": [2]},
                ],
            )
        if request.url.path == "/chunk-search":
            return httpx.Response(
                200,
                json={
                    "chunks": [
                        {"id": "chunk1", "document_id": "doc1", "kind": "text", "text": "evidence", "pages": [2]}
                    ]
                },
            )
        return httpx.Response(404)

    client = ChunkSearchClient("http://localhost", 3, 1000, httpx.MockTransport(handler))
    session = new_session(str(tmp_path), 2)
    token = set_session(session)
    try:
        documents = json.loads(await client.list_documents())["documents"]
        assert [item["id"] for item in documents] == ["doc1"]
        assert "internal_marker" not in documents[0]
        sections = json.loads(await client.list_sections("doc1"))["sections"]
        assert sections[1]["parent_id"] == "s1"
        assert not session.seen_chunks
        result = json.loads(await client.search("motor", 5, "doc1", "s1", False))
        assert result["chunks"][0]["id"] == "chunk1"
        assert set(session.seen_chunks) == {"chunk1"}
        assert json.loads(requests[-1].content) == {
            "query": "motor",
            "top_k": 5,
            "document_id": "doc1",
            "section_id": "s1",
            "include_descendants": False,
            "ranking": "hybrid",
            "exclude_chunk_ids": [],
        }
        assert session.emit("Question?", "Answer.", ["chunk1"])["qid"] == "qa-000001"
    finally:
        reset_session(token)


@pytest.mark.asyncio
async def test_toc_errors_do_not_expose_provider_body():
    client = ChunkSearchClient(
        "http://localhost", 3, 1000, httpx.MockTransport(lambda request: httpx.Response(404, text="private"))
    )
    assert "404" in await client.list_sections("unknown")
    assert "private" not in await client.list_sections("unknown")
    assert "invalid document ID" in await client.list_sections("../documents")
    assert "requires document_id" in await client.search("query", 5, section_id="s1")
