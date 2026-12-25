# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from robotics_meta_harness.target_agent.retrieval_qa.runner import RetrievalQARunner


class Model:
    def __init__(self, responses):
        self.responses = iter(responses)

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, _messages):
        return next(self.responses)


def tool_call(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


@tool
async def navigate(document_id: str) -> str:
    """Select a section."""
    return json.dumps({"document_id": document_id, "sections": [{"id": "s1"}]})


@tool
async def read_section(document_id: str, section_id: str, offset: int) -> str:
    """Read one page of section chunks."""
    return json.dumps({"chunks": [{"id": "chunk1", "kind": "table", "text": "visible"}], "has_more": False})


@pytest.mark.asyncio
async def test_toc_then_direct_section_read_cites_only_returned_chunk():
    model = Model(
        [
            tool_call("navigate", {"document_id": "doc"}, "1"),
            tool_call("read_section", {"document_id": "doc", "section_id": "s1", "offset": 0}, "2"),
            AIMessage(content=json.dumps({"status": "answered", "answer": "answer", "citations": ["chunk1"]})),
        ]
    )
    runner = RetrievalQARunner(model, [navigate, read_section], "prompt", evidence_tools={"read_section"})
    result = await runner.run("question")
    assert result["status"] == "answered"
    assert result["observed_chunk_ids"] == ["chunk1"]
    calls = [event for event in result["trace"] if event["type"] == "tool"]
    assert [event["name"] for event in calls] == ["navigate", "read_section"]
    assert calls[1]["args"]["offset"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", ["Error: retrieval unavailable", "not JSON", '{"chunks": null}'])
async def test_failure_or_malformed_evidence_is_not_treated_as_abstention(payload):
    @tool
    async def failing(query: str) -> str:
        """Return a simulated failure."""
        return payload

    model = Model([tool_call("failing", {"query": "q"}, "1")])
    result = await RetrievalQARunner(model, [failing], "prompt", evidence_tools={"failing"}).run("question")
    assert result["status"] == "error"
    assert result["termination_reason"] in {"tool_error", "invalid_tool_result"}
    assert result["observed_chunk_ids"] == []


@pytest.mark.asyncio
async def test_concurrent_calls_on_the_same_runner_do_not_share_evidence():
    class SharedModel:
        def bind_tools(self, _tools):
            return self

        async def ainvoke(self, messages):
            question = messages[1].content
            if len(messages) == 2 and question == "first":
                return tool_call("read_section", {"document_id": "doc", "section_id": "s1", "offset": 0}, "1")
            return AIMessage(content=json.dumps({"status": "answered", "answer": "answer", "citations": ["chunk1"]}))

    runner = RetrievalQARunner(SharedModel(), [read_section], "prompt", evidence_tools={"read_section"})
    first, second = await asyncio.gather(runner.run("first"), runner.run("second"))
    assert first["status"] == "answered"
    assert second["termination_reason"] == "unobserved_citation"
