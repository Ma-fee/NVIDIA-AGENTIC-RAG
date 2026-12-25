# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from deep_researcher_agent.agents.retrieval_qa.runner import RetrievalQARunner


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def bind_tools(self, tools):
        self.bound_names = [item.name for item in tools]
        return self

    async def ainvoke(self, messages):
        self.requests.append(list(messages))
        return next(self.responses)


def call(name, args, call_id="call-1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def final(status="answered", citations=None):
    return AIMessage(content=json.dumps({"status": status, "answer": "answer", "citations": citations or []}))


@tool
async def search(query: str) -> str:
    """Search for chunks."""
    return json.dumps({"chunks": [{"id": "c1", "kind": "text", "text": "visible evidence"}]})


@tool
async def toc(document_id: str) -> str:
    """List sections; not evidence."""
    return json.dumps({"chunks": [{"id": "nav", "kind": "text", "text": "not evidence"}]})


def runner(model, **kwargs):
    return RetrievalQARunner(model, [search, toc], "base instruction", evidence_tools={"search"}, **kwargs)


@pytest.mark.asyncio
async def test_success_tracks_visible_evidence_and_question_only():
    model = FakeModel([call("search", {"query": "motor"}), final(citations=["c1"])])
    outcome = await runner(model).run("question")
    assert outcome["status"] == "answered"
    assert outcome["citations"] == ["c1"]
    assert outcome["observed_chunk_ids"] == ["c1"]
    assert outcome["tool_calls"] == 1 and outcome["model_calls"] == 2
    assert outcome["trace"][1]["output"] == await search.ainvoke({"query": "motor"})
    assert isinstance(model.requests[0][1], HumanMessage)
    assert model.requests[0][1].content == "question"
    assert "gold" not in repr(model.requests)


@pytest.mark.asyncio
async def test_toc_is_not_evidence_and_unseen_citations_rejected():
    model = FakeModel([call("toc", {"document_id": "doc"}), final(citations=["nav"])])
    outcome = await runner(model).run("question")
    assert outcome["termination_reason"] == "unobserved_citation"
    assert outcome["observed_chunk_ids"] == []


@pytest.mark.asyncio
async def test_refusal_without_citations_is_allowed():
    outcome = await runner(FakeModel([final("insufficient_evidence")])).run("question")
    assert outcome["status"] == "insufficient_evidence"


@pytest.mark.asyncio
async def test_answer_must_cite_and_hallucinated_citation_is_rejected():
    assert (await runner(FakeModel([final()])).run("q"))["termination_reason"] == "invalid_answer"
    assert (await runner(FakeModel([final(citations=["unknown"])])).run("q"))[
        "termination_reason"
    ] == "unobserved_citation"


@pytest.mark.asyncio
async def test_parallel_over_budget_is_rejected_before_any_execution():
    response = AIMessage(
        content="",
        tool_calls=[
            {"name": "search", "args": {"query": "a"}, "id": "1"},
            {"name": "search", "args": {"query": "b"}, "id": "2"},
        ],
    )
    outcome = await runner(FakeModel([response]), max_tool_calls=1).run("q")
    assert outcome["termination_reason"] == "tool_budget_exceeded"
    assert outcome["tool_calls"] == 0
    assert not any(event["type"] == "tool" for event in outcome["trace"])


@pytest.mark.asyncio
async def test_tool_budget_permits_tool_free_final_answer():
    model = FakeModel([call("search", {"query": "q"}), final(citations=["c1"])])
    outcome = await runner(model, max_tool_calls=1).run("q")
    assert outcome["status"] == "answered" and outcome["tool_calls"] == 1


@pytest.mark.asyncio
async def test_budget_exhaustion_and_error_content_are_bounded():
    model = FakeModel([call("search", {"query": "q"})])
    outcome = await runner(model, max_model_calls=1).run("q")
    assert outcome["termination_reason"] == "model_budget_exceeded"

    @tool
    async def failed(query: str) -> str:
        """Fail without returning provider details."""
        raise RuntimeError("private provider response")

    outcome = await RetrievalQARunner(
        FakeModel([call("failed", {"query": "q"})]), [failed], "base", evidence_tools={"failed"}
    ).run("q")
    assert outcome["termination_reason"] == "tool_error"
    assert "private provider response" not in json.dumps(outcome)


@pytest.mark.asyncio
async def test_timeout_preserves_started_event_and_concurrent_runs_are_isolated():
    @tool
    async def slow(query: str) -> str:
        """Wait for cancellation."""
        await asyncio.sleep(1)
        return ""

    outcome = await RetrievalQARunner(
        FakeModel([call("slow", {"query": "q"})]), [slow], "base", evidence_tools={"slow"}, timeout_seconds=0.01
    ).run("q")
    assert outcome["termination_reason"] == "timeout"
    assert outcome["trace"][-1]["status"] == "started"
    first, second = await asyncio.gather(
        runner(FakeModel([call("search", {"query": "q"}), final(citations=["c1"])])).run("one"),
        runner(FakeModel([final(citations=["c1"])])).run("two"),
    )
    assert first["status"] == "answered"
    assert second["termination_reason"] == "unobserved_citation"
