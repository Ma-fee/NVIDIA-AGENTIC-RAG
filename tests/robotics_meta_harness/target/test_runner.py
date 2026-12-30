# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from typing import Any

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.messages import HumanMessage
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import Field

from robotics_meta_harness.target.agent import RetrievalQARunner
from robotics_meta_harness.target.agent import parse_answer


class ScriptedModel(FakeMessagesListChatModel):
    bound_tools: list = Field(default_factory=list)
    requests: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.bound_tools[:] = tools
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.requests.append(messages)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def answer(*ids):
    citations = list(ids)
    return AIMessage(
        content=json.dumps(
            {
                "status": "answered" if citations else "insufficient_evidence",
                "answer": "test answer",
                "citations": citations,
            }
        )
    )


def call(name, call_id, **arguments):
    return {"id": call_id, "name": name, "args": arguments}


def test_output_protocol_accepts_twenty_citations_and_rejects_invalid_status_or_shape():
    twenty = [f"r{i}" for i in range(20)]
    parsed = parse_answer(json.dumps({"status": "answered", "answer": " x ", "citations": twenty}))
    assert parsed.answer == "x" and parsed.citations == twenty
    invalid_payloads = [
        {"status": "mystery", "answer": "x", "citations": []},
        {"status": "error", "answer": "x", "citations": []},
        {"answer": "x", "citations": []},
        {"status": "answered", "answer": "x", "citations": twenty + ["r20"]},
        {"status": "answered", "answer": "x", "citations": ["r1", "r1"]},
        {"status": "answered", "answer": "x", "citations": [" "]},
        {"status": "answered", "answer": "x", "citations": []},
        {"status": "insufficient_evidence", "answer": "x", "citations": ["r" * 257]},
    ]
    for payload in invalid_payloads:
        with pytest.raises(ValueError):
            parse_answer(json.dumps(payload))


@tool
async def search(query: str) -> dict:
    """Return test chunks."""
    if query == "fault":
        raise ValueError("private provider error")
    return {"chunks": [{"id": query, "kind": "text", "text": "private evidence"}]}


@tool
async def navigate() -> dict:
    """Return navigation with evidence-shaped data that must not count."""
    return {"chunks": [{"id": "navigation", "kind": "text", "text": "not evidence"}]}


def runner(model, **kwargs):
    return RetrievalQARunner(model, [search, navigate], "System instruction", evidence_tools={"search"}, **kwargs)


async def test_native_tool_calls_and_context_keep_answer_contract():
    model = ScriptedModel(
        responses=[AIMessage(content="", tool_calls=[call("search", "s", query="ref")]), answer("ref")]
    )
    result = await runner(model, context_builder=lambda question: f"Context for {question}").run("question")
    assert {t.name for t in model.bound_tools} == {"search", "navigate"}
    assert "Context for question" in next(m.content for m in model.requests[0] if isinstance(m, HumanMessage))
    assert result["status"] == "answered" and result["termination_reason"] == "submitted"
    assert result["citations"] == result["observed_chunk_ids"] == ["ref"]
    assert result["model_calls"] == 2 and result["retrieval_calls"] == 1
    assert result["trace"] == [{"type": "tool", "name": "search", "status": "ok"}]


async def test_openai_compatible_tool_exchange_uses_only_the_target_schema():
    payloads = []

    def completions(request):
        payloads.append(json.loads(request.content))
        if len(payloads) == 1:
            message = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "search-call",
                        "type": "function",
                        "function": {"name": "search", "arguments": '{"query":"ref"}'},
                    }
                ],
            }
        else:
            message = {"role": "assistant", "content": answer("ref").content}
        return httpx.Response(
            200,
            json={
                "id": "test-completion",
                "model": "test-relay-model",
                "choices": [
                    {"index": 0, "message": message, "finish_reason": "tool_calls" if len(payloads) == 1 else "stop"}
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(completions)) as client:
        model = ChatOpenAI(
            model="test-relay-model",
            base_url="http://example.invalid/v1",
            api_key="local-test-placeholder",  # pragma: allowlist secret
            use_responses_api=False,
            http_async_client=client,
        )
        result = await runner(model).run("question")
    assert len(payloads) == 2
    assert {t["function"]["name"] for t in payloads[0]["tools"]} == {"search", "navigate"}
    message = payloads[1]["messages"][-1]
    assert message["role"] == "tool" and message["tool_call_id"] == "search-call"
    assert result["status"] == "answered" and result["citations"] == ["ref"]


async def test_unbound_builtin_tool_is_denied_even_if_requested(tmp_path):
    model = ScriptedModel(
        responses=[
            AIMessage(
                content="", tool_calls=[call("write_file", "blocked", file_path="/private", content="private payload")]
            ),
            answer(),
        ]
    )
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "target.sqlite")) as saver:
        result = await runner(model, checkpointer=saver).run("question", session_id="locked-tools")
        snapshots = [entry async for entry in saver.alist(None)]
        assert all(not entry.checkpoint["channel_values"].get("files") for entry in snapshots)
    message = next(m for m in model.requests[-1] if isinstance(m, ToolMessage))
    assert message.tool_call_id == "blocked" and message.status == "error"
    assert result["trace"] == [{"type": "tool", "name": "unavailable", "status": "error"}]
    assert result["status"] == "insufficient_evidence"


@pytest.mark.parametrize(
    ("calls", "citation"),
    [([call("navigate", "n")], "navigation"), ([call("search", "s", query="fault")], "fault"), ([], "invented")],
)
async def test_navigation_failed_tools_and_unseen_chunks_are_not_evidence(calls, citation):
    model = ScriptedModel(responses=([AIMessage(content="", tool_calls=calls)] if calls else []) + [answer(citation)])
    result = await runner(model).run("question")
    assert result["termination_reason"] == "unobserved_citation"
    assert result["citations"] == result["observed_chunk_ids"] == []
    assert "private provider error" not in str(model.requests) + str(result)


@pytest.mark.parametrize("payload", ["Error: private", "not JSON", '{"chunks": null}'])
async def test_bad_retrieval_payload_is_sanitized_and_allows_another_turn(payload):
    @tool
    async def failing() -> str:
        """Return a malformed retrieval response."""
        return payload

    model = ScriptedModel(responses=[AIMessage(content="", tool_calls=[call("failing", "bad")]), answer()])
    result = await RetrievalQARunner(model, [failing], "system", evidence_tools={"failing"}).run("question")
    feedback = next(message for message in model.requests[-1] if isinstance(message, ToolMessage))
    assert feedback.status == "error" and payload not in feedback.content
    assert result["status"] == "insufficient_evidence" and not result["observed_chunk_ids"]


async def test_invalid_answer_is_not_returned_as_a_success():
    result = await runner(ScriptedModel(responses=[AIMessage(content="private malformed answer")])).run("question")
    assert result["termination_reason"] == "invalid_answer" and result["answer"] == ""


async def test_native_checkpoint_continues_history_but_not_evidence(tmp_path):
    db = str(tmp_path / "target.sqlite")
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        model = ScriptedModel(
            responses=[AIMessage(content="", tool_calls=[call("search", "s", query="ref")]), answer("ref")]
        )
        assert (await runner(model, checkpointer=saver).run("first", session_id="same"))["status"] == "answered"
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        model = ScriptedModel(responses=[answer("ref"), answer()])
        continued = await runner(model, checkpointer=saver).run("second", session_id="same")
        separate = await runner(model, checkpointer=saver).run("third", session_id="other")
    assert continued["termination_reason"] == "unobserved_citation"
    assert any(m.content == "first" for m in model.requests[0])
    assert not any(m.content == "first" for m in model.requests[1])
    assert separate["status"] == "insufficient_evidence"


async def test_large_evidence_stays_inline_with_filesystem_tools_hidden():
    @tool
    async def large() -> dict:
        """Return retrieval evidence above the default offload threshold."""
        return {"chunks": [{"id": "large", "kind": "text", "text": "alpha beta " * 15000}]}

    model = ScriptedModel(responses=[AIMessage(content="", tool_calls=[call("large", "l")]), answer("large")])
    result = await RetrievalQARunner(model, [large], "system", evidence_tools={"large"}).run("question")
    message = next(m for m in model.requests[-1] if isinstance(m, ToolMessage))
    assert json.loads(message.content)["chunks"][0]["id"] == "large"
    assert result["status"] == "answered"


async def test_native_tool_batch_can_execute_read_only_calls_concurrently():
    reached = set()
    both = asyncio.Event()

    @tool
    async def parallel(item: str) -> dict[str, Any]:
        """Wait for another independent read before returning evidence."""
        reached.add(item)
        if len(reached) == 2:
            both.set()
        await both.wait()
        return {"chunks": [{"id": item, "kind": "table", "text": "evidence"}]}

    calls = [call("parallel", key, item=key) for key in ("a", "b")]
    model = ScriptedModel(responses=[AIMessage(content="", tool_calls=calls), answer("a", "b")])
    outcome = await RetrievalQARunner(model, [parallel], "system", evidence_tools={"parallel"}, timeout_seconds=5).run(
        "q"
    )
    assert outcome["status"] == "answered"
    assert outcome["observed_chunk_ids"] == ["a", "b"]


async def test_timeout_redacts_payload_and_external_cancellation_propagates():
    started = asyncio.Event()

    @tool
    async def slow() -> str:
        """Simulate a retrieval tool that never completes."""
        started.set()
        await asyncio.Future()

    def build(timeout=None):
        model = ScriptedModel(responses=[AIMessage(content="", tool_calls=[call("slow", "s")])])
        return RetrievalQARunner(model, [slow], "system", evidence_tools={"slow"}, timeout_seconds=timeout)

    result = await build(0.1).run("question")
    assert result["termination_reason"] == "timeout"
    started.clear()
    pending = asyncio.create_task(build().run("question"))
    await asyncio.wait_for(started.wait(), 5)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
