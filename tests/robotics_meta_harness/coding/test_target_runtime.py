# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from robotics_meta_harness.harness.agent_loop import AgentLoop
from robotics_meta_harness.target_agent.retrieval_qa.runner import RetrievalQARunner


class Model:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.requests.append(messages)
        return next(self.responses)


@tool
async def retrieve(query: str) -> dict:
    """Return evidence in a native structured object, not necessarily a JSON string."""
    if query == "missing":
        raise LookupError("document unavailable")
    return {"chunks": [{"id": "ref", "kind": "text", "text": "evidence"}]}


async def test_unlimited_target_recovers_tool_validation_and_final_answer_errors():
    model = Model(
        [
            AIMessage(content="", tool_calls=[{"name": "retrieve", "args": {}, "id": "bad-args"}]),
            AIMessage(content="", tool_calls=[{"name": "retrieve", "args": {"query": "missing"}, "id": "missing"}]),
            AIMessage(content="", tool_calls=[{"name": "retrieve", "args": {"query": "available"}, "id": "ok"}]),
            AIMessage(content="not a valid final answer"),
            AIMessage(content=json.dumps({"answer": "supported", "citations": ["ref"]})),
        ]
    )
    runner = RetrievalQARunner(
        model,
        [retrieve],
        "system",
        evidence_tools={"retrieve"},
        max_tool_calls=None,
        max_model_calls=None,
        timeout_seconds=None,
        recover_errors=True,
    )
    result = await runner.run("question")
    assert result["status"] == "answered" and result["tool_calls"] == 3 and result["model_calls"] == 5
    assert result["observed_chunk_ids"] == ["ref"]
    assert any("validation failed" in str(message.content) for message in model.requests[-1])


async def test_generic_loop_has_no_default_model_tool_or_elapsed_quota():
    model = Model([AIMessage(content='{"answer":"done"}')])
    loop = AgentLoop(model, [], "system")
    assert loop.max_tool_calls is loop.max_model_calls is loop.timeout_seconds is None
    assert loop.recursion_limit == 10000
    assert (await loop.run("task"))["status"] == "completed"
