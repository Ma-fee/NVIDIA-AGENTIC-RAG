# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from deep_researcher_agent.agents.retrieval_qa.register import RetrievalQAConfig
from deep_researcher_agent.agents.retrieval_qa.register import retrieval_qa_agent


class FakeModel:
    def bind_tools(self, tools):
        self.names = {item.name for item in tools}
        return self

    async def ainvoke(self, _messages):
        return AIMessage(
            content=json.dumps({"status": "insufficient_evidence", "answer": "Not enough", "citations": []})
        )


class FakeBuilder:
    def __init__(self, missing=None):
        self.model = FakeModel()
        self.missing = missing

    async def get_llm(self, *_args, **_kwargs):
        return self.model

    async def get_tools(self, *, tool_names, wrapper_type):
        assert str(tool_names[0]) == "robotics_chunk_tools"
        assert wrapper_type is not None

        async def search(query: str) -> str:
            return query

        return [
            StructuredTool.from_function(coroutine=search, name=f"robotics_chunk_tools__{name}", description="Tool")
            for name in ("search_chunks_hybrid", "list_sections", "read_section_chunks", "search_chunks_dense")
            if name != self.missing
        ]


@pytest.mark.asyncio
async def test_registration_selects_allowlist_and_exposes_function():
    builder = FakeBuilder()
    config = RetrievalQAConfig(llm="test")
    generator = retrieval_qa_agent.__wrapped__(config, builder)
    try:
        info = await anext(generator)
        result = json.loads(await info.single_fn("question"))
        assert result["status"] == "insufficient_evidence"
        assert builder.model.names == {
            "robotics_chunk_tools__search_chunks_hybrid",
            "robotics_chunk_tools__list_sections",
            "robotics_chunk_tools__read_section_chunks",
        }
    finally:
        await generator.aclose()


@pytest.mark.asyncio
async def test_registration_fails_if_required_tool_is_missing():
    generator = retrieval_qa_agent.__wrapped__(RetrievalQAConfig(llm="test"), FakeBuilder(missing="list_sections"))
    with pytest.raises(ValueError, match="requires"):
        await anext(generator)
    await generator.aclose()
