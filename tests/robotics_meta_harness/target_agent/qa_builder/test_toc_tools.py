# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from robotics_meta_harness.harness.contracts import HarnessComponents
from robotics_meta_harness.target_agent.qa_builder.chunks import ChunkSearchClient
from robotics_meta_harness.target_agent.qa_builder.runner import QABuilderResultProcessor
from robotics_meta_harness.target_agent.qa_builder.runner import QABuilderRunner
from robotics_meta_harness.target_agent.qa_builder.runner import parse_samples


def test_parse_samples_accepts_fenced_json_without_weakening_evidence_checks():
    payload = {"samples": [{"question": "q", "answer": "a", "evidence_chunk_ids": ["chunk1"]}]}
    assert parse_samples("```json\n" + json.dumps(payload) + "\n```") == payload["samples"]
    processor = QABuilderResultProcessor()
    assert processor.parse_answer(json.dumps(payload), {"observed_chunks": {}}) == {"samples": []}


@pytest.mark.asyncio
async def test_qa_builder_runner_uses_generic_agent_loop_and_persists_candidates(tmp_path):
    @tool
    async def inspect_chunks() -> str:
        """Return one curated chunk for candidate evidence."""
        chunks = [{"id": "chunk1", "text": "Evidence"}]
        return json.dumps({"chunks": chunks})

    class FakeModel:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"name": "inspect_chunks", "args": {}, "id": "tool-1"}],
                )
            return AIMessage(
                content=json.dumps(
                    {
                        "samples": [
                            {
                                "question": "What does the chunk establish?",
                                "answer": "It provides evidence.",
                                "evidence_chunk_ids": ["chunk1"],
                            }
                        ]
                    }
                )
            )

    model = FakeModel()
    components = HarnessComponents.defaults(
        model=model, prompt="Generate evidence grounded QA.", tools=[inspect_chunks]
    )
    runner = QABuilderRunner(
        model,
        [inspect_chunks],
        "Generate evidence grounded QA.",
        components=components,
        max_candidates=2,
        output_directory=tmp_path,
    )
    result = await runner.run("Create one QA sample.")

    assert result["status"] == "completed"
    assert result["generated_candidates"] == 1
    assert set(result["domain_state"]["observed_chunks"]) == {"chunk1"}
    assert result["domain_state"]["qa_questions"][0]["question"] == "What does the chunk establish?"
    assert (tmp_path / "topics.tsv").is_file()
    assert (tmp_path / "qrels.txt").read_text(encoding="utf-8") == "qa-000001 Q0 chunk1 1\n"


@pytest.mark.asyncio
async def test_checkpoint_resumes_chunk_evidence_and_candidates_from_graph_state(tmp_path):
    @tool
    async def inspect_chunks() -> str:
        """Return one curated chunk for candidate evidence."""
        return json.dumps({"chunks": [{"id": "chunk1", "text": "Evidence"}]})

    class FirstTurnModel:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            return AIMessage(
                content="",
                tool_calls=[{"name": "inspect_chunks", "args": {}, "id": "tool-1"}],
            )

    class ResumeModel:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            assert any(getattr(message, "tool_call_id", None) == "tool-1" for message in messages)
            return AIMessage(
                content=json.dumps(
                    {
                        "samples": [
                            {
                                "question": "What does the chunk establish?",
                                "answer": "It provides evidence.",
                                "evidence_chunk_ids": ["chunk1"],
                            }
                        ]
                    }
                )
            )

    saver = InMemorySaver()
    directory = tmp_path / "builder"
    first_model = FirstTurnModel()
    components = HarnessComponents.defaults(model=first_model, prompt="Build QA.", tools=[inspect_chunks])
    first = QABuilderRunner(
        first_model,
        [inspect_chunks],
        "Build QA.",
        components=components,
        output_directory=directory,
        checkpointer=saver,
        max_model_calls=1,
    )
    first_result = await first.run("Find evidence.", session_id="builder-session")
    assert first_result["termination_reason"] == "model_budget_exceeded"

    resumed_model = ResumeModel()
    resumed_components = HarnessComponents.defaults(model=resumed_model, prompt="Build QA.", tools=[inspect_chunks])
    resumed = QABuilderRunner(
        resumed_model,
        [inspect_chunks],
        "Build QA.",
        components=resumed_components,
        output_directory=directory,
        checkpointer=saver,
    )
    result = await resumed.run("Create a sample from the evidence.", session_id="builder-session")
    assert result["status"] == "completed"
    assert result["generated_candidates"] == 1
    assert set(result["domain_state"]["observed_chunks"]) == {"chunk1"}
    assert (directory / "qrels.txt").read_text(encoding="utf-8") == "qa-000001 Q0 chunk1 1\n"


@pytest.mark.asyncio
async def test_browse_toc_and_search_chunk_results_go_to_graph_state():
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
    documents = json.loads(await client.list_documents())["documents"]
    assert [item["id"] for item in documents] == ["doc1"]
    assert "internal_marker" not in documents[0]
    sections = json.loads(await client.list_sections("doc1"))["sections"]
    assert sections[1]["parent_id"] == "s1"

    processor = QABuilderResultProcessor(max_candidates=2)
    state = {}
    processor.process("list_sections", json.dumps({"sections": sections}), state)
    assert not state.get("observed_chunks")
    result = json.loads(await client.search("motor", 5, "doc1", "s1", False))
    assert result["chunks"][0]["id"] == "chunk1"
    assert json.loads(requests[-1].content) == {
        "query": "motor",
        "top_k": 5,
        "document_id": "doc1",
        "section_id": "s1",
        "include_descendants": False,
        "ranking": "hybrid",
        "exclude_chunk_ids": [],
    }
    processor.process("search_chunks_hybrid", json.dumps(result), state)
    assert set(state["observed_chunks"]) == {"chunk1"}
    parsed = processor.parse_answer(
        json.dumps({"samples": [{"question": "Question?", "answer": "Answer.", "evidence_chunk_ids": ["chunk1"]}]}),
        state,
    )
    assert parsed["samples"][0]["qid"] == "qa-000001"


@pytest.mark.asyncio
async def test_toc_errors_do_not_expose_provider_body():
    client = ChunkSearchClient(
        "http://localhost", 3, 1000, httpx.MockTransport(lambda request: httpx.Response(404, text="private"))
    )
    assert "404" in await client.list_sections("unknown")
    assert "private" not in await client.list_sections("unknown")
    assert "invalid document ID" in await client.list_sections("../documents")
    assert "requires document_id" in await client.search("query", 5, section_id="s1")
