# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NAT registration for the controlled chunk QA builder agent."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import Field

from deep_researcher_agent.common import load_prompt
from deep_researcher_agent.common import render_prompt_template
from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig
from robotics_meta_harness.harness.assembly import compile_tool_agent
from robotics_meta_harness.harness.assembly import tool_agent_components

from .chunks import ChunkSearchClient
from .runtime import new_session
from .runtime import reset_session
from .runtime import set_session

DEFAULT_RETRIEVAL_URL = "http://127.0.0.1:8765"
AGENT_DIR = Path(__file__).parent


def _parse_samples(content: str) -> list[dict[str, object]]:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, dict) or not isinstance(payload.get("samples"), list):
        return []
    return [sample for sample in payload["samples"] if isinstance(sample, dict)]


class QABuilderAgentConfig(FunctionBaseConfig, name="qa_builder_agent"):
    """Configuration for an autonomous QA dataset builder."""

    llm: LLMRef = Field(description="LLM used for multi-turn chunk exploration and question generation")
    retrieval_url: str = Field(default=DEFAULT_RETRIEVAL_URL, description="Restricted chunk retrieval service URL")
    output_directory: str = Field(description="Directory for pending_review topics.tsv, qrels.txt, and dataset.json")
    max_candidates: int = Field(default=10, ge=1, le=1000)
    recursion_limit: int = Field(default=80, ge=4, le=500)
    search_top_k: int = Field(default=8, ge=1, le=50)
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_content_chars: int = Field(default=12000, ge=100)


class QABuilderWorkflowConfig(FunctionBaseConfig, name="qa_builder_workflow"):
    """Direct string-input workflow wrapper for the QA builder."""

    model_name: str = Field(default="qa_builder")


@register_function(config_type=QABuilderAgentConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def qa_builder_agent(config: QABuilderAgentConfig, builder: Builder):
    """Build pending-review QA candidates by exploring only the curated chunk service."""
    llm = await builder.get_llm(config.llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    client = ChunkSearchClient(config.retrieval_url, config.timeout_seconds, config.max_content_chars)

    @tool("list_documents")
    async def list_documents() -> str:
        """List ready indexed documents and their identifiers to discover available topics."""
        return await client.list_documents()

    @tool("list_sections")
    async def list_sections(document_id: str) -> str:
        """List a document's table of contents and section IDs for navigation; entries are not evidence."""
        return await client.list_sections(document_id)

    @tool("search_chunks_hybrid")
    async def search_chunks_hybrid(
        query: str,
        top_k: int | None = None,
        document_id: str | None = None,
        section_id: str | None = None,
        include_descendants: bool = True,
    ) -> str:
        """Search chunks with BM25 and dense reciprocal-rank fusion."""
        return await client.search(query, top_k or config.search_top_k, document_id, section_id, include_descendants)

    @tool("search_chunks_bm25")
    async def search_chunks_bm25(query: str, top_k: int | None = None) -> str:
        """Search text/table chunks using lexical BM25 ranking."""
        return await client.search(query, top_k or config.search_top_k, ranking="bm25")

    @tool("search_chunks_dense")
    async def search_chunks_dense(query: str, top_k: int | None = None) -> str:
        """Search text/table chunks using dense vector ranking."""
        return await client.search(query, top_k or config.search_top_k, ranking="dense")

    @tool("search_chunks_deduplicated")
    async def search_chunks_deduplicated(query: str, seen_chunk_ids: list[str], top_k: int | None = None) -> str:
        """Hybrid search excluding chunk IDs already returned in this QA-building run."""
        return await client.search(
            query, top_k or config.search_top_k, ranking="hybrid", exclude_chunk_ids=seen_chunk_ids
        )

    @tool("read_section_chunks")
    async def read_section_chunks(
        document_id: str,
        section_id: str,
        offset: int = 0,
        limit: int = 12,
        include_descendants: bool = True,
    ) -> str:
        """Read the chosen TOC section in page order; this does not perform similarity search."""
        return await client.read_section(document_id, section_id, offset, limit, include_descendants)

    tools = [
        list_documents,
        list_sections,
        search_chunks_hybrid,
        search_chunks_bm25,
        search_chunks_dense,
        search_chunks_deduplicated,
        read_section_chunks,
    ]
    prompt = render_prompt_template(
        load_prompt(AGENT_DIR / "prompts", "agent"),
        tools=[{"name": item.name, "description": item.description} for item in tools],
    )
    harness_components = tool_agent_components(model=llm, prompt=prompt, tools=tools)
    graph = compile_tool_agent(harness_components, name="qa_builder_agent")

    async def _run(request: object) -> str:
        query = request if isinstance(request, str) else str(request)
        session = new_session(config.output_directory, config.max_candidates)
        token = set_session(session)
        try:
            result = await graph.ainvoke(
                {"messages": [HumanMessage(content=query)]},
                config={"recursion_limit": config.recursion_limit},
            )
            messages = result.get("messages", [])
            content = messages[-1].content if messages else ""
            if not isinstance(content, str):
                content = str(content)
            samples = _parse_samples(content)
            for sample in samples[: config.max_candidates]:
                try:
                    session.emit(
                        sample["question"],
                        sample["answer"],
                        sample["evidence_chunk_ids"],
                    )
                except (KeyError, TypeError, ValueError):
                    continue
            return f"Generated candidates: {len(session.questions)}"
        finally:
            reset_session(token)

    yield FunctionInfo.from_fn(
        _run,
        description="Autonomous multi-turn agent that creates pending-review QA topics from curated chunks.",
    )


@register_function(config_type=QABuilderWorkflowConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def qa_builder_workflow(config: QABuilderWorkflowConfig, builder: Builder):
    """Run the QA builder as a direct string-input workflow."""
    agent = await builder.get_function("qa_builder_agent")

    async def _run(request: object) -> str:
        return str(await agent.ainvoke(request))

    yield FunctionInfo.from_fn(_run, description="Direct QA dataset builder workflow.")
