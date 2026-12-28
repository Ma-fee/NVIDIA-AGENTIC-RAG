# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NAT registration for the controlled chunk QA builder agent."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from langchain_core.tools import tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import Field

from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig
from robotics_meta_harness.common.prompts import load_prompt
from robotics_meta_harness.common.prompts import load_prompt as load_common_prompt
from robotics_meta_harness.common.prompts import render_prompt_template
from robotics_meta_harness.common.prompts import render_prompt_template as render_common_prompt
from robotics_meta_harness.harness.contracts import HarnessComponents
from robotics_meta_harness.harness.contracts import StaticToolRegistry
from robotics_meta_harness.harness.contracts import ToolExecutionEnvironment
from robotics_meta_harness.target_agent.retrieval_qa.runner import RetrievalQARunner

from .artifacts import output_directory
from .chunks import ChunkSearchClient
from .game import AdversarialQAGame
from .game import build_game_builder
from .runner import QABuilderRunner

DEFAULT_RETRIEVAL_URL = "http://127.0.0.1:8765"
AGENT_DIR = Path(__file__).parent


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
    checkpoint_path: str | None = Field(
        default=None,
        description="Optional private SQLite path for LangGraph checkpoints; disabled unless explicitly configured",
    )


class AdversarialQAGameConfig(FunctionBaseConfig, name="qa_adversarial_game"):
    """Configure the two-agent QA generation game."""

    llm: LLMRef
    tool_group: str = "robotics_chunk_tools"
    retrieval_url: str = DEFAULT_RETRIEVAL_URL
    output_directory: str = "artifacts_out_meta/qa_game"
    max_rounds: int = Field(default=10, ge=1, le=100)
    target_samples: int = Field(default=5, ge=1, le=1000)
    max_follow_ups: int = Field(default=2, ge=0, le=20)
    search_top_k: int = Field(default=8, ge=1, le=50)
    timeout_seconds: float = Field(default=120.0, gt=0)
    max_content_chars: int = Field(default=12000, ge=100)
    max_tool_calls: int = Field(default=16, ge=1, le=50)
    max_model_calls: int = Field(default=12, ge=1, le=100)


class QABuilderWorkflowConfig(FunctionBaseConfig, name="qa_builder_workflow"):
    """Direct string-input workflow wrapper for the QA builder."""

    model_name: str = Field(default="qa_builder")


class AdversarialQAGameWorkflowConfig(FunctionBaseConfig, name="qa_adversarial_game_workflow"):
    """Direct string-input workflow wrapper for the adversarial QA game."""

    agent: str = "qa_adversarial_game"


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
    components = HarnessComponents.defaults(model=llm, prompt=prompt, tools=tools)
    components = HarnessComponents(
        **{
            **components.__dict__,
            "tool_registry": StaticToolRegistry(
                tuple(tools), budgeted_names=frozenset(), classes={item.name: "tool" for item in tools}
            ),
            "execution_environment": ToolExecutionEnvironment({item.name: item for item in tools}),
        }
    )

    @asynccontextmanager
    async def checkpoint_scope():
        if config.checkpoint_path is None:
            yield None
            return
        checkpoint_path = Path(config.checkpoint_path).expanduser().resolve(strict=False)
        checkpoint_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if checkpoint_path.exists() and checkpoint_path.is_symlink():
            raise ValueError("checkpoint path cannot be a symlink")
        async with AsyncSqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
            if checkpoint_path.exists():
                os.chmod(checkpoint_path, 0o600)
            yield saver

    async def _run(request: object) -> str:
        query = request if isinstance(request, str) else str(request)
        session_id = None
        if isinstance(request, str) and request.lstrip().startswith("{"):
            try:
                payload = json.loads(request)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict) and "question" in payload:
                query = payload["question"]
                session_id = payload.get("session_id")
                if session_id is not None and (
                    not isinstance(session_id, str) or not session_id or len(session_id) > 128
                ):
                    return json.dumps({"status": "error", "termination_reason": "invalid_session_id"})
        if config.checkpoint_path is not None and session_id is None:
            return json.dumps({"status": "error", "termination_reason": "session_id_required"})
        directory = output_directory(config.output_directory, session_id)
        async with checkpoint_scope() as checkpointer:
            runner = QABuilderRunner(
                llm,
                tools,
                prompt,
                components=components,
                max_candidates=config.max_candidates,
                output_directory=directory,
                max_tool_calls=config.max_candidates,
                max_model_calls=config.recursion_limit,
                timeout_seconds=config.timeout_seconds,
                checkpointer=checkpointer,
            )
            result = await runner.run(query, session_id=session_id)
        return f"Generated candidates: {result['generated_candidates']}"

    yield FunctionInfo.from_fn(
        _run,
        description="Autonomous multi-turn agent that creates pending-review QA topics from curated chunks.",
    )


@register_function(config_type=AdversarialQAGameConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def qa_adversarial_game(config: AdversarialQAGameConfig, builder: Builder):
    """Run the QA Builder versus Retrieval QA adversarial data generation game."""
    llm = await builder.get_llm(config.llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    client = ChunkSearchClient(config.retrieval_url, config.timeout_seconds, config.max_content_chars)

    @tool("list_documents")
    async def list_documents() -> str:
        """List ready documents available for challenge generation."""
        return await client.list_documents()

    @tool("list_sections")
    async def list_sections(document_id: str) -> str:
        """List document sections for selecting a grounded challenge."""
        return await client.list_sections(document_id)

    @tool("search_chunks_hybrid")
    async def search_chunks_hybrid(query: str, top_k: int | None = None) -> str:
        """Search text and table chunks with hybrid ranking."""
        return await client.search(query, top_k or config.search_top_k, ranking="hybrid")

    @tool("read_section_chunks")
    async def read_section_chunks(document_id: str, section_id: str, offset: int = 0, limit: int = 12) -> str:
        """Read ordered evidence chunks from a selected section."""
        return await client.read_section(document_id, section_id, offset, limit, True)

    builder_tools = [list_documents, list_sections, search_chunks_hybrid, read_section_chunks]
    builder_prompt = (
        "You are the QA Builder in a two-agent adversarial game. In challenge mode, use the registered retrieval "
        "tools to inspect the curated document store, then return only JSON with question, expected_answerability, "
        "reference_chunk_ids, and challenge. The reference IDs must be chunks observed in this run. In judge mode, "
        "inspect the supplied sanitized Retrieval QA result and return only JSON with accepted, reason, and "
        "needs_follow_up. Accept only answers supported by the declared observed evidence and valid citations. "
        "Use at most a few retrieval calls per challenge; once one or two supporting chunks are found, stop "
        "searching and emit the challenge JSON."
    )
    builder_components = HarnessComponents.defaults(model=llm, prompt=builder_prompt, tools=builder_tools)
    builder_components = HarnessComponents(
        **{
            **builder_components.__dict__,
            "tool_registry": StaticToolRegistry(
                tuple(builder_tools),
                budgeted_names=frozenset(item.name for item in builder_tools),
                classes={item.name: "tool" for item in builder_tools},
            ),
            "execution_environment": ToolExecutionEnvironment({item.name: item for item in builder_tools}),
        }
    )
    qa_builder = build_game_builder(
        llm,
        builder_tools,
        builder_prompt,
        components=builder_components,
        max_tool_calls=config.max_tool_calls,
        max_model_calls=config.max_model_calls,
        timeout_seconds=config.timeout_seconds,
    )

    all_tools = await builder.get_tools(tool_names=[config.tool_group], wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    group = config.tool_group
    required = {f"{group}__{suffix}" for suffix in ("search_chunks_hybrid", "list_sections", "read_section_chunks")}
    retrieval_tools = [item for item in all_tools if item.name in required]
    if {item.name for item in retrieval_tools} != required:
        raise ValueError("adversarial game requires hybrid search, list sections and section read tools")
    retrieval_prompt = render_common_prompt(
        load_common_prompt(Path(__file__).parent.parent / "retrieval_qa" / "prompts", "agent"),
        decision_instructions="Answer the challenge using only observed evidence and cite observed chunk IDs.",
    )
    retrieval_qa = RetrievalQARunner(
        llm,
        retrieval_tools,
        retrieval_prompt,
        evidence_tools={f"{group}__search_chunks_hybrid", f"{group}__read_section_chunks"},
        max_tool_calls=config.max_tool_calls,
        max_model_calls=config.max_model_calls,
        timeout_seconds=config.timeout_seconds,
    )

    async def run(request: object) -> str:
        payload = json.loads(request) if isinstance(request, str) and request.lstrip().startswith("{") else {}
        if not isinstance(payload, dict) or not isinstance(payload.get("topic"), str):
            return json.dumps({"status": "error", "termination_reason": "topic_required"})
        game = AdversarialQAGame(
            qa_builder,
            retrieval_qa,
            output_directory=output_directory(config.output_directory, None),
            max_rounds=int(payload.get("max_rounds", config.max_rounds)),
            target_samples=int(payload.get("target_samples", config.target_samples)),
            max_follow_ups=config.max_follow_ups,
        )
        result = await game.run(payload["topic"])
        return result.model_dump_json()

    yield FunctionInfo.from_fn(
        run, description="Generate reviewable QA through QA Builder versus Retrieval QA interaction."
    )


@register_function(config_type=AdversarialQAGameWorkflowConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def qa_adversarial_game_workflow(config: AdversarialQAGameWorkflowConfig, builder: Builder):
    """Run the two-agent adversarial QA generation workflow."""
    agent = await builder.get_function(config.agent)

    async def _run(request: object) -> str:
        return str(await agent.ainvoke(request))

    yield FunctionInfo.from_fn(_run, description="Run the QA Builder versus Retrieval QA game.")


@register_function(config_type=QABuilderWorkflowConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def qa_builder_workflow(config: QABuilderWorkflowConfig, builder: Builder):
    """Run the QA builder as a direct string-input workflow."""
    agent = await builder.get_function("qa_builder_agent")

    async def _run(request: object) -> str:
        return str(await agent.ainvoke(request))

    yield FunctionInfo.from_fn(_run, description="Direct QA dataset builder workflow.")
