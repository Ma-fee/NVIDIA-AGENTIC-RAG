# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NAT entry points for autonomous dataset authoring and the optional QA game."""

import hashlib
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import Field

from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig
from robotics_meta_harness.common.storage import private_directory
from robotics_meta_harness.common.storage import write_new

from .agent import DatasetAgent
from .retrieval import ChunkSearchClient


def output_directory(base_directory: str | Path, session_id: str) -> Path:
    """Select a private session bank without following symlinks."""
    base = Path(base_directory).expanduser()
    session_key = hashlib.sha256(session_id.encode()).hexdigest()[:16]
    path = base / f"session-{session_key}"
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError("QA bank path cannot contain symlinks")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


class QABuilderAgentConfig(FunctionBaseConfig, name="qa_builder_agent"):
    """Configuration for a Deep Agents dataset author and a separate review context."""

    llm: LLMRef
    reviewer_llm: LLMRef
    corpus_snapshot: str = Field(min_length=1)
    retrieval_url: str = "http://127.0.0.1:8765"
    output_directory: str = Field(min_length=1)
    max_candidates: int | None = Field(default=None, ge=1)
    recursion_limit: int = Field(default=10000, ge=4)
    task_timeout_seconds: float | None = Field(default=None, gt=0)
    search_top_k: int = Field(default=8, ge=1, le=50)
    timeout_seconds: float = Field(default=90, gt=0)
    checkpoint_path: str | None = None


class QABuilderWorkflowConfig(FunctionBaseConfig, name="qa_builder_workflow"):
    """Direct string-input workflow wrapper for the QA builder."""


@asynccontextmanager
async def checkpoint_scope(value):
    if not value:
        yield None
        return
    path = Path(value).expanduser().absolute()
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError("checkpoint path cannot contain symlinks")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        write_new(path, b"")
    if not path.is_file() or path.stat().st_mode & 0o077:
        raise ValueError("checkpoint must be a private file")
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        yield saver


@register_function(config_type=QABuilderAgentConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def qa_builder_agent(config: QABuilderAgentConfig, builder: Builder):
    """Build a private case bank without invoking Target."""
    model = await builder.get_llm(config.llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    reviewer = await builder.get_llm(config.reviewer_llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    client = ChunkSearchClient(config.retrieval_url, config.timeout_seconds, 12000)

    async def run(request: object) -> str:
        query = str(request)
        session_id = None
        if query.lstrip().startswith("{"):
            try:
                payload = json.loads(query)
            except ValueError:
                return json.dumps({"status": "invalid_request"})
            query, session_id = payload.get("question"), payload.get("session_id")
        if not isinstance(query, str) or not query.strip():
            return json.dumps({"status": "invalid_request"})
        if session_id is not None and (
            not isinstance(session_id, str) or not session_id.strip() or len(session_id) > 128
        ):
            return json.dumps({"status": "invalid_session_id"})
        if config.checkpoint_path and not session_id:
            return json.dumps({"status": "session_id_required"})
        directory = output_directory(config.output_directory, session_id or uuid.uuid4().hex)
        async with checkpoint_scope(config.checkpoint_path) as checkpointer:
            author = DatasetAgent(
                model,
                reviewer,
                client,
                config,
                output_directory=private_directory(directory),
                checkpointer=checkpointer,
            )
            result = await author.run(query, session_id=session_id if checkpointer else None)
        return json.dumps(result, ensure_ascii=False)

    yield FunctionInfo.from_fn(run, description="Author grounded, independently reviewed domain QA candidates.")


@register_function(config_type=QABuilderWorkflowConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def qa_builder_workflow(config: QABuilderWorkflowConfig, builder: Builder):
    """Run the QA builder as a direct string-input workflow."""
    agent = await builder.get_function("qa_builder_agent")

    async def _run(request: object) -> str:
        return str(await agent.ainvoke(request))

    yield FunctionInfo.from_fn(_run, description="Direct QA dataset builder workflow.")
