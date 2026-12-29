# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Assemble the two game roles without coupling target agents to Meta Harness orchestration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from langchain_core.tools import tool

from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from robotics_meta_harness.common import load_prompt
from robotics_meta_harness.common import render_prompt_template
from robotics_meta_harness.target_agent.retrieval_qa.register import build_qa_runner_factory
from robotics_meta_harness.target_agent.retrieval_qa.register import resolve_qa_instructions

from ..chunks import ChunkSearchClient
from .config import AdversarialQAGameConfig
from .contracts import ChallengeJudge
from .contracts import QuestionChallenge
from .contracts import SolverProfile
from .orchestrator import AdversarialQAGame
from .orchestrator import build_challenge_loop
from .orchestrator import build_judge_loop


def _prompt(spec, name: str, **values) -> str:
    path = Path(spec.prompt_file).expanduser() if spec.prompt_file is not None else None
    prompt_dir = Path(__file__).parent.parent / "prompts"
    template = load_prompt(path.parent, path.name) if path else load_prompt(prompt_dir, name)
    return render_prompt_template(template, **{**spec.prompt_variables, **values})


async def build_game_factory(config: AdversarialQAGameConfig, builder: Builder):
    """Resolve tools/models once, then pin the active instructions exactly once per new game."""
    model = await builder.get_llm(config.llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    client = ChunkSearchClient(config.retrieval_url, config.timeout_seconds, config.max_content_chars)

    @tool("list_documents")
    async def list_documents() -> str:
        """List ready documents for challenge discovery; metadata is not answer evidence."""
        return await client.list_documents()

    @tool("list_sections")
    async def list_sections(document_id: str) -> str:
        """List a chosen document's TOC for navigation, not as answer evidence."""
        return await client.list_sections(document_id)

    @tool("search_chunks_hybrid")
    async def search_chunks_hybrid(query: str, top_k: int | None = None) -> str:
        """Search curated text/table chunks with hybrid ranking to ground a challenge."""
        return await client.search(query, top_k or config.search_top_k, ranking="hybrid")

    @tool("read_section_chunks")
    async def read_section_chunks(document_id: str, section_id: str, offset: int = 0, limit: int = 12) -> str:
        """Read ordered text/table evidence from a TOC section, with bounded pagination."""
        return await client.read_section(document_id, section_id, offset, limit, True)

    catalog = {item.name: item for item in [list_documents, list_sections, search_chunks_hybrid, read_section_chunks]}
    if set(config.challenge.tools) - catalog.keys():
        raise ValueError("game Builder configuration contains an unregistered tool")
    if set(config.challenge.evidence_tools) - {"search_chunks_hybrid", "read_section_chunks"}:
        raise ValueError("navigation tools cannot be registered as challenge evidence producers")
    if set(config.challenge.tool_descriptions) - set(config.challenge.tools):
        raise ValueError("game Builder descriptions must refer to configured tools")
    tools = [
        catalog[name].model_copy(update={"description": config.challenge.tool_descriptions[name]})
        if name in config.challenge.tool_descriptions
        else catalog[name]
        for name in config.challenge.tools
    ]
    challenge = build_challenge_loop(
        model,
        tools,
        _prompt(
            config.challenge,
            "game_challenge",
            tools=[{"name": item.name, "description": item.description} for item in tools],
            challenge_schema=json.dumps(QuestionChallenge.model_json_schema(), ensure_ascii=False),
        ),
        evidence_tool_names=set(config.challenge.evidence_tools),
        max_tool_calls=config.challenge.max_tool_calls,
        max_model_calls=config.challenge.max_model_calls,
        timeout_seconds=config.challenge.timeout_seconds,
        max_input_chars=config.challenge.max_input_chars,
    )
    judge = build_judge_loop(
        model,
        _prompt(
            config.judge,
            "game_judge",
            judgment_schema=json.dumps(ChallengeJudge.model_json_schema(), ensure_ascii=False),
        ),
        max_model_calls=config.judge.max_model_calls,
        timeout_seconds=config.judge.timeout_seconds,
        max_input_chars=config.judge.max_input_chars,
    )
    build_solver = await build_qa_runner_factory(config.solver, builder)

    def create_game(*, output_directory: Path, max_rounds: int, target_samples: int) -> AdversarialQAGame:
        version, instructions = resolve_qa_instructions(config.solver)
        solver = build_solver(instructions)
        profile = SolverProfile(
            version_id=version,
            decision_instructions_sha256=hashlib.sha256(instructions.encode("utf-8")).hexdigest(),
            llm=str(config.solver.llm),
            tool_group=str(config.solver.tool_group),
            max_tool_calls=config.solver.max_tool_calls,
            max_model_calls=config.solver.max_model_calls,
            timeout_seconds=config.solver.timeout_seconds,
            request_context_sha256=hashlib.sha256(
                (config.solver.request_context_template or "").encode("utf-8")
            ).hexdigest(),
            environment_id=config.environment_id,
        )
        return AdversarialQAGame(
            challenge,
            solver,
            judge=judge,
            solver_profile=profile,
            output_directory=output_directory,
            max_rounds=max_rounds,
            target_samples=target_samples,
            max_follow_ups=config.max_follow_ups,
            judge_retries=config.judge.protocol_retries,
            solver_attempts=config.solver_attempts,
            challenge_max_tool_calls=config.challenge.max_tool_calls,
            challenge_max_model_calls=config.challenge.max_model_calls,
            judge_max_model_calls=config.judge.max_model_calls,
            curriculum_enabled=config.curriculum.enabled,
            curriculum_recent_challenges=config.curriculum.recent_challenges,
            curriculum_max_groups=config.curriculum.max_groups,
        )

    return create_game
