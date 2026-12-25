# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NAT registration for the robotics Harness Evolution System."""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import Field

from deep_researcher_agent.common import load_prompt
from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.component_ref import FunctionRef
from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig

from .builder import build_plan
from .contracts import CandidateReview
from .contracts import EvolutionAgenda
from .contracts import FailureCase
from .contracts import ResearchBrief
from .contracts import ResearchTicket
from .contracts import WorkbenchError
from .experiment import run_diagnostic_experiment
from .research import run_research
from .strategy import create_agenda
from .target import draft_ticket
from .target import inspect_chunk_result
from .target import inspect_trace
from .target import target_context


class MetaHarnessConfig(FunctionBaseConfig, name="meta_harness"):
    """Configure one controlled step of the Harness Evolution System."""

    llm: LLMRef
    web_search: FunctionRef | None = Field(default=None, description="Configured public Web search function")
    web_contents: FunctionRef | None = Field(default=None, description="Configured public page extraction function")
    web_provider: str = Field(default="tavily", pattern=r"^(tavily|you)$")
    max_input_bytes: int = Field(default=32 * 1024 * 1024, ge=1024, le=64 * 1024 * 1024)
    retrieval_url: str = Field(default="http://127.0.0.1:8765")


class MetaHarnessWorkflowConfig(FunctionBaseConfig, name="meta_harness_workflow"):
    """Run one Meta Harness step from a JSON request and return a JSON artifact."""

    agent: FunctionRef = Field(default="meta_harness")


def _read(path: Path, limit: int) -> bytes:
    if path.is_symlink():
        raise WorkbenchError("input artifact must not be a symlink")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise WorkbenchError("input artifact path cannot be resolved") from exc
    if not resolved.is_file():
        raise WorkbenchError("input artifact must be a regular file")
    with resolved.open("rb") as stream:
        value = stream.read(limit + 1)
    if len(value) > limit:
        raise WorkbenchError("input artifact is larger than the configured limit")
    return value


def _load(path: str, limit: int, model):
    return model.model_validate_json(_read(Path(path), min(limit, 1024 * 1024)))


def _json(value) -> str:
    return value.model_dump_json(indent=2)


def _write_new(path: Path, content: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise WorkbenchError("artifact directory cannot be a symlink")
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise WorkbenchError("stage artifact already exists; use a new case directory") from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(content + "\n")


@register_function(config_type=MetaHarnessConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def meta_harness(config: MetaHarnessConfig, builder: Builder):
    """Inspect, research, build, strategize, or experiment on one bounded case."""
    role_prompt = load_prompt(Path(__file__).parent / "prompts", "meta_orchestrator")
    search = await builder.get_function(config.web_search) if config.web_search else None
    contents = await builder.get_function(config.web_contents) if config.web_contents else None

    async def run(request: str) -> str:
        try:
            payload = json.loads(request)
            if not isinstance(payload, dict):
                raise WorkbenchError("request must be a JSON object")
            action = payload.get("action")
            output_dir = Path(str(payload["output_dir"])) if payload.get("output_dir") else None
            if action in {"inspect_trace", "inspect_chunk_result"}:
                if action == "inspect_trace":
                    source_path = Path(str(payload["trace_path"]))
                    case = inspect_trace(
                        _read(source_path, config.max_input_bytes),
                        case_id=str(payload["case_id"]),
                        origin=payload["origin"],
                        expected_ids=set(payload.get("expected_chunk_ids", [])),
                    )
                else:
                    source_path = Path(str(payload["chunk_result_path"]))
                    case = inspect_chunk_result(
                        _read(source_path, config.max_input_bytes),
                        case_id=str(payload["case_id"]),
                        origin=payload["origin"],
                        expected_ids=set(payload.get("expected_chunk_ids", [])),
                    )
                ticket = draft_ticket(case)
                if output_dir is not None:
                    _write_new(output_dir / "failure_case.json", _json(case))
                    _write_new(output_dir / "research_ticket.draft.json", _json(ticket))
                return json.dumps(
                    {"failure_case": case.model_dump(), "research_ticket": ticket.model_dump()}, ensure_ascii=False
                )
            if action == "research":
                if search is None or contents is None:
                    raise WorkbenchError("research requires web_search and web_contents function references")
                if not payload.get("approve_public_ticket"):
                    raise WorkbenchError("research requires approve_public_ticket")
                ticket = _load(str(payload["ticket_path"]), config.max_input_bytes, ResearchTicket)

                async def search_call(query: str) -> str:
                    args = {"question": query} if config.web_provider == "tavily" else query
                    return str(await search.ainvoke(args))

                async def read_call(url: str) -> str:
                    args = {"urls": [url]} if config.web_provider == "tavily" else [url]
                    return str(await contents.ainvoke(args))

                model = await builder.get_llm(config.llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
                brief = await run_research(
                    ticket, model, search_call, read_call, web_provider=config.web_provider, role_prompt=role_prompt
                )
                if output_dir is not None:
                    _write_new(output_dir / "research_ticket.json", _json(ticket))
                    _write_new(output_dir / "research_brief.json", _json(brief))
                return _json(brief)
            if action == "plan":
                ticket = _load(str(payload["ticket_path"]), config.max_input_bytes, ResearchTicket)
                brief = _load(str(payload["brief_path"]), config.max_input_bytes, ResearchBrief)
                if brief.findings and not payload.get("approve_share_code"):
                    raise WorkbenchError("plan requires approve_share_code")
                excerpts = target_context() if brief.findings else []
                model = (
                    await builder.get_llm(config.llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
                    if brief.findings
                    else None
                )
                plan = await build_plan(ticket, brief, excerpts, model, role_prompt=role_prompt)
                if output_dir is not None:
                    _write_new(output_dir / "candidate_plan.json", _json(plan))
                return _json(plan)
            if action == "strategize":
                case = _load(str(payload["failure_case_path"]), config.max_input_bytes, FailureCase)
                review = _load(str(payload["candidate_review_path"]), config.max_input_bytes, CandidateReview)
                agenda = create_agenda(case, review)
                if output_dir is not None:
                    _write_new(output_dir / "evolution_agenda.json", _json(agenda))
                return _json(agenda)
            if action == "experiment":
                case = _load(str(payload["failure_case_path"]), config.max_input_bytes, FailureCase)
                agenda = _load(str(payload["agenda_path"]), config.max_input_bytes, EvolutionAgenda)
                report = await run_diagnostic_experiment(case, agenda, retrieval_url=config.retrieval_url)
                if output_dir is not None:
                    _write_new(output_dir / "experiment_report.json", _json(report))
                return _json(report)
            raise WorkbenchError("unknown action")
        except WorkbenchError as exc:
            return json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            return json.dumps({"status": "error", "error": f"invalid meta harness request ({type(exc).__name__})"})

    yield FunctionInfo.from_fn(run, description="Run one controlled Meta Harness evolution step.")


@register_function(config_type=MetaHarnessWorkflowConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def meta_harness_workflow(config: MetaHarnessWorkflowConfig, builder: Builder):
    """Direct NAT workflow wrapper for one Meta Harness evolution step."""
    agent = await builder.get_function(config.agent)

    async def run(request: str) -> str:
        return str(await agent.ainvoke(request))

    yield FunctionInfo.from_fn(run, description="Run one controlled Harness Evolution System step.")
