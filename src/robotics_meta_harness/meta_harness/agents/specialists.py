# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tool using specialist agents delegated by the Meta Controller."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from deepagents.middleware.subagents import CompiledSubAgent
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_core.tools import tool

from deep_researcher_agent.common import load_prompt
from deep_researcher_agent.common import render_prompt_template
from deep_researcher_agent.relay import merge_langchain_middleware
from robotics_meta_harness.harness.contracts import EVOLUTION_PLACEHOLDER

from ..contracts import CandidatePlan
from ..contracts import DiagnosticReport
from ..contracts import FailureCase
from ..contracts import ResearchBrief
from ..contracts import ResearchTicket
from ..contracts import WorkbenchError
from ..runtime.governance import require_approval
from ..targets.workspace import target_context
from .diagnostician import diagnose
from .researcher import run_research


def _write_exclusive(path: Path, content: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(content)


def _save_candidate_snapshot(candidate: CandidatePlan, evolution_root: Path) -> str:
    instructions = candidate.proposal.decision_instructions if candidate.proposal else None
    if not instructions or EVOLUTION_PLACEHOLDER in instructions:
        raise ValueError("decision_instructions must replace <EVOLVE>")
    content_hash = hashlib.sha256(instructions.encode()).hexdigest()
    plan_json = candidate.model_dump_json(indent=2) + "\n"
    plan_hash = hashlib.sha256(plan_json.encode()).hexdigest()
    snapshot_hash = hashlib.sha256(f"{content_hash}:{plan_hash}".encode()).hexdigest()
    candidates_root = evolution_root / "candidates"
    candidates_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = candidates_root / f"candidate-{candidate.case_id}-{snapshot_hash[:16]}"
    directory.mkdir(mode=0o700, exist_ok=False)
    manifest = {
        "version_kind": "file_snapshot",
        "version_id": f"snapshot-{snapshot_hash[:16]}",
        "parent_version": "placeholder-0",
        "status": "pending_review",
        "component": "retrieval_qa.decision_instructions",
        "placeholder": EVOLUTION_PLACEHOLDER,
        "decision_instructions_sha256": content_hash,
        "candidate_plan_sha256": plan_hash,
        "snapshot_sha256": snapshot_hash,
    }
    _write_exclusive(directory / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    _write_exclusive(directory / "candidate_plan.json", plan_json)
    _write_exclusive(directory / "decision_instructions.txt", instructions + "\n")
    return str(directory.relative_to(evolution_root))


def build_specialist_agents(
    *,
    model: BaseChatModel,
    workspace_root: Path,
    evolution_root: Path,
    approvals: dict[str, bool],
    research_tools: dict[str, object] | None,
    middleware: list[object] | None = None,
) -> list[dict]:
    diagnostics: list[BaseTool] = []
    prompts_dir = Path(__file__).parent.parent / "prompts"
    diagnostician_prompt = render_prompt_template(
        load_prompt(prompts_dir, "diagnostician"), case_artifact="Provided in the delegated task."
    )
    researcher_prompt = render_prompt_template(
        load_prompt(prompts_dir, "researcher"), public_ticket="Provided in the delegated task."
    )
    builder_prompt = render_prompt_template(
        load_prompt(prompts_dir, "builder"),
        case_artifact="Provided in the delegated task.",
        diagnostic_report="Provided in the delegated task.",
        research_brief="Optional; provided in the delegated task.",
    )
    research_tool_list: list[BaseTool] = []
    if research_tools:
        search = research_tools.get("search")
        contents = research_tools.get("contents")
        provider = str(research_tools.get("provider", "tavily"))

        @tool("research_public_ticket")
        async def research_public_ticket(ticket_json: str) -> str:
            """Search public Web sources for a validated, approved ResearchTicket only."""
            try:
                require_approval(approvals.get("public_ticket", False), "public research")
                ticket = ResearchTicket.model_validate_json(ticket_json)
                if search is None or contents is None:
                    return "Public search and page reading are not configured."

                async def search_call(query: str) -> str:
                    args = {"question": query} if provider == "tavily" else query
                    return str(await search.ainvoke(args))

                async def read_call(url: str) -> str:
                    args = {"urls": [url]} if provider == "tavily" else [url]
                    return str(await contents.ainvoke(args))

                rendered_prompt = render_prompt_template(
                    researcher_prompt, public_ticket=ticket.model_dump_json(exclude={"case_id"})
                )
                brief = await run_research(
                    ticket, model, search_call, read_call, web_provider=provider, role_prompt=rendered_prompt
                )
                return brief.model_dump_json(indent=2)
            except (ValueError, WorkbenchError) as exc:
                return f"Research rejected ({type(exc).__name__})."

        research_tool_list = [research_public_ticket]

    @tool("diagnose_structural_case")
    async def diagnose_structural_case(case_json: str, workspace_evidence: str = "") -> str:
        """Analyze structural failure evidence and optional source excerpts; return competing hypotheses."""
        try:
            case = FailureCase.model_validate_json(case_json)
            local = await diagnose(case)
            if not workspace_evidence.strip():
                return local.model_dump_json(indent=2)
            response = await model.ainvoke(
                "Refine these hypotheses using only the supplied source excerpt and structural case. "
                "Keep multiple falsifiable hypotheses; do not infer semantic quality. Return JSON matching schema.\n"
                + json.dumps(
                    {
                        "case": case.model_dump(),
                        "local": local.model_dump(),
                        "workspace_evidence": workspace_evidence[:18000],
                        "schema": DiagnosticReport.model_json_schema(),
                    },
                    ensure_ascii=False,
                )
            )
            report = DiagnosticReport.model_validate_json(response.content)
            return report.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Diagnosis rejected ({type(exc).__name__})."

    @tool("save_candidate")
    async def save_candidate(candidate_json: str) -> str:
        """Validate and save a candidate plan as a new private version artifact; never edits target source."""
        try:
            require_approval(approvals.get("share_code", False), "candidate source review")
            candidate = CandidatePlan.model_validate_json(candidate_json)
            return _save_candidate_snapshot(candidate, evolution_root)
        except FileExistsError:
            return "Candidate version already exists; inspect the saved artifact."
        except (ValueError, WorkbenchError, OSError) as exc:
            return f"Candidate rejected ({type(exc).__name__})."

    @tool("read_target_snapshot")
    async def read_target_snapshot() -> str:
        """Read the explicitly approved allowlisted source snapshot for candidate planning."""
        try:
            require_approval(approvals.get("share_code", False), "target source snapshot")
            excerpts = target_context()
            return json.dumps([item.model_dump() for item in excerpts], ensure_ascii=False)
        except WorkbenchError as exc:
            return f"Snapshot denied ({type(exc).__name__})."

    specs = [
        (
            "diagnostician",
            "Investigates target code and tests to return competing falsifiable failure hypotheses.",
            diagnostician_prompt,
            [*diagnostics, diagnose_structural_case],
            DiagnosticReport,
        ),
        (
            "researcher",
            "Explores public methods using only an approved ResearchTicket and returns evidence receipts.",
            researcher_prompt,
            research_tool_list,
            ResearchBrief,
        ),
        (
            "builder",
            "Reads approved source context and proposes a versioned candidate plan for replacing "
            "<EVOLVE> without editing target files.",
            builder_prompt,
            [read_target_snapshot, save_candidate],
            CandidatePlan,
        ),
    ]
    agents: list[CompiledSubAgent] = []
    for name, description, prompt, tools, response_format in specs:
        runnable = create_agent(
            model=model,
            tools=tools,
            system_prompt=prompt,
            response_format=response_format,
            middleware=merge_langchain_middleware(middleware),
            name=f"meta_{name}",
        )
        agents.append(CompiledSubAgent(name=name, description=description, runnable=runnable))
    return agents
