# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded experiment, state, research, and Builder capabilities for the Controller Agent."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from langchain_core.tools import BaseTool
from langchain_core.tools import tool

from robotics_meta_harness.harness.contracts import EVOLUTION_PLACEHOLDER

from ..agents.builder import build_plan
from ..agents.researcher import run_research
from ..contracts import CandidatePlan
from ..contracts import EvolutionAgenda
from ..contracts import FailureCase
from ..contracts import ResearchBrief
from ..contracts import ResearchTicket
from ..contracts import WorkbenchError
from ..memory.case_store import StateStore
from .evaluator import ReviewedQACase
from .evaluator import build_instruction_runners
from .evaluator import run_candidate_trial
from .experiment import run_diagnostic_experiment
from .governance import require_approval
from .snapshots import compare_snapshots
from .snapshots import list_snapshots
from .snapshots import read_snapshot


def build_capability_tools(
    *,
    state_store: StateStore,
    target_context,
    retrieval_url: str,
    builder,
    llm,
    tool_group,
    research_model,
    search,
    contents,
    web_provider: str,
    evolution_root: Path,
    approvals: dict[str, bool],
) -> list[BaseTool]:
    @tool("memory_read")
    async def memory_read() -> str:
        """Read the current minimized evolution snapshot, including hypotheses, outcomes and remaining budgets."""
        return state_store.snapshot().model_dump_json(indent=2)

    @tool("memory_record")
    async def memory_record(event_type: str, summary: str, artifact_id: str, payload_json: str) -> str:
        """Append a minimized JSON event to the case memory; raw traces and manual text must not be stored."""
        if event_type not in {"diagnosis_recorded", "research_recorded", "candidate_recorded", "decision_recorded"}:
            return "Event type is not allowed."
        try:
            payload = json.loads(payload_json)
            if not isinstance(payload, dict) or len(payload_json) > 100_000:
                return "Memory event payload is invalid or too large."
            state_store.append(event_type, event_type, artifact_id, summary[:1200], payload)
        except (ValueError, WorkbenchError) as exc:
            return f"Memory event rejected ({type(exc).__name__})."
        return "Memory event recorded."

    @tool("diagnose_case")
    async def diagnose_case(case_json: str) -> str:
        """Generate local competing failure hypotheses from a structural FailureCase artifact."""
        from ..agents.diagnostician import diagnose
        from ..contracts import FailureCase

        try:
            case = FailureCase.model_validate_json(case_json)
            report = await diagnose(case)
            state_store.record_diagnosis(report)
            return report.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Diagnosis rejected ({type(exc).__name__})."

    @tool("read_approved_target_context")
    async def read_approved_target_context() -> str:
        """Read allowlisted target code excerpts after the caller explicitly approved code sharing."""
        try:
            require_approval(approvals.get("share_code", False), "target code access")
            excerpts = target_context()
            return json.dumps([item.model_dump() for item in excerpts], ensure_ascii=False)
        except WorkbenchError as exc:
            return f"Target context denied: {exc}"

    @tool("build_candidate_plan")
    async def build_candidate_plan(ticket_json: str, brief_json: str, excerpts_json: str) -> str:
        """Build one bounded plan from a public ticket, verified ResearchBrief, and approved target excerpts."""
        from ..targets.workspace import TargetExcerpt

        try:
            require_approval(approvals.get("share_code", False), "candidate planning")
            ticket = ResearchTicket.model_validate_json(ticket_json)
            brief = ResearchBrief.model_validate_json(brief_json)
            excerpts = [TargetExcerpt.model_validate(item) for item in json.loads(excerpts_json)]
            plan = await build_plan(ticket, brief, excerpts, llm)
            state_store.record_candidate(plan.model_dump(mode="json"))
            return plan.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Candidate plan rejected ({type(exc).__name__})."

    @tool("research_public_ticket")
    async def research_public_ticket(ticket_json: str) -> str:
        """Research only an approved public ticket; trace, qrels, local paths and manual text are not accepted."""
        try:
            require_approval(approvals.get("public_ticket", False), "public research")
            ticket = ResearchTicket.model_validate_json(ticket_json)
            if search is None or contents is None or research_model is None:
                return "Public research tools are unavailable."

            async def search_call(query: str) -> str:
                args = {"question": query} if web_provider == "tavily" else query
                return str(await search.ainvoke(args))

            async def read_call(url: str) -> str:
                args = {"urls": [url]} if web_provider == "tavily" else [url]
                return str(await contents.ainvoke(args))

            brief = await run_research(ticket, research_model, search_call, read_call, web_provider=web_provider)
            state_store.record_research(brief)
            return brief.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Public research rejected ({type(exc).__name__})."

    @tool("run_registered_diagnostic")
    async def run_registered_diagnostic(case_json: str, agenda_json: str) -> str:
        """Run an approved registered read-only diagnostic experiment with reviewed case parameters."""

        try:
            require_approval(approvals.get("diagnostic_experiment", False), "diagnostic experiment")
            case = FailureCase.model_validate_json(case_json)
            agenda = EvolutionAgenda.model_validate_json(agenda_json)
            if agenda.search_api_call_budget > state_store.snapshot().remaining_budget.retrieval_calls:
                return "Diagnostic experiment exceeds the remaining retrieval budget."
            report = await run_diagnostic_experiment(case, agenda, retrieval_url=retrieval_url)
            state_store.record_experiment(report)
            return report.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Diagnostic experiment rejected ({type(exc).__name__})."

    @tool("list_candidate_snapshots")
    async def list_candidate_snapshots() -> str:
        """List immutable candidate file snapshots and their lineage metadata."""
        try:
            return json.dumps(list_snapshots(evolution_root), ensure_ascii=False)
        except WorkbenchError as exc:
            return f"Snapshot listing failed ({type(exc).__name__})."

    @tool("read_candidate_snapshot")
    async def read_candidate_snapshot(version_id: str) -> str:
        """Read and verify one immutable candidate snapshot."""
        try:
            snapshot = read_snapshot(evolution_root, version_id)
            return json.dumps(snapshot, ensure_ascii=False)
        except WorkbenchError as exc:
            return f"Snapshot read failed ({type(exc).__name__})."

    @tool("compare_candidate_snapshots")
    async def compare_candidate_snapshots(left_version: str, right_version: str) -> str:
        """Compare two verified candidate snapshots by component and content hashes."""
        try:
            return json.dumps(compare_snapshots(evolution_root, left_version, right_version), ensure_ascii=False)
        except WorkbenchError as exc:
            return f"Snapshot comparison failed ({type(exc).__name__})."

    @tool("run_approved_candidate_trial")
    async def run_approved_candidate_trial(plan_json: str, reviewed_cases_json: str) -> str:
        """Compare baseline and candidate decision instructions on an operator-approved reviewed QA case set."""
        try:
            require_approval(approvals.get("candidate_trial", False), "candidate trial")
            plan = CandidatePlan.model_validate_json(plan_json)
            cases_data = json.loads(reviewed_cases_json)
            cases = [ReviewedQACase.model_validate(item) for item in cases_data]
            instructions = plan.proposal.decision_instructions if plan.proposal else None
            if not instructions or EVOLUTION_PLACEHOLDER in instructions:
                return "Candidate plan must replace the <EVOLVE> decision_instructions placeholder."
            baseline, candidate = await build_instruction_runners(builder, llm, tool_group, instructions)
            version_id = "unmaterialized"
            instruction_hash = hashlib.sha256(instructions.encode()).hexdigest()
            for snapshot in list_snapshots(evolution_root):
                if snapshot.get("version_id") and snapshot.get("snapshot_sha256"):
                    try:
                        materialized = read_snapshot(evolution_root, snapshot["version_id"])
                    except WorkbenchError:
                        continue
                    if materialized["manifest"].get("decision_instructions_sha256") == instruction_hash:
                        version_id = snapshot["version_id"]
                        break
            report = await run_candidate_trial(
                plan.case_id, plan, cases, baseline, candidate, candidate_version_id=version_id
            )
            state_store.record_experiment(report)
            return report.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Candidate trial rejected ({type(exc).__name__})."

    @tool("request_evolution_approval")
    async def request_evolution_approval(capability: str, rationale: str) -> str:
        """Record a request for operator approval; this tool cannot grant approval."""
        if capability not in {
            "public_ticket",
            "share_code",
            "diagnostic_experiment",
            "candidate_trial",
            "publish_candidate",
        }:
            return "Approval capability is not recognized."
        state_store.request_approval(f"{capability}: {rationale[:1000]}")
        return f"Approval requested for {capability}; wait for the operator before proceeding."

    return [
        memory_read,
        memory_record,
        diagnose_case,
        read_approved_target_context,
        build_candidate_plan,
        research_public_ticket,
        run_registered_diagnostic,
        run_approved_candidate_trial,
        list_candidate_snapshots,
        read_candidate_snapshot,
        compare_candidate_snapshots,
        request_evolution_approval,
    ]
