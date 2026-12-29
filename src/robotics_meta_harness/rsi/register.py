# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NAT registration for the minimal SearchEvo-style RSI workflow."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import model_validator

from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.component_ref import FunctionRef
from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig
from robotics_meta_harness.common import load_prompt
from robotics_meta_harness.common import render_prompt_template
from robotics_meta_harness.harness import filesystem_tools
from robotics_meta_harness.harness.assembly import build_agent_loop
from robotics_meta_harness.target_agent.qa_builder.artifacts import output_directory
from robotics_meta_harness.target_agent.retrieval_qa.register import RetrievalQAConfig
from robotics_meta_harness.target_agent.retrieval_qa.register import build_qa_runner_factory

from ..meta_harness.contracts import WorkbenchError
from .evaluator import JudgeVerdict
from .evaluator import build_judge_loop
from .evaluator import evaluate_instructions
from .evaluator import judge_results
from .evaluator import load_dataset
from .evaluator import metric_delta
from .versioning import append_ledger
from .versioning import save_rsi_snapshot
from .versioning import write_private
from .workspace import LAYER_FILES
from .workspace import LAYER_ORDER
from .workspace import LOCKED_LAYERS
from .workspace import changed_layers
from .workspace import initialize_workspace
from .workspace import layer_hashes
from .workspace import layer_instructions
from .workspace import load_active_layers
from .workspace import read_layers


class RsiHarnessConfig(FunctionBaseConfig, name="rsi_harness"):
    """Host-owned budgets and independently configured Evolver, frozen Solver, and Judge."""

    model_config = ConfigDict(extra="forbid")

    evolver_llm: LLMRef
    judge_llm: LLMRef
    solver: RetrievalQAConfig
    practice_dataset: str
    sealed_dataset: str
    output_directory: str = "artifacts_out_meta/rsi"
    evolution_root: str = "artifacts_out_meta"
    max_rounds: int = Field(default=2, ge=1, le=10)
    practice_eval_limit: int = Field(default=3, ge=1, le=10)
    evaluation_timeout_seconds: float = Field(default=1800, gt=0, le=7200)
    evolver_max_tool_calls: int = Field(default=30, ge=1, le=100)
    evolver_max_model_calls: int = Field(default=30, ge=1, le=100)
    evolver_timeout_seconds: float = Field(default=900, gt=0, le=7200)
    judge_timeout_seconds: float = Field(default=120, gt=0, le=7200)

    @model_validator(mode="after")
    def reject_shared_checkpoint(self):
        if self.solver.checkpoint_path is not None:
            raise ValueError("RSI Solver checkpoints must be disabled for zero-cache evaluation")
        return self


class RsiHarnessWorkflowConfig(FunctionBaseConfig, name="rsi_harness_workflow"):
    agent: FunctionRef = Field(default="robotics_rsi")


class RsiRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    session_id: str = Field(default="rsi-session", pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    case_id: str = Field(default="rsi-case", pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    max_rounds: int | None = Field(default=None, ge=1, le=10)


class EvolverResultProcessor:
    """Accept the Evolver's concise final text without imposing a fixed JSON output contract."""

    def process(self, name: str, output: str, state: dict[str, Any]) -> str | None:
        return None

    def parse_answer(self, content: Any, state: dict[str, Any]) -> dict[str, Any] | str:
        if not isinstance(content, str) or not content.strip():
            return "invalid_answer"
        return {"status": "completed", "answer": content.strip()}


def _chmod_workspace(workspace: Path) -> None:
    for filename in LAYER_FILES.values():
        path = workspace / filename
        if path.is_file() and not path.is_symlink():
            os.chmod(path, 0o600)


def _gate_reasons(
    baseline: dict[str, float | int], candidate: dict[str, float | int], changed: list[str]
) -> tuple[str, list[str]]:
    if not changed:
        return "Reject", ["no_layer_changed"]
    if len(changed) > 1:
        return "Reject", ["multiple_primary_layers"]
    if candidate.get("operational_fault_rate", 0) > 0:
        return "Invalidate", ["infrastructure_fault"]
    if candidate.get("tool_usage_failure_rate", 0) > 0:
        return "Reject", ["tool_usage_failure"]
    if candidate.get("reference_citation_recall", 0) <= baseline.get("reference_citation_recall", 0):
        return "Reject", ["no_practice_improvement"]
    for metric in ("answer_success_rate", "answer_contract_rate", "reference_coverage", "citation_validity"):
        if candidate.get(metric, 0) < baseline.get(metric, 0):
            return "Reject", [f"{metric}_regression"]
    return "Accept", ["practice_improved_without_regression"]


class RsiApplication:
    def __init__(self, config: RsiHarnessConfig, builder: Builder):
        self.config = config
        self.builder = builder
        self.evolution_root = Path(config.evolution_root).expanduser().absolute()
        self.practice_cases, self.practice_sha256 = load_dataset(config.practice_dataset)
        self.sealed_cases, self.sealed_sha256 = load_dataset(config.sealed_dataset)
        if (
            self.practice_sha256 == self.sealed_sha256
            or {case.question for case in self.practice_cases} & {case.question for case in self.sealed_cases}
            or {case.case_id for case in self.practice_cases} & {case.case_id for case in self.sealed_cases}
        ):
            raise WorkbenchError("RSI practice and sealed cases must be disjoint")
        self._factory = None
        self._evolver_model = None
        self._judge = None

    async def _prepare(self) -> None:
        if self._factory is not None:
            return
        self._evolver_model = await self.builder.get_llm(
            self.config.evolver_llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN
        )
        judge_model = await self.builder.get_llm(self.config.judge_llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
        self._factory = await build_qa_runner_factory(self.config.solver, self.builder)
        judge_template = load_prompt(Path(__file__).parent / "prompts", "judge")
        judge_prompt = render_prompt_template(
            judge_template, judgment_schema=json.dumps(JudgeVerdict.model_json_schema(), ensure_ascii=False)
        )
        self._judge = build_judge_loop(
            judge_model,
            judge_prompt,
            timeout_seconds=self.config.judge_timeout_seconds,
        )

    def _build_runner(self, instructions: str):
        assert self._factory is not None
        return self._factory(instructions)

    async def _evaluate(self, instructions: str, cases, *, collect_results: bool = False):
        try:
            async with asyncio.timeout(self.config.evaluation_timeout_seconds):
                return await evaluate_instructions(
                    self._build_runner, instructions, cases, collect_results=collect_results
                )
        except TimeoutError as exc:
            raise WorkbenchError("RSI evaluation timed out") from exc

    async def run(self, request: str) -> str:
        try:
            payload = RsiRequest.model_validate_json(request)
        except (TypeError, ValueError) as exc:
            return json.dumps({"status": "error", "error": f"invalid RSI request ({type(exc).__name__})"})
        await self._prepare()
        session_directory = self._session_directory(payload.session_id)
        ledger_path = session_directory / "evolution_ledger.jsonl"
        baseline_version, baseline_layers = load_active_layers(self.evolution_root)
        active_version = baseline_version
        active_layers = dict(baseline_layers)
        active_instructions = layer_instructions(active_layers)
        baseline_practice, _ = await self._evaluate(active_instructions, self.practice_cases)
        active_metrics = baseline_practice["metrics"]
        write_private(
            session_directory / "baseline_practice.json",
            json.dumps(
                {
                    "version": active_version,
                    "evolver_llm": str(self.config.evolver_llm),
                    "solver_llm": str(self.config.solver.llm),
                    "judge_llm": str(self.config.judge_llm),
                    "practice_dataset_sha256": self.practice_sha256,
                    "sealed_dataset_sha256": self.sealed_sha256,
                    **baseline_practice,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        append_ledger(
            ledger_path,
            {
                "event": "baseline_practice",
                "version": active_version,
                "practice_dataset_sha256": self.practice_sha256,
                "sealed_dataset_sha256": self.sealed_sha256,
                "metrics": active_metrics,
                "diagnostic": baseline_practice["diagnostic"],
                "model_roles": {
                    "evolver": str(self.config.evolver_llm),
                    "solver": str(self.config.solver.llm),
                    "judge": str(self.config.judge_llm),
                },
            },
        )
        rounds = min(payload.max_rounds or self.config.max_rounds, self.config.max_rounds)
        evolver_template = load_prompt(Path(__file__).parent / "prompts", "evolver")
        ledger_history: list[dict[str, Any]] = []
        for round_number in range(1, rounds + 1):
            verdict, entry = await self._run_round(
                session_directory=session_directory,
                ledger_path=ledger_path,
                round_number=round_number,
                case_id=payload.case_id,
                session_id=payload.session_id,
                active_version=active_version,
                active_layers=active_layers,
                active_metrics=active_metrics,
                evolver_template=evolver_template,
                ledger_history=ledger_history,
            )
            ledger_history.append(entry)
            if verdict == "Accept":
                active_version = entry["candidate_version"]
                active_metrics = entry["practice"]["candidate"]
                active_layers = read_layers(session_directory / f"round-{round_number:02d}" / "workspace")
        final_version = active_version
        final_layers = active_layers
        final_practice = {"metrics": active_metrics}
        final_sealed, final_results = await self._evaluate(
            layer_instructions(final_layers), self.sealed_cases, collect_results=True
        )
        final_judge = await judge_results(self._judge, self.sealed_cases, final_results)
        if final_version == baseline_version:
            baseline_sealed = final_sealed
            baseline_judge = final_judge
        else:
            baseline_sealed, baseline_results = await self._evaluate(
                layer_instructions(baseline_layers),
                self.sealed_cases,
                collect_results=True,
            )
            baseline_judge = await judge_results(self._judge, self.sealed_cases, baseline_results)
        sealed_verdict = "pass"
        rollback_reason = None
        final_metrics = final_sealed["metrics"]
        baseline_metrics = baseline_sealed["metrics"]
        metric_regressions = [
            metric
            for metric in (
                "reference_citation_recall",
                "answer_success_rate",
                "answer_contract_rate",
                "reference_coverage",
                "citation_validity",
            )
            if final_metrics.get(metric, 0) < baseline_metrics.get(metric, 0)
        ]
        if (
            final_metrics["operational_fault_rate"] > 0
            or baseline_metrics["operational_fault_rate"] > 0
            or final_judge["judge_faults"] > 0
            or baseline_judge["judge_faults"] > 0
        ):
            sealed_verdict = "invalidate"
            rollback_reason = "sealed_evaluation_fault"
        elif metric_regressions or final_judge["judge_accept_rate"] < baseline_judge["judge_accept_rate"]:
            sealed_verdict = "regression"
            rollback_reason = "sealed_validation_regression"
        sealed_entry = {
            "event": "sealed_evaluation",
            "release_protocol": 1,
            "session_id": payload.session_id,
            "case_id": payload.case_id,
            "practice_dataset_sha256": self.practice_sha256,
            "baseline_version": baseline_version,
            "final_version": final_version,
            "sealed_dataset_sha256": self.sealed_sha256,
            "baseline": {"metrics": baseline_sealed["metrics"], "judge": baseline_judge},
            "final": {"metrics": final_sealed["metrics"], "judge": final_judge},
            "verdict": sealed_verdict,
            "reasons": [rollback_reason] if rollback_reason else ["sealed_not_worse_than_baseline"],
            "practice": final_practice["metrics"],
        }
        append_ledger(ledger_path, sealed_entry)
        write_private(
            session_directory / "final_sealed.json", json.dumps(sealed_entry, ensure_ascii=False, indent=2) + "\n"
        )
        result = {
            "status": "completed",
            "baseline_version": baseline_version,
            "final_version": final_version,
            "sealed_verdict": sealed_verdict,
            "ledger": str(ledger_path),
            "round_count": rounds,
            "release_status": "pending_host_approval"
            if final_version != baseline_version and sealed_verdict == "pass"
            else "not_released",
        }
        write_private(session_directory / "result.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        return json.dumps(result, ensure_ascii=False)

    def _session_directory(self, session_id: str) -> Path:
        base = Path(self.config.output_directory).expanduser()
        if any(parent.is_symlink() for parent in (base, *base.parents)):
            raise ValueError("RSI output directory cannot contain symlinks")
        directory = output_directory(base, session_id, reject_symlinks=True)
        if any(directory.iterdir()):
            raise ValueError("RSI session output directory must be empty")
        return directory

    async def _run_round(
        self,
        *,
        session_directory: Path,
        ledger_path: Path,
        round_number: int,
        case_id: str,
        session_id: str,
        active_version: str,
        active_layers: dict[str, str],
        active_metrics: dict[str, float | int],
        evolver_template: str,
        ledger_history: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        round_directory = session_directory / f"round-{round_number:02d}"
        workspace = round_directory / "workspace"
        initialize_workspace(workspace, active_layers)
        evaluations = {"count": 0}

        from langchain_core.tools import tool

        @tool("evaluate_practice")
        async def evaluate_practice() -> str:
            """Evaluate the current workspace on locked practice cases and return only fixed summary metrics."""
            if evaluations["count"] >= self.config.practice_eval_limit:
                return json.dumps({"status": "error", "error": "practice_evaluation_budget_exhausted"})
            evaluations["count"] += 1
            try:
                _chmod_workspace(workspace)
                layers = read_layers(workspace)
                evaluation, _ = await self._evaluate(layer_instructions(layers), self.practice_cases)
            except WorkbenchError:
                return json.dumps({"status": "error", "error": "practice_evaluation_failed"})
            except Exception as exc:  # noqa: BLE001 - fixed category only
                return json.dumps({"status": "error", "error": f"practice_evaluation_failed:{type(exc).__name__}"})
            return json.dumps(
                {
                    "status": "ok",
                    "metrics": evaluation["metrics"],
                    "baseline_metrics": active_metrics,
                    "delta": metric_delta(evaluation["metrics"], active_metrics),
                    "diagnostic": evaluation["diagnostic"],
                    "changed_layers": changed_layers(active_layers, layers),
                },
                ensure_ascii=False,
            )

        practice_tool = evaluate_practice
        evolver_prompt = render_prompt_template(
            evolver_template,
            round_number=round_number,
            active_version=active_version,
            layer_files=json.dumps(LAYER_FILES, ensure_ascii=False),
        )
        tools = [*filesystem_tools(workspace), practice_tool]
        base = self._evolver_components(evolver_prompt, tools)
        evolver = build_agent_loop(
            model=self._evolver_model,
            prompt=evolver_prompt,
            tools=tools,
            components=base,
            max_tool_calls=self.config.evolver_max_tool_calls,
            max_model_calls=self.config.evolver_max_model_calls,
            timeout_seconds=self.config.evolver_timeout_seconds,
        )
        task = {
            "round": round_number,
            "active_version": active_version,
            "locked_layers": list(LOCKED_LAYERS),
            "layer_order": list(LAYER_ORDER),
            "layer_files": LAYER_FILES,
            "practice_baseline": active_metrics,
            "recent_ledger": ledger_history[-4:],
            "practice_evaluation_limit": self.config.practice_eval_limit,
        }
        try:
            outcome = await evolver.run(json.dumps(task, ensure_ascii=False))
        except Exception:  # noqa: BLE001
            outcome = {"status": "error", "termination_reason": "runtime_error"}
        _chmod_workspace(workspace)
        try:
            candidate_layers = read_layers(workspace)
        except WorkbenchError:
            candidate_layers = None
        changed = changed_layers(active_layers, candidate_layers) if candidate_layers is not None else []
        primary_layer = changed[0] if len(changed) == 1 else None
        candidate_version = None
        candidate_practice = None
        diagnostic = None
        practice_delta = None
        verdict, reasons = "Invalidate", ["workspace_invalid"]
        if outcome.get("status") != "completed" or outcome.get("termination_reason") != "submitted":
            verdict, reasons = "Invalidate", ["evolver_incomplete"]
        elif candidate_layers is not None and primary_layer is not None:
            try:
                candidate_version, _ = save_rsi_snapshot(
                    self.evolution_root,
                    case_id=case_id,
                    session_id=session_id,
                    parent_version=active_version,
                    layers=candidate_layers,
                    primary_layer=primary_layer,
                    round_number=round_number,
                )
            except FileExistsError:
                verdict, reasons = "Reject", ["duplicate_candidate"]
            except (OSError, ValueError, WorkbenchError):
                verdict, reasons = "Invalidate", ["snapshot_failed"]
            if candidate_version is not None:
                try:
                    candidate_eval, _ = await self._evaluate(layer_instructions(candidate_layers), self.practice_cases)
                    candidate_practice = candidate_eval["metrics"]
                    diagnostic = candidate_eval["diagnostic"]
                    practice_delta = metric_delta(candidate_practice, active_metrics)
                    verdict, reasons = _gate_reasons(active_metrics, candidate_practice, changed)
                except WorkbenchError:
                    verdict, reasons = "Invalidate", ["evaluation_failed"]
        elif candidate_layers is not None:
            verdict, reasons = _gate_reasons(active_metrics, active_metrics, changed)
        entry = {
            "event": "round",
            "round": round_number,
            "parent_version": active_version,
            "candidate_version": candidate_version,
            "primary_layer": primary_layer,
            "changed_layers": changed,
            "layer_hashes": layer_hashes(candidate_layers) if candidate_layers is not None else None,
            "verdict": verdict,
            "reasons": reasons,
            "practice": {
                "baseline": active_metrics,
                "candidate": candidate_practice,
                "delta": practice_delta,
            },
            "diagnostic": diagnostic,
            "evolver": {
                "status": outcome.get("status", "error"),
                "termination_reason": outcome.get("termination_reason"),
                "model_calls": outcome.get("model_calls", 0),
                "tool_calls": outcome.get("total_tool_calls", outcome.get("tool_calls", 0)),
                "practice_evaluation_calls": evaluations["count"],
            },
        }
        append_ledger(ledger_path, entry)
        write_private(
            round_directory / "round.json",
            json.dumps(entry, ensure_ascii=False, indent=2) + "\n",
        )
        return verdict, entry

    def _evolver_components(self, prompt: str, tools: list[Any]):
        from dataclasses import replace

        from robotics_meta_harness.harness.contracts import HarnessComponents

        base = HarnessComponents.defaults(model=self._evolver_model, prompt=prompt, tools=tools)
        return replace(base, tool_result_processor=EvolverResultProcessor())


@register_function(config_type=RsiHarnessConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def rsi_harness(config: RsiHarnessConfig, builder: Builder):
    app = RsiApplication(config, builder)

    async def run(request: str) -> str:
        try:
            return await app.run(request)
        except (ValueError, OSError, WorkbenchError) as exc:
            return json.dumps({"status": "error", "error": f"RSI failed ({type(exc).__name__})"})

    yield FunctionInfo.from_fn(run, description="SearchEvo-style practice-only harness evolution with a locked judge.")


@register_function(config_type=RsiHarnessWorkflowConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def rsi_harness_workflow(config: RsiHarnessWorkflowConfig, builder: Builder):
    agent = await builder.get_function(config.agent)

    async def run(request: str) -> str:
        return str(await agent.ainvoke(request))

    yield FunctionInfo.from_fn(run, description="Run one SearchEvo-style RSI evolution session.")
