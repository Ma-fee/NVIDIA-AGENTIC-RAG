# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layer 4: Pure isolated evaluator orchestrating runtime workers, diagnostics, gate, and replication."""

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any

from robotics_meta_harness.common.fs import BoundaryError
from robotics_meta_harness.common.fs import Journal
from robotics_meta_harness.common.fs import digest
from robotics_meta_harness.common.fs import private_directory
from robotics_meta_harness.common.fs import write_immutable_json
from robotics_meta_harness.common.fs import write_new
from robotics_meta_harness.common.fs import write_or_verify_immutable
from robotics_meta_harness.common.snapshot import dependency_identity
from robotics_meta_harness.dataset.benchmark import FrozenBenchmark
from robotics_meta_harness.dataset.manifest import validate_published_benchmark
from robotics_meta_harness.runtime.config import SandboxConfig
from robotics_meta_harness.runtime.config import TargetAccess
from robotics_meta_harness.runtime.sandbox import CandidateSandbox
from robotics_meta_harness.runtime.sandbox import acquire_sandbox

from .config import QUALITY
from .config import EvaluationConfig
from .diagnostics import compact_case_diagnostics
from .diagnostics import compare_case_outcomes
from .diagnostics import empty_diagnostics
from .diagnostics import finalize_case_diagnostics
from .diagnostics import parse_candidate_diagnostics
from .gate import acceptance
from .gate import aggregate
from .replication import run_replication
from .task import CandidateTaskError
from .task import RetrievalQATask


class Evaluator:
    """Trusted measurement of frozen candidate bytes, completely decoupled from Meta agent orchestration."""

    def __init__(
        self,
        config: Any,
        root: Path,
        baseline: bytes,
        judge: Any,
        secrets: list[str] | tuple[str, ...] = (),
        *,
        task: Any = None,
        benchmark: FrozenBenchmark | None = None,
        sandbox_config: SandboxConfig | None = None,
        target_access: TargetAccess | None = None,
    ):
        self.config = config
        self.eval_config: EvaluationConfig = config.evaluation if hasattr(config, "evaluation") else config
        self.sandbox_config: SandboxConfig = (
            sandbox_config if sandbox_config is not None else getattr(config, "sandbox", SandboxConfig())
        )
        raw_target: TargetAccess = target_access if target_access is not None else config.target
        self.target = raw_target.model_copy(update={"retrieval_url": None})
        self.baseline = baseline
        self.secrets = list(secrets)
        self.benchmark = (
            benchmark
            if benchmark is not None
            else FrozenBenchmark.load(
                corpus_snapshot=self.eval_config.corpus_snapshot,
                benchmark_manifest=self.eval_config.benchmark_manifest,
                development_dataset=self.eval_config.development_dataset,
                holdout_dataset=self.eval_config.holdout_dataset,
                gate_dataset=self.eval_config.gate_dataset,
                task=task,
            )
        )
        self.corpus = self.benchmark.corpus
        self.corpus_digest = self.benchmark.corpus_digest
        self.manifest_digest = self.benchmark.manifest_digest
        self.task = task if task is not None else RetrievalQATask(self.corpus, judge)
        self.development = list(self.benchmark.development)
        self.development_hash = self.benchmark.development_digest
        self.holdout = list(self.benchmark.holdout)
        self.holdout_hash = self.benchmark.holdout_digest
        self.root = private_directory(root / "evaluations")
        self.baseline_development: dict[str, Any] | None = None

        model_resources = {alias: model.model for alias, model in self.target.model_resources.items()}
        config_payload = config.model_dump(mode="json") if hasattr(config, "model_dump") else {}
        self.environment = {
            "model_versions": {**model_resources, "host-pinned": self.target.model},
            "judge_version": getattr(judge, "model_name", None),
            "corpus_digest": self.corpus_digest,
            "benchmark_manifest_digest": self.manifest_digest,
            "evaluator_digest": digest(Path(__file__).read_bytes()),
            "configuration_digest": digest(json.dumps(config_payload, sort_keys=True).encode()),
        }
        encoded = json.dumps(self.environment, sort_keys=True).encode()
        try:
            write_or_verify_immutable(self.root / "environment.json", encoded, "trusted evaluation environment")
        except BoundaryError as exc:
            raise BoundaryError("trusted evaluation environment changed; create a new session") from exc

    async def run_case(self, snapshot: bytes, case, root: Path) -> dict[str, Any]:
        journal = Journal(root / "trace.jsonl", self.secrets)
        sandbox = gateway = None
        result: dict[str, Any] = {
            "case_id": case.case_id,
            "group": case.group,
            "contract": False,
            "accepted": False,
            "task_success": False,
            "fault": False,
            "error_category": None,
            "diagnostics": empty_diagnostics(),
        }
        started = time.monotonic()
        try:
            sandbox = await acquire_sandbox(
                CandidateSandbox,
                root / "sandbox",
                snapshot,
                self.sandbox_config,
                target=self.target,
                journal=journal,
                role="evaluation",
            )
            gateway = sandbox.gateway
            runtime = getattr(sandbox, "runtime_identity", {})
            if runtime.get("corpus_digest") != self.corpus_digest:
                raise BoundaryError("trusted evaluator and worker corpus identity differ")
            result["sandbox_runtime"] = runtime
            outcome = await sandbox.aexecute(
                self.eval_config.command + " 2>/scratch/target.stderr",
                timeout=self.eval_config.case_timeout,
                input_data=self.task.request(case),
            )
            result["latency_seconds"] = round(time.monotonic() - started, 6)
            result["diagnostics"]["runtime_observed"].update(
                {
                    "exit_code": outcome.exit_code,
                    "truncated": bool(outcome.truncated),
                    "execution": (
                        "timeout"
                        if outcome.exit_code == 124
                        else "truncated"
                        if outcome.truncated
                        else "nonzero_exit"
                        if outcome.exit_code != 0
                        else "completed"
                    ),
                }
            )
            result["diagnostics"]["candidate_reported"] = parse_candidate_diagnostics(
                outcome.output, tuple(case.reference_chunk_ids)
            )
            journal.append("target.completed", exit_code=outcome.exit_code, truncated=outcome.truncated)
            if outcome.exit_code != 0 or outcome.truncated:
                raise CandidateTaskError("candidate execution failed")
            try:
                await self.task.measure(case, outcome.output, result)
            except CandidateTaskError:
                result["diagnostics"]["candidate_reported"].setdefault("protocol", "invalid_answer")
                raise
        except CandidateTaskError:
            result["error_category"] = "task_failure"
        except Exception:  # noqa: BLE001
            result["error_category"] = "evaluation_error"
            result["fault"] = True
        finally:
            if sandbox is not None:
                try:
                    await asyncio.to_thread(sandbox.close)
                except Exception:  # noqa: BLE001
                    result["error_category"] = "evaluation_error"
                    result["fault"] = True
            if gateway:
                if gateway.violations:
                    result.update(error_category="boundary_violation", fault=True)
                elif gateway.faults and result["error_category"] == "task_failure":
                    result.update(error_category="provider_failure", fault=True)
                elif gateway.faults and result["error_category"] is None:
                    result["recovered_provider_errors"] = gateway.faults
                result["model_calls"] = getattr(gateway, "model_calls", 0)
                result["model_usage_reports"] = getattr(gateway, "usage_reports", 0)
                result["tokens"] = getattr(gateway, "tokens", {})
                result["token_usage_reports"] = getattr(gateway, "token_usage_reports", {})
                result["estimated_cost_usd"] = getattr(gateway, "estimated_cost_usd", 0.0)
                result["priced_reports"] = getattr(gateway, "priced_reports", 0)
                result["diagnostics"]["runtime_observed"].update(
                    {
                        "model_calls": result["model_calls"],
                        "model_usage_reports": result["model_usage_reports"],
                        "tokens": result["tokens"],
                        "estimated_cost_usd": result["estimated_cost_usd"],
                    }
                )
            if result["fault"]:
                result["accepted"] = False
            result.setdefault("latency_seconds", round(time.monotonic() - started, 6))
            result["diagnostics"]["runtime_observed"]["latency_seconds"] = result["latency_seconds"]
            journal.append("evaluation.completed", error_category=result["error_category"])
        finalize_case_diagnostics(result)
        return result

    def _verify_manifest_unchanged(self, message: str = "published benchmark manifest changed") -> None:
        current = validate_published_benchmark(self.benchmark.manifest_path, corpus=self.corpus)
        if current["manifest_digest"] != self.manifest_digest:
            raise BoundaryError(message)

    async def run(
        self, snapshot: bytes, *, sealed: bool = False, split: str | None = None
    ) -> tuple[dict[str, Any], Path]:
        """Execute a frozen snapshot on an immutable benchmark split."""
        selected_split = split if split is not None else ("holdout" if sealed else "development")
        self._verify_manifest_unchanged()
        cases, split_digest = self.benchmark.cases_for(selected_split)
        directory = private_directory(self.root / f"{selected_split}-{uuid.uuid4().hex}")
        write_new(directory / "candidate.tar", snapshot)
        semaphore = asyncio.Semaphore(self.eval_config.max_concurrency)

        async def _guarded(index: int, case) -> dict[str, Any]:
            async with semaphore:
                return await self.run_case(snapshot, case, private_directory(directory / f"case-{index:06d}"))

        if self.eval_config.max_concurrency == 1:
            results = [await _guarded(index, case) for index, case in enumerate(cases)]
        else:
            results = list(await asyncio.gather(*(_guarded(index, case) for index, case in enumerate(cases))))

        self._verify_manifest_unchanged("published benchmark manifest changed during evaluation")
        metrics = aggregate(results)
        metrics["groups"] = {
            group: aggregate([item for item in results if item["group"] == group])
            for group in sorted({item["group"] for item in results})
        }
        report = {
            "split": selected_split,
            "snapshot_digest": digest(snapshot),
            "baseline_digest": digest(self.baseline),
            "dataset_digest": split_digest,
            "benchmark_manifest_digest": self.manifest_digest,
            "environment": {**self.environment, "dependency_locks": dependency_identity(snapshot)},
            "metrics": metrics,
            "cases": results,
        }
        write_immutable_json(directory / "report.json", report)
        return report, directory

    async def replicate_development(self, snapshot: bytes, repetitions: int | None = None) -> dict[str, Any]:
        return await run_replication(
            lambda snap: self.run(snap, sealed=False),
            baseline=self.baseline,
            snapshot=snapshot,
            case_ids=[case.case_id for case in self.development],
            config=self.eval_config,
            environment=self.environment,
            dataset_digest=self.development_hash,
            corpus_digest=self.corpus_digest,
            manifest_digest=self.manifest_digest,
            repetitions=repetitions,
        )

    async def development_evaluation(
        self,
        snapshot: bytes,
        *,
        noise_band: float = 0.0,
        stable_pass_ids: set[str] | frozenset[str] = frozenset(),
    ) -> tuple[dict[str, Any], Path]:
        if self.baseline_development is None:
            self.baseline_development, _ = await self.run(self.baseline)
        candidate, directory = await self.run(snapshot)
        comparison = self.compare(
            self.baseline_development,
            candidate,
            noise_band=noise_band,
            stable_pass_ids=stable_pass_ids,
        )
        write_immutable_json(directory / "comparison.json", comparison)
        return comparison, directory

    def compare(
        self,
        baseline: dict[str, Any],
        candidate: dict[str, Any],
        *,
        noise_band: float = 0.0,
        stable_pass_ids: set[str] | frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        def runtime_ids(report: dict[str, Any]):
            return {
                (runtime.get("image_id"), runtime.get("configuration_digest"))
                for case in report["cases"]
                if (runtime := case.get("sandbox_runtime")) is not None
            }

        case_delta = compare_case_outcomes(baseline, candidate, stable_pass_ids=stable_pass_ids)
        valid_runtime = (
            self.corpus_digest is not None
            and runtime_ids(baseline) == runtime_ids(candidate)
            and len(runtime_ids(candidate)) == 1
        )
        return {
            "baseline": baseline["metrics"],
            "candidate": candidate["metrics"],
            "snapshot_digest": candidate["snapshot_digest"],
            "dataset_digest": candidate["dataset_digest"],
            "corpus_digest": self.corpus_digest,
            "benchmark_manifest_digest": self.manifest_digest,
            "noise_band": noise_band,
            "case_outcomes": case_delta,
            "diagnostics": {
                "baseline": compact_case_diagnostics(baseline),
                "candidate": compact_case_diagnostics(candidate),
            },
            "verdict": (
                acceptance(
                    baseline["metrics"],
                    candidate["metrics"],
                    self.eval_config,
                    noise_band=noise_band,
                    stable_pass_regressions=case_delta["stable_pass_regression_count"],
                )
                if valid_runtime
                else "invalidate"
            ),
        }

    async def host_holdout(self, snapshot: bytes, *, approve: bool = False) -> dict[str, Any]:
        """Host only; records a decision on sealed holdout without deploying or modifying serving state."""
        baseline, _ = await self.run(self.baseline, sealed=True)
        candidate, directory = await self.run(snapshot, sealed=True)
        comparison = self.compare(baseline, candidate)
        decision = {
            **comparison,
            "host_approved": approve is True and comparison["verdict"] == "eligible_for_host_review",
            "release_status": "not_released",
        }
        write_immutable_json(directory / "host_review.json", decision)
        return decision


__all__ = [
    "CandidateTaskError",
    "EvaluationConfig",
    "Evaluator",
    "QUALITY",
    "RetrievalQATask",
    "acceptance",
    "aggregate",
]
