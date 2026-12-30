# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin Deep Agents Meta-Harness shell with Genesis baseline prewarm, /history/, and 3 atomic host tools."""

import asyncio
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from robotics_meta_harness.common.fs import BoundaryError
from robotics_meta_harness.common.fs import digest
from robotics_meta_harness.common.fs import read_regular_json
from robotics_meta_harness.common.fs import write_immutable_json
from robotics_meta_harness.common.fs import write_new
from robotics_meta_harness.dataset.benchmark import FrozenBenchmark
from robotics_meta_harness.evaluation.evaluator import Evaluator
from robotics_meta_harness.experience import mount_experience
from robotics_meta_harness.observability.callbacks import RecoverTools
from robotics_meta_harness.observability.callbacks import TraceCallback
from robotics_meta_harness.runtime.sandbox import CandidateSandbox
from robotics_meta_harness.runtime.sandbox import acquire_sandbox
from robotics_meta_harness.store.session import SessionStore

from .config import MetaHarnessConfig
from .config import SessionRequest


def configuration_digest(config: MetaHarnessConfig) -> str:
    data = config.model_dump(mode="json")
    return digest(json.dumps(data, sort_keys=True).encode())


def _collect_secrets(config: MetaHarnessConfig) -> list[str]:
    secrets = [
        value
        for key, value in os.environ.items()
        if any(token in key.upper() for token in ("API_KEY", "TOKEN", "PASSWORD", "SECRET"))
    ]
    for resource in (config.target, *config.target.model_resources.values()):
        if resource.api_key:
            secrets.append(resource.api_key.get_secret_value())
    return secrets


class CodingSession:
    """Thin Meta-Harness session binding Deep Agents to an isolated Target seed, /history/, and /experience/."""

    def __init__(self, config: MetaHarnessConfig, session_id: str, model: Any, judge: Any):
        SessionRequest(session_id=session_id, task="Initialize session")
        self.config, self.model, self.judge = config, model, judge
        self.session_id = session_id
        self.secrets = _collect_secrets(config)
        self.store = SessionStore(
            config.sessions_root,
            session_id,
            primary_metric=config.evaluation.primary_metric,
            direction=config.evaluation.direction,
            max_snapshot_bytes=config.sandbox.max_snapshot_bytes,
            secrets=self.secrets,
        )
        self.root = self.store.root
        self.journal = self.store.journal

    def freeze_benchmark(self) -> FrozenBenchmark:
        eval_cfg = self.config.evaluation
        return self.store.freeze_benchmark(
            corpus_snapshot=eval_cfg.corpus_snapshot,
            benchmark_manifest=eval_cfg.benchmark_manifest,
            development_dataset=eval_cfg.development_dataset,
            holdout_dataset=eval_cfg.holdout_dataset,
            gate_dataset=eval_cfg.gate_dataset,
        )

    def baseline(self, benchmark: FrozenBenchmark | None = None) -> bytes:
        frozen = benchmark if benchmark is not None else self.freeze_benchmark()
        seed_path = Path(self.config.seed_path) if self.config.seed_path else None
        repository = Path(self.config.repository) if self.config.repository and seed_path is None else None
        return self.store.freeze_baseline(
            seed_path=seed_path,
            repository=repository,
            baseline_ref=self.config.baseline_ref,
            configuration_digest=configuration_digest(self.config),
            benchmark_manifest_digest=frozen.manifest_digest,
        )

    async def run(self, request: SessionRequest) -> dict[str, Any]:
        if request.session_id != self.session_id:
            raise BoundaryError("request session ID does not match this session")
        with self.store.lock():
            return await self._run(request)

    async def _maybe_prewarm_baseline(self, evaluator: Evaluator, baseline_bytes: bytes) -> None:
        """Genesis (gen-0): populate /history/baseline/ and /history/frontier.json before Turn 1."""
        if not self.config.prewarm_baseline:
            return
        if (self.store.index_dir / "baseline/summary.json").is_file():
            return
        baseline_report, _ = await evaluator.run(baseline_bytes)
        evaluator.baseline_development = baseline_report
        self.store.record_baseline_report(baseline_report)
        self.journal.append("baseline.prewarmed", baseline_digest=digest(baseline_bytes))

    async def _run(self, request: SessionRequest) -> dict[str, Any]:
        self.store.ensure_unsealed()
        benchmark = self.freeze_benchmark()
        baseline_bytes = self.baseline(benchmark)
        baseline_id = digest(baseline_bytes)
        evaluator = await asyncio.to_thread(
            Evaluator,
            self.config,
            self.root,
            baseline_bytes,
            self.judge,
            self.secrets,
            benchmark=benchmark,
        )
        sandbox = None
        start = time.monotonic()
        trace = TraceCallback(self.journal)
        run_id = uuid.uuid4().hex
        try:
            sandbox = await acquire_sandbox(
                CandidateSandbox,
                self.root / "candidate",
                baseline_bytes,
                self.config.sandbox,
                target=self.config.target,
                journal=self.journal,
                resume=(self.root / "candidate/service-lease.json").exists(),
            )
            await self._maybe_prewarm_baseline(evaluator, baseline_bytes)

            @tool
            async def evaluate_snapshot(note: str = "") -> str:
                """Freeze and evaluate the current candidate on Development, updating /history/."""
                snapshot = await asyncio.to_thread(sandbox.snapshot)
                snapshot_id = await asyncio.to_thread(self.store.save_snapshot, snapshot)
                noise_band, stable_ids = self.store.latest_calibration()
                comparison, directory = await evaluator.development_evaluation(
                    snapshot, noise_band=noise_band, stable_pass_ids=stable_ids
                )
                if comparison["snapshot_digest"] != snapshot_id:
                    raise BoundaryError("trusted evaluation snapshot identity mismatch")
                if evaluator.baseline_development is not None:
                    self.store.record_baseline_report(evaluator.baseline_development)
                report_path = directory / "report.json"
                report = read_regular_json(report_path, "evaluation report") if report_path.is_file() else None
                paths = self.store.record_evaluation(
                    directory.name,
                    {"baseline_digest": baseline_id, "evaluation_context": evaluator.environment, **comparison},
                    report=report,
                    snapshot_bytes=snapshot,
                    note=note,
                )
                return json.dumps(
                    {
                        "experiment_id": directory.name,
                        "snapshot_digest": snapshot_id,
                        "short_id": snapshot_id[:12],
                        "verdict": comparison.get("verdict"),
                        "baseline": comparison.get("baseline"),
                        "candidate": comparison.get("candidate"),
                        "case_outcomes": comparison.get("case_outcomes"),
                        "noise_band": comparison.get("noise_band", 0.0),
                        "history_paths": {
                            **paths,
                            "frontier": "/history/frontier.json",
                            "history": "/history/history.json",
                        },
                    }
                )

            @tool
            async def replicate_snapshot(snapshot_id: str | None = None) -> str:
                """Run fresh multi-round Development replications on current workspace or a saved snapshot/short_id."""
                if snapshot_id is None:
                    snapshot = await asyncio.to_thread(sandbox.snapshot)
                    await asyncio.to_thread(self.store.save_snapshot, snapshot)
                else:
                    _, snapshot = await asyncio.to_thread(self.store.resolve_snapshot, snapshot_id)
                replication = await evaluator.replicate_development(snapshot)
                self.store.record_replication(replication, snapshot_bytes=snapshot)
                return json.dumps(
                    {
                        key: replication.get(key)
                        for key in (
                            "replication_id",
                            "snapshot_digest",
                            "complete",
                            "replication_count",
                            "completed_count",
                            "failed_count",
                            "scores",
                            "mean",
                            "standard_deviation",
                            "mean_delta",
                            "noise_band",
                            "stable_pass_regressions",
                            "verdict",
                            "classification_counts",
                            "fluctuation_count",
                        )
                    }
                )

            @tool
            async def checkout_snapshot(snapshot_id: str, mode: str = "scratch") -> str:
                """Stage a saved snapshot ('baseline', SHA-256, or short_id) into /scratch or /workspace/repo."""
                resolved_id, snapshot = await asyncio.to_thread(self.store.resolve_snapshot, snapshot_id)
                short = "baseline" if snapshot_id.strip() == "baseline" else resolved_id[:12]
                destination = await asyncio.to_thread(sandbox.stage_snapshot, snapshot, short_id=short, mode=mode)
                self.journal.append("snapshot.checked_out", snapshot_digest=resolved_id, mode=mode)
                return json.dumps(
                    {
                        "snapshot_digest": resolved_id,
                        "short_id": resolved_id[:12],
                        "mode": mode,
                        "destination": destination,
                    }
                )

            checkpoint = self.root / "checkpoint.sqlite"
            if checkpoint.is_symlink():
                raise BoundaryError("checkpoint cannot be a symlink")
            if not checkpoint.exists():
                write_new(checkpoint, b"")

            routes: dict[str, Any] = {"/history/": self.store.history_backend()}
            skills = list(self.config.skills)
            memory = list(self.config.memory)
            experience = mount_experience(self.store.sessions_root, enabled=self.config.enable_experience)
            if experience is not None:
                routes["/experience/"] = experience
                skills = ["/experience/skills/", *skills]
                memory = ["/experience/AGENTS.md", *memory]

            backend = CompositeBackend(default=sandbox, routes=routes)
            async with AsyncSqliteSaver.from_conn_string(str(checkpoint)) as saver:
                agent = create_deep_agent(
                    model=self.model,
                    backend=backend,
                    checkpointer=saver,
                    tools=[evaluate_snapshot, replicate_snapshot, checkout_snapshot],
                    system_prompt=Path(__file__).with_name("prompts").joinpath("coding.j2").read_text(),
                    middleware=[RecoverTools(self.journal)],
                    skills=skills,
                    memory=memory,
                    name="harness_optimizer",
                )
                graph_config = {
                    "configurable": {"thread_id": self.session_id},
                    "recursion_limit": self.config.recursion_limit,
                    "callbacks": [trace],
                }
                state = await agent.aget_state(graph_config)
                checkpoint_id = (state.config or {}).get("configurable", {}).get("checkpoint_id")
                if request.task is None and not state.next:
                    if not checkpoint_id or self.store.checkpoint_delivered(checkpoint_id):
                        raise BoundaryError(
                            "there is no interrupted graph or unfinished delivery to resume; supply a task"
                        )
                    result = state.values
                else:
                    graph_input = {"messages": [{"role": "user", "content": request.task}]} if request.task else None
                    result = await agent.ainvoke(graph_input, config=graph_config, durability="sync")
                    state = await agent.aget_state(graph_config)
                    checkpoint_id = (state.config or {}).get("configurable", {}).get("checkpoint_id")

                snapshot = await asyncio.to_thread(sandbox.snapshot)
                snapshot_id = await asyncio.to_thread(self.store.save_snapshot, snapshot)
                delivery = self.store.delivery(
                    run_id, snapshot_id, baseline_digest=baseline_id, checkpoint_id=checkpoint_id
                )
                last = result.get("messages", [])[-1:]
                answer = last[0].content if last else ""
                outcome = {
                    "status": "completed",
                    "snapshot_id": snapshot_id,
                    "delivery": delivery,
                    "delivery_manifest": str(self.store.deliveries / f"{run_id}.json"),
                    "answer": answer,
                    "release_status": "not_released",
                    "sandbox_runtime": getattr(sandbox, "runtime_identity", {}),
                }
        except BaseException as exc:
            self.journal.append("session.interrupted", error_type=type(exc).__name__, run_id=run_id)
            raise
        finally:
            try:
                if sandbox is not None:
                    await asyncio.to_thread(sandbox.close)
            finally:
                self.journal.append(
                    "session.usage",
                    run_id=run_id,
                    model_calls=trace.model_calls,
                    tool_calls=trace.tool_calls,
                    tokens=trace.tokens,
                    elapsed_seconds=round(time.monotonic() - start, 3),
                )
        write_immutable_json(
            self.root / f"result-{run_id}.json",
            {key: value for key, value in outcome.items() if key != "answer"},
        )
        return self.journal.redact(outcome)
