# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deep Agents owns the agent loop; this host owns code and evaluation boundaries."""

import asyncio
import fcntl
import json
import os
import time
import uuid
from itertools import islice
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend
from deepagents.backends import FilesystemBackend
from langchain.agents.middleware import AgentMiddleware
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.common.storage import digest
from robotics_meta_harness.common.storage import private_directory
from robotics_meta_harness.common.storage import write_new
from robotics_meta_harness.dataset.manifest import validate_published_benchmark
from robotics_meta_harness.evaluation.evaluator import Evaluator

from .artifacts import Journal
from .artifacts import git_snapshot
from .config import MetaHarnessConfig
from .config import SessionRequest
from .lineage import CandidateLineage
from .sandbox import CandidateSandbox
from .sandbox import acquire_sandbox


class RecoverTools(AgentMiddleware):
    """Ordinary tool failures are observations, not a business-level terminal state."""

    def __init__(self, journal: Journal):
        self.journal = journal

    async def awrap_tool_call(self, request, handler):
        try:
            return await handler(request)
        except BoundaryError:
            raise
        except Exception:  # noqa: BLE001 - tool exceptions can contain secrets and provider details
            self.journal.append("tool.recoverable_error")
            return ToolMessage(
                content="Tool failed. Check its arguments or choose another tool.",
                tool_call_id=request.tool_call["id"],
                status="error",
            )


class TraceCallback(BaseCallbackHandler):
    """Record resource use without persisting messages, command arguments, or provider errors."""

    def __init__(self, journal: Journal):
        self.journal = journal
        self.model_calls = 0
        self.tool_calls = 0
        self.tokens: dict[str, int] = {}

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.model_calls += 1
        self.journal.append("model.request")

    def on_llm_end(self, response, **kwargs):
        for batch in response.generations:
            for generation in batch:
                message = getattr(generation, "message", None)
                if message is not None:
                    self.journal.append("model.response")
                    for key, value in (getattr(message, "usage_metadata", None) or {}).items():
                        if isinstance(value, int):
                            self.tokens[key] = self.tokens.get(key, 0) + value

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.tool_calls += 1
        self.journal.append("tool.request")

    def on_tool_end(self, output, **kwargs):
        self.journal.append("tool.response")

    def on_llm_error(self, error, **kwargs):
        self.journal.append("model.error")

    def on_tool_error(self, error, **kwargs):
        self.journal.append("tool.error")


def configuration_digest(config: MetaHarnessConfig) -> str:
    # Secret values are neither persisted nor included in the fingerprint.
    data = config.model_dump(mode="json")
    return digest(json.dumps(data, sort_keys=True).encode())


class CodingSession:
    def __init__(self, config: MetaHarnessConfig, session_id: str, model: Any, judge: Any):
        SessionRequest(session_id=session_id, task="Initialize session")
        self.config, self.model, self.judge = config, model, judge
        self.sessions = private_directory(Path(config.sessions_root))
        self.root = private_directory(self.sessions / session_id)
        self.session_id = session_id
        self.secrets = [
            v for k, v in os.environ.items() if any(s in k.upper() for s in ("API_KEY", "TOKEN", "PASSWORD", "SECRET"))
        ]
        for resource in (config.target, *config.target.model_resources.values()):
            if resource.api_key:
                self.secrets.append(resource.api_key.get_secret_value())
        self.journal = Journal(self.root / "observations.jsonl", self.secrets)
        self.history = Journal(self.sessions / "experiments.jsonl", self.secrets)
        self.lineage = CandidateLineage(
            self.root, primary_metric=config.evaluation.primary_metric, direction=config.evaluation.direction
        )

    def save_snapshot(self, snapshot: bytes) -> str:
        identity = digest(snapshot)
        path = private_directory(self.root / "snapshots") / f"{identity}.tar"
        if path.is_symlink():
            raise BoundaryError("candidate snapshot cannot be a symlink")
        if path.exists():
            if digest(path.read_bytes()) != identity:
                raise BoundaryError("saved candidate snapshot identity mismatch")
        else:
            write_new(path, snapshot)
        return identity

    def baseline(self) -> bytes:
        manifest = self.root / "session.json"
        benchmark = self.root / "benchmark-manifest.json"
        if benchmark.is_symlink() or not benchmark.is_file():
            raise BoundaryError("evaluation manifest must be frozen before baseline")
        benchmark_digest = digest(benchmark.read_bytes())
        fingerprint = configuration_digest(self.config)
        if manifest.exists():
            if manifest.is_symlink() or (self.root / "baseline.tar").is_symlink():
                raise BoundaryError("session metadata cannot be a symlink")
            stored = json.loads(manifest.read_text())
            data = (self.root / "baseline.tar").read_bytes()
            if (
                stored.get("configuration_digest") != fingerprint
                or stored.get("baseline_digest") != digest(data)
                or stored.get("benchmark_manifest_digest") != benchmark_digest
            ):
                raise BoundaryError("session configuration or baseline changed; create a new session")
            return data
        revision, data = git_snapshot(Path(self.config.repository).expanduser(), self.config.baseline_ref)
        write_new(self.root / "baseline.tar", data)
        write_new(
            manifest,
            json.dumps(
                {
                    "revision": revision,
                    "baseline_digest": digest(data),
                    "configuration_digest": fingerprint,
                    "benchmark_manifest_digest": benchmark_digest,
                },
                indent=2,
            ).encode(),
        )
        return data

    async def run(self, request: SessionRequest) -> dict[str, Any]:
        if request.session_id != self.session_id:
            raise BoundaryError("request session ID does not match this session")
        lock_fd = os.open(self.root / "session.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(lock_fd, "rb+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise BoundaryError("session is already running") from exc
            return await self._run(request)

    def freeze_evaluation(self) -> MetaHarnessConfig:
        """Freeze and validate the host-published benchmark before any candidate runs."""
        evaluation = self.config.evaluation
        if not evaluation.corpus_snapshot:
            raise BoundaryError("formal evaluation requires an immutable corpus snapshot")
        if not evaluation.benchmark_manifest:
            raise BoundaryError("formal evaluation requires a published benchmark manifest")
        source_manifest = Path(evaluation.benchmark_manifest).expanduser().absolute()
        corpus = Path(evaluation.corpus_snapshot).expanduser()
        published = validate_published_benchmark(source_manifest, corpus=corpus)
        manifest_destination = self.root / "benchmark-manifest.json"
        manifest_raw = source_manifest.read_bytes()
        if digest(manifest_raw) != published["manifest_digest"]:
            raise BoundaryError("benchmark manifest changed during validation")
        if manifest_destination.is_symlink():
            raise BoundaryError("session benchmark manifest cannot be a symlink")
        if manifest_destination.exists():
            if manifest_destination.read_bytes() != manifest_raw:
                raise BoundaryError("benchmark manifest changed; create a new session")
        else:
            write_new(manifest_destination, manifest_raw)
        for name, source in (("development", evaluation.development_dataset), ("holdout", evaluation.holdout_dataset)):
            destination = self.root / f"{name}.json"
            raw = Path(source).expanduser().read_bytes()
            if destination.is_symlink():
                raise BoundaryError("session dataset cannot be a symlink")
            if destination.exists():
                if destination.read_bytes() != raw:
                    raise BoundaryError("evaluation dataset changed; create a new session")
            else:
                write_new(destination, raw)
        frozen = self.config.model_copy(
            update={
                "evaluation": evaluation.model_copy(
                    update={
                        "development_dataset": str(self.root / "development.json"),
                        "holdout_dataset": str(self.root / "holdout.json"),
                        "benchmark_manifest": str(manifest_destination),
                    }
                )
            }
        )
        published = validate_published_benchmark(manifest_destination, corpus=corpus)
        if published["manifest_digest"] != digest(manifest_destination.read_bytes()):
            raise BoundaryError("frozen benchmark manifest changed during copying")
        if published["split_digests"]["development"] != digest((self.root / "development.json").read_bytes()):
            raise BoundaryError("development dataset does not match published benchmark")
        if published["split_digests"]["holdout"] != digest((self.root / "holdout.json").read_bytes()):
            raise BoundaryError("holdout dataset does not match published benchmark")
        return frozen

    async def _run(self, request: SessionRequest) -> dict[str, Any]:
        if (self.root / "sealed.json").exists():
            raise BoundaryError("holdout has been opened; this optimization session is permanently sealed")
        frozen_evaluation = self.freeze_evaluation()
        baseline = self.baseline()
        evaluator = await asyncio.to_thread(Evaluator, frozen_evaluation, self.root, baseline, self.judge, self.secrets)
        sandbox = None
        start = time.monotonic()
        trace = TraceCallback(self.journal)
        run_id = uuid.uuid4().hex
        try:
            sandbox = await acquire_sandbox(
                CandidateSandbox,
                self.root / "candidate",
                baseline,
                self.config.sandbox,
                target=self.config.target,
                journal=self.journal,
                resume=(self.root / "candidate/service-lease.json").exists(),
            )

            @tool
            async def evaluate_development() -> str:
                """Evaluate a frozen snapshot of the current candidate against the host's development baseline.

                No iteration limit. Measurement summaries are copied to /scratch/evaluations/.
                This does not run holdout, approve or publish anything.
                """
                snapshot = await asyncio.to_thread(sandbox.snapshot)
                snapshot_id = await asyncio.to_thread(self.save_snapshot, snapshot)
                comparison, directory = await evaluator.development_evaluation(snapshot)
                if comparison["snapshot_digest"] != snapshot_id:
                    raise BoundaryError("trusted evaluation snapshot identity mismatch")
                files = []
                for path in (directory / "report.json", directory / "comparison.json"):
                    if path.is_file() and not path.is_symlink():
                        files.append(
                            (f"/scratch/evaluations/{directory.name}/{path.relative_to(directory)}", path.read_bytes())
                        )
                self.lineage.record(
                    directory.name,
                    {"baseline_digest": digest(baseline), "evaluation_context": evaluator.environment, **comparison},
                )
                self.journal.append("development.evaluated", experiment_id=directory.name, snapshot_digest=snapshot_id)
                self.history.append(
                    "development.evaluated",
                    session_id=self.session_id,
                    experiment_id=directory.name,
                    baseline_digest=digest(baseline),
                    **comparison,
                )
                # Observation transfer is not a safety violation; persist results before attempting it.
                transfers = await asyncio.to_thread(sandbox.upload_files, files)
                exported = len(transfers) == len(files) and all(not item.error for item in transfers)
                return json.dumps(
                    {
                        **comparison,
                        "experiment_id": directory.name,
                        "artifacts": f"/scratch/evaluations/{directory.name}" if exported else None,
                        "observation_export_status": "complete" if exported else "failed",
                    }
                )

            @tool
            async def replicate_development(snapshot_id: str | None = None) -> str:
                """Independently re-evaluate the current or selected saved snapshot on Development.

                Default repetitions come from the host configuration (three). Every invocation starts
                fresh host evaluation runs; cached single-run scores are not reused. This never opens
                Holdout and records failures as well as low scores in the private lineage.
                """
                if snapshot_id is None:
                    snapshot = await asyncio.to_thread(sandbox.snapshot)
                else:
                    if len(snapshot_id) != 64 or any(c not in "0123456789abcdef" for c in snapshot_id):
                        raise BoundaryError("snapshot ID is invalid")
                    path = self.root / "snapshots" / f"{snapshot_id}.tar"
                    if path.is_symlink() or not path.is_file():
                        raise BoundaryError("selected snapshot is unavailable")
                    snapshot = path.read_bytes()
                    if digest(snapshot) != snapshot_id:
                        raise BoundaryError("selected snapshot hash mismatch")
                await asyncio.to_thread(self.save_snapshot, snapshot)
                replication = await evaluator.replicate_development(snapshot)
                self.lineage.record_replication(replication)
                self.history.append(
                    "development.replicated",
                    session_id=self.session_id,
                    **replication,
                )
                self.journal.append(
                    "development.replicated",
                    replication_id=replication["replication_id"],
                    snapshot_digest=replication["snapshot_digest"],
                    complete=replication["complete"],
                )
                return json.dumps(replication)

            @tool
            async def read_experiment_history(offset: int = 0, limit: int = 20) -> str:
                """Read prior development comparisons and snapshot lineage across sessions, never holdout."""
                if offset < 0 or not 1 <= limit <= 100:
                    return "Error: offset must be nonnegative and limit must be between 1 and 100"
                records = []
                if self.history.path.is_symlink():
                    raise BoundaryError("experiment history cannot be a symlink")
                if self.history.path.exists():
                    with self.history.path.open() as history:
                        for line in islice(history, offset, offset + limit):
                            # A concurrent append might not have completed the last record.
                            if line.endswith("\n"):
                                records.append(json.loads(line))
                return json.dumps({"records": records, "next_offset": offset + len(records)})

            checkpoint = self.root / "checkpoint.sqlite"
            if checkpoint.is_symlink():
                raise BoundaryError("checkpoint cannot be a symlink")
            if not checkpoint.exists():
                write_new(checkpoint, b"")
            experience_root = private_directory(self.sessions / ".experience")
            private_directory(experience_root / "skills")
            experience = FilesystemBackend(root_dir=experience_root, virtual_mode=True)
            backend = CompositeBackend(default=sandbox, routes={"/experience/": experience})
            async with AsyncSqliteSaver.from_conn_string(str(checkpoint)) as saver:
                agent = create_deep_agent(
                    model=self.model,
                    backend=backend,
                    checkpointer=saver,
                    tools=[evaluate_development, replicate_development, read_experiment_history],
                    system_prompt=Path(__file__).with_name("prompts").joinpath("coding.j2").read_text(),
                    middleware=[RecoverTools(self.journal)],
                    skills=["/experience/skills/", *self.config.skills],
                    memory=["/experience/AGENTS.md", *self.config.memory],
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
                    if not checkpoint_id or self.lineage.checkpoint_delivered(checkpoint_id):
                        raise BoundaryError(
                            "there is no interrupted graph or unfinished delivery to resume; supply a task"
                        )
                    # The graph finished, but snapshot/export failed or was cancelled. Reuse the
                    # framework's durable values without re-running tools or making model calls.
                    result = state.values
                else:
                    graph_input = {"messages": [{"role": "user", "content": request.task}]} if request.task else None
                    result = await agent.ainvoke(graph_input, config=graph_config, durability="sync")
                    state = await agent.aget_state(graph_config)
                    checkpoint_id = (state.config or {}).get("configurable", {}).get("checkpoint_id")
                snapshot = await asyncio.to_thread(sandbox.snapshot)
                snapshot_id = await asyncio.to_thread(self.save_snapshot, snapshot)
                delivery = self.lineage.delivery(
                    run_id, snapshot_id, baseline_digest=digest(baseline), checkpoint_id=checkpoint_id
                )
                # A model summary is a proposal, never an acceptance decision.
                last = result.get("messages", [])[-1:]
                answer = last[0].content if last else ""
                outcome = {
                    "status": "completed",
                    "snapshot_id": snapshot_id,
                    "delivery": delivery,
                    "delivery_manifest": str(self.lineage.deliveries / f"{run_id}.json"),
                    "answer": answer,
                    "release_status": "not_released",
                    "sandbox_runtime": getattr(sandbox, "runtime_identity", {}),
                }
        except BaseException as exc:
            # LangGraph keeps completed steps on cancellation/recursion exhaustion. The candidate tree
            # is retained. Nothing restores an old checkpoint over a newly supplied task on resume.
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
        write_new(
            self.root / f"result-{run_id}.json",
            json.dumps({key: value for key, value in outcome.items() if key != "answer"}, indent=2).encode(),
        )
        return self.journal.redact(outcome)
