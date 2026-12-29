# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deep Agents owns the agent loop; this host owns code and evaluation boundaries."""

import asyncio
import fcntl
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from .artifacts import BoundaryError
from .artifacts import Journal
from .artifacts import digest
from .artifacts import git_snapshot
from .artifacts import private_directory
from .artifacts import write_new
from .config import MetaHarnessConfig
from .config import SessionRequest
from .evaluation import Evaluator
from .sandbox import CandidateSandbox


class RecoverTools(AgentMiddleware):
    """Ordinary tool failures are observations, not a business-level terminal state."""

    def __init__(self, journal: Journal):
        self.journal = journal

    async def awrap_tool_call(self, request, handler):
        try:
            return await handler(request)
        except BoundaryError:
            raise
        except Exception as exc:  # noqa: BLE001 - preserve full redacted diagnostics in the private environment
            detail = self.journal.redact({"type": type(exc).__name__, "detail": str(exc)})
            self.journal.append("tool.recoverable_error", **detail)
            return ToolMessage(
                content=json.dumps(detail),
                tool_call_id=request.tool_call["id"],
                status="error",
            )


class TraceCallback(BaseCallbackHandler):
    """Record the actual public context and results, without model transport configuration."""

    def __init__(self, journal: Journal):
        self.journal = journal
        self.model_calls = 0
        self.tool_calls = 0
        self.tokens: dict[str, int] = {}

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.model_calls += 1
        parameters = kwargs.get("invocation_params", {})
        public_parameters = {
            key: parameters[key]
            for key in ("tools", "tool_choice", "response_format", "parallel_tool_calls", "reasoning", "thinking")
            if key in parameters
        }
        self.journal.append(
            "model.request",
            messages=[[m.model_dump() for m in batch] for batch in messages],
            parameters=public_parameters,
        )

    def on_llm_end(self, response, **kwargs):
        for batch in response.generations:
            for generation in batch:
                message = getattr(generation, "message", None)
                if message is not None:
                    self.journal.append("model.response", message=message.model_dump())
                    for key, value in (getattr(message, "usage_metadata", None) or {}).items():
                        if isinstance(value, int):
                            self.tokens[key] = self.tokens.get(key, 0) + value

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.tool_calls += 1
        self.journal.append("tool.request", name=(serialized or {}).get("name"), arguments=input_str)

    def on_tool_end(self, output, **kwargs):
        self.journal.append("tool.response", output=output.model_dump() if hasattr(output, "model_dump") else output)

    def on_llm_error(self, error, **kwargs):
        self.journal.append("model.error", error_type=type(error).__name__, detail=str(error))

    def on_tool_error(self, error, **kwargs):
        self.journal.append("tool.error", error_type=type(error).__name__, detail=str(error))


def configuration_digest(config: MetaHarnessConfig) -> str:
    # Secret values are neither persisted nor included in the fingerprint.
    data = config.model_dump(mode="json")
    return digest(json.dumps(data, sort_keys=True).encode())


class CodingSession:
    def __init__(self, config: MetaHarnessConfig, session_id: str, model: Any, judge: Any):
        SessionRequest(session_id=session_id, task="Initialize session")
        self.config, self.model, self.judge = config, model, judge
        self.root = private_directory(Path(config.sessions_root) / session_id)
        self.session_id = session_id
        self.secrets = [
            v for k, v in os.environ.items() if any(s in k.upper() for s in ("API_KEY", "TOKEN", "PASSWORD", "SECRET"))
        ]
        if config.target.api_key:
            self.secrets.append(config.target.api_key.get_secret_value())
        self.journal = Journal(self.root / "observations.jsonl", self.secrets)

    def baseline(self) -> bytes:
        manifest = self.root / "session.json"
        fingerprint = configuration_digest(self.config)
        if manifest.exists():
            if manifest.is_symlink() or (self.root / "baseline.tar").is_symlink():
                raise BoundaryError("session metadata cannot be a symlink")
            stored = json.loads(manifest.read_text())
            data = (self.root / "baseline.tar").read_bytes()
            if stored["configuration_digest"] != fingerprint or stored["baseline_digest"] != digest(data):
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
        """Session data identity is immutable across resumes; caller paths are never exposed to tools."""
        evaluation = self.config.evaluation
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
        return self.config.model_copy(
            update={
                "evaluation": evaluation.model_copy(
                    update={
                        "development_dataset": str(self.root / "development.json"),
                        "holdout_dataset": str(self.root / "holdout.json"),
                    }
                )
            }
        )

    async def _run(self, request: SessionRequest) -> dict[str, Any]:
        if (self.root / "sealed.json").exists():
            raise BoundaryError("holdout has been opened; this optimization session is permanently sealed")
        baseline = self.baseline()
        evaluator = Evaluator(self.freeze_evaluation(), self.root, baseline, self.judge, self.secrets)
        sandbox = None
        start = time.monotonic()
        trace = TraceCallback(self.journal)
        run_id = uuid.uuid4().hex
        try:
            sandbox = CandidateSandbox(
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

                No iteration limit. Reports and complete development traces are copied to /scratch/evaluations/.
                This does not run holdout, approve or publish anything.
                """
                snapshot = await asyncio.to_thread(sandbox.snapshot)
                comparison, directory = await evaluator.development_evaluation(snapshot)
                files = []
                paths = [directory / "report.json", directory / "comparison.json"]
                paths.extend(
                    directory / f"case-{index:06d}" / "trace.jsonl" for index in range(len(evaluator.development))
                )
                for path in paths:
                    if path.is_file() and not path.is_symlink():
                        files.append(
                            (f"/scratch/evaluations/{directory.name}/{path.relative_to(directory)}", path.read_bytes())
                        )
                transfers = await asyncio.to_thread(sandbox.upload_files, files)
                if any(result.error for result in transfers):
                    raise BoundaryError("development observation export failed")
                self.journal.append("development.evaluated", **comparison)
                return json.dumps({**comparison, "artifacts": f"/scratch/evaluations/{directory.name}"})

            @tool
            async def read_observations(offset: int = 0, limit: int = 100) -> str:
                """Read paginated complete public Meta model/tool/gateway observations. Holdout is never exposed."""
                if offset < 0 or limit < 1:
                    return "Error: offset must be nonnegative and limit positive"
                # No silent field removal or line truncation. The stock framework offloads large results.
                lines = self.journal.path.read_text().splitlines() if self.journal.path.exists() else []
                return json.dumps(
                    {"lines": lines[offset : offset + limit], "total_lines": len(lines), "next_offset": offset + limit}
                )

            checkpoint = self.root / "checkpoint.sqlite"
            if checkpoint.is_symlink():
                raise BoundaryError("checkpoint cannot be a symlink")
            async with AsyncSqliteSaver.from_conn_string(str(checkpoint)) as saver:
                os.chmod(checkpoint, 0o600)
                agent = create_deep_agent(
                    model=self.model,
                    backend=sandbox,
                    checkpointer=saver,
                    tools=[evaluate_development, read_observations],
                    system_prompt=Path(__file__).with_name("prompts").joinpath("coding.j2").read_text(),
                    middleware=[RecoverTools(self.journal)],
                    skills=self.config.skills or None,
                    memory=self.config.memory or None,
                    name="harness_optimizer",
                )
                result = await agent.ainvoke(
                    {"messages": [{"role": "user", "content": request.task}]},
                    config={
                        "configurable": {"thread_id": self.session_id},
                        "recursion_limit": self.config.recursion_limit,
                        "callbacks": [trace],
                    },
                )
                snapshot = await asyncio.to_thread(sandbox.snapshot)
                snapshot_id = digest(snapshot)
                snapshots = private_directory(self.root / "snapshots")
                if not (snapshots / f"{snapshot_id}.tar").exists():
                    write_new(snapshots / f"{snapshot_id}.tar", snapshot)
                # A model summary is a proposal, never an acceptance decision.
                last = result.get("messages", [])[-1:]
                answer = last[0].content if last else ""
                outcome = {
                    "status": "completed",
                    "snapshot_id": snapshot_id,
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
            json.dumps(self.journal.redact(outcome), ensure_ascii=False, indent=2).encode(),
        )
        return self.journal.redact(outcome)
