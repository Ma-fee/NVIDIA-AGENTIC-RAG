# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real Deep Agents graph contract tests with scripted model/transport, not live autonomy evidence."""

import asyncio
import json
import sys
from pathlib import Path

import pytest
from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import ExecuteResponse
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from pydantic import Field

from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.common.storage import digest
from robotics_meta_harness.common.storage import private_directory
from robotics_meta_harness.meta.agent import CodingSession
from robotics_meta_harness.meta.config import SessionRequest
from robotics_meta_harness.meta.sandbox import CandidateSandbox

from .test_boundaries import archive
from .test_boundaries import settings


class ScriptedModel(FakeMessagesListChatModel):
    observed: list = Field(default_factory=list, exclude=True)

    def _generate(self, messages, *args, **kwargs):
        self.observed.extend(message.content for message in messages)
        return super()._generate(messages, *args, **kwargs)

    def bind_tools(self, tools, **kwargs):
        return self


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}])


@pytest.mark.parametrize("export_failure", [False, True])
async def test_stock_graph_recovers_errors_edits_and_evaluates_same_tree_then_resumes(
    tmp_path, monkeypatch, export_failure
):
    config = settings(tmp_path)
    evaluated = []
    repositories = []
    command_started = asyncio.Event()
    interrupted = asyncio.Event()

    class FileTestSandbox(CandidateSandbox):
        def __init__(self, root, snapshot, config, *, target, journal, resume=False):
            self.root = private_directory(root)
            self.workspace = private_directory(self.root / "repo")
            if not resume:
                (self.workspace / "hello.py").write_text("print('baseline')\n")
                (self.root / "service-lease.json").write_text("{}")
            self.files = FilesystemBackend(root_dir=self.workspace, virtual_mode=True)
            repositories.append(self.workspace)

        async def aexecute(self, command, **kwargs):
            if command == "bad command":
                raise ValueError("recoverable command error")
            if command == "long test":
                if not interrupted.is_set():
                    command_started.set()
                    await interrupted.wait()
                return ExecuteResponse(output="pending command resumed", exit_code=0)
            assert command == "python experiment.py"
            process = await asyncio.create_subprocess_exec(
                sys.executable, "experiment.py", cwd=self.workspace, stdout=asyncio.subprocess.PIPE
            )
            output, _ = await process.communicate()
            return ExecuteResponse(output=output.decode(), exit_code=process.returncode)

        async def als(self, path):
            return self.files.ls(path)

        async def aread(self, path, offset=0, limit=2000):
            return self.files.read(path, offset, limit)

        async def awrite(self, path, content):
            return self.files.write(path, content)

        async def aedit(self, path, old_string, new_string, replace_all=False):
            return self.files.edit(path, old_string, new_string, replace_all)

        def snapshot(self):
            return archive(content=(self.workspace / "hello.py").read_bytes())

        def upload_files(self, files):
            from deepagents.backends.protocol import FileUploadResponse

            return [FileUploadResponse(path=p, error="permission_denied" if export_failure else None) for p, _ in files]

        def close(self):
            pass

    class TestEvaluator:
        def __init__(self, *args):
            self.development = []
            self.environment = {"fixture": True}

        async def development_evaluation(self, data):
            evaluated.append(data)
            path = private_directory(tmp_path / ("development-" + "a" * 32))
            comparison = {
                "snapshot_digest": digest(data),
                "verdict": "eligible_for_host_review",
                "candidate": {config.evaluation.primary_metric: 1.0},
                "diagnostics": {
                    "candidate": [
                        {
                            "case_id": "development",
                            "trusted": {"citation_recall": 1.0},
                            "candidate_reported": {"termination_reason": "submitted"},
                        }
                    ]
                },
            }
            (path / "comparison.json").write_text(json.dumps(comparison))
            return comparison, path

    model = ScriptedModel(
        responses=[
            call("execute", command="bad command"),
            call("ls", path="/"),
            call("read_file", file_path="/hello.py"),
            call(
                "write_file",
                file_path="/experiment.py",
                content="from pathlib import Path\nassert 'candidate' in Path('hello.py').read_text()\n",
            ),
            call("write_file", file_path="/experience/notes.md", content="Cross-session note sentinel"),
            call("edit_file", file_path="/hello.py", old_string="baseline", new_string="candidate"),
            call("execute", command="python experiment.py"),
            call("evaluate_development"),
            AIMessage(content="Candidate retained for host review."),
            AIMessage(content="Follow-up task received."),
            call("execute", command="long test"),
            AIMessage(content="Recovered the pending command."),
            call("edit_file", file_path="/hello.py", old_string="candidate", new_string="unmeasured"),
            AIMessage(content="Kept a subsequent change without evaluation."),
        ]
    )
    monkeypatch.setattr("robotics_meta_harness.meta.agent.CandidateSandbox", FileTestSandbox)
    monkeypatch.setattr("robotics_meta_harness.meta.agent.Evaluator", TestEvaluator)
    monkeypatch.setattr(CodingSession, "baseline", lambda self: archive())
    session = CodingSession(config, "coding-test", model, None)
    outcome = await session.run(
        SessionRequest(session_id="coding-test", task="Improve the target project and verify it.")
    )
    assert outcome["status"] == "completed" and outcome["release_status"] == "not_released"
    assert evaluated == [archive(content=b"print('candidate')\n")]
    assert (repositories[0] / "experiment.py").is_file()
    assert "candidate" in (repositories[0] / "hello.py").read_text()
    assert (session.root / "checkpoint.sqlite").stat().st_mode & 0o777 == 0o600
    journal = session.journal.path.read_text()
    assert "recoverable command error" not in journal and "model.request" in journal and "tool.response" in journal
    assert "development.evaluated" in journal
    assert "Improve the target project" not in journal
    history = json.loads(session.history.path.read_text())
    assert history["snapshot_digest"] == outcome["snapshot_id"]
    assert history["diagnostics"]["candidate"][0]["trusted"]["citation_recall"] == 1.0
    assert any("termination_reason" in str(content) and "citation_recall" in str(content) for content in model.observed)
    assert outcome["delivery"]["evaluation_status"] == "evaluated"
    assert outcome["delivery"]["historical_best_candidate"]["snapshot_digest"] == outcome["snapshot_id"]
    assert json.loads(Path(outcome["delivery_manifest"]).read_text()) == outcome["delivery"]
    assert any("observation_export_status" in str(content) for content in model.observed)
    assert (session.root / "snapshots" / f"{outcome['snapshot_id']}.tar").read_bytes() == evaluated[0]
    followup = await session.run(
        SessionRequest(session_id="coding-test", task="Do not repeat edits. Summarize current state.")
    )
    assert followup["answer"] == "Follow-up task received."
    assert "Do not repeat edits" not in session.journal.path.read_text()
    assert repositories[0] == repositories[1]

    task = asyncio.create_task(session.run(SessionRequest(session_id=session.session_id, task="Run a long test.")))
    await asyncio.wait_for(command_started.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    interrupted.set()
    resumed = await session.run(SessionRequest(session_id=session.session_id))
    assert resumed["answer"] == "Recovered the pending command."
    assert any("pending command resumed" in str(content) for content in model.observed)
    assert resumed["snapshot_id"] == outcome["snapshot_id"]
    unmeasured = await session.run(SessionRequest(session_id=session.session_id, task="Try a subsequent change."))
    assert unmeasured["snapshot_id"] != outcome["snapshot_id"]
    assert unmeasured["delivery"]["evaluation_status"] == "not_evaluated"
    assert unmeasured["delivery"]["development_evaluations"] == []
    assert unmeasured["delivery"]["historical_best_candidate"]["snapshot_digest"] == outcome["snapshot_id"]

    next_model = ScriptedModel(
        responses=[
            call("read_experiment_history"),
            call("read_file", file_path="/experience/notes.md"),
            AIMessage(content="Reused."),
        ]
    )
    another = CodingSession(config, "next-coding-test", next_model, None)
    await another.run(SessionRequest(session_id=another.session_id, task="Reuse prior work."))
    assert any("Cross-session note sentinel" in str(content) for content in next_model.observed)
    assert any(outcome["snapshot_id"] in str(content) for content in next_model.observed)


async def test_completed_graph_retries_failed_snapshot_without_replaying_model(tmp_path, monkeypatch):
    config = settings(tmp_path)
    attempts = []

    class FinalizingSandbox(CandidateSandbox):
        def __init__(self, root, *_args, **_kwargs):
            self.root = private_directory(root)
            (self.root / "service-lease.json").touch()

        def snapshot(self):
            attempts.append(True)
            if len(attempts) == 1:
                raise RuntimeError("snapshot resource unavailable")
            return archive(content=b"completed candidate")

        def close(self):
            pass

    model = ScriptedModel(responses=[AIMessage(content="Finished autonomous work.")])
    monkeypatch.setattr("robotics_meta_harness.meta.agent.CandidateSandbox", FinalizingSandbox)
    monkeypatch.setattr(CodingSession, "baseline", lambda self: archive())
    session = CodingSession(config, "snapshot-retry", model, None)
    with pytest.raises(RuntimeError, match="snapshot resource"):
        await session.run(SessionRequest(session_id=session.session_id, task="Work on the candidate."))
    observed_before = list(model.observed)
    assert observed_before
    # A new host object loads the completed LangGraph state and retries only finalization.
    session = CodingSession(config, "snapshot-retry", model, None)
    result = await session.run(SessionRequest(session_id=session.session_id))
    assert result["status"] == "completed" and result["snapshot_id"] == digest(archive(content=b"completed candidate"))
    assert result["delivery"]["checkpoint_id"]
    assert model.observed == observed_before and len(attempts) == 2
    with pytest.raises(BoundaryError, match="unfinished delivery"):
        await session.run(SessionRequest(session_id=session.session_id))
    assert len(attempts) == 2


async def test_meta_can_replicate_current_or_selected_snapshot_through_tool(tmp_path, monkeypatch):
    config = settings(tmp_path)
    baseline_bytes = archive()
    candidate_bytes = archive(content=b"candidate")
    selected_bytes = archive(content=b"selected candidate")
    replicated = []

    class ReplicationSandbox(CandidateSandbox):
        def __init__(self, root, *_args, **_kwargs):
            self.root = private_directory(root)
            (self.root / "service-lease.json").touch()

        def snapshot(self):
            return candidate_bytes

        def close(self):
            pass

    class ReplicationEvaluator:
        def __init__(self, *args):
            self.development = []
            self.environment = {"fixture": True}

        async def replicate_development(self, snapshot):
            replicated.append(snapshot)
            return {
                "replication_id": "7" * 32,
                "created_at": "2026-01-01T00:00:00+00:00",
                "snapshot_digest": digest(snapshot),
                "baseline_digest": digest(baseline_bytes),
                "dataset_digest": "dataset",
                "corpus_digest": "c" * 64,
                "evaluation_context": {"fixture": True},
                "replication_count": 3,
                "completed_count": 3,
                "failed_count": 0,
                "incomplete_count": 0,
                "complete": True,
                "scores": [0.4, 0.4, 0.4],
                "mean": 0.4,
                "standard_deviation": 0.0,
                "classification_counts": {"stable_pass": 1, "stable_fail": 0, "fluctuating": 0, "incomplete": 0},
                "fluctuation_count": 0,
                "baseline_aa": {"mean": 0.5},
                "attempts": [],
            }

    session = CodingSession(config, "replication-tool", ScriptedModel(responses=[]), None)
    selected_id = session.save_snapshot(selected_bytes)
    model = ScriptedModel(
        responses=[
            call("replicate_development", snapshot_id=selected_id),
            call("replicate_development"),
            AIMessage(content="Replication requested."),
        ]
    )
    session.model = model
    monkeypatch.setattr("robotics_meta_harness.meta.agent.CandidateSandbox", ReplicationSandbox)
    monkeypatch.setattr("robotics_meta_harness.meta.agent.Evaluator", ReplicationEvaluator)
    monkeypatch.setattr(CodingSession, "baseline", lambda self: baseline_bytes)
    outcome = await session.run(SessionRequest(session_id="replication-tool", task="Replicate selected and current."))
    assert replicated == [selected_bytes, candidate_bytes]
    assert outcome["delivery"]["validated_replication"]["mean"] == 0.4
    assert outcome["delivery"]["final_validation_basis"] == "independent_development_replication"
    events = [json.loads(line) for line in session.history.path.read_text().splitlines()]
    assert any(event["event"] == "development.replicated" for event in events)
    assert len(list(session.lineage.replications.glob("*.json"))) == 2
    assert any("replication_id" in str(content) for content in model.observed)


async def test_holdout_opening_permanently_blocks_further_optimization(tmp_path):
    session = CodingSession(settings(tmp_path), "sealed", None, None)
    (session.root / "sealed.json").write_text("{}")
    with pytest.raises(BoundaryError, match="permanently sealed"):
        await session.run(SessionRequest(session_id="sealed", task="improve"))
