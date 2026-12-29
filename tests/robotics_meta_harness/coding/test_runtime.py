# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real Deep Agents graph contract tests with scripted model/transport, not live autonomy evidence."""

import json

import pytest
from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import ExecuteResponse
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from robotics_meta_harness.meta_harness.artifacts import BoundaryError
from robotics_meta_harness.meta_harness.artifacts import private_directory
from robotics_meta_harness.meta_harness.config import SessionRequest
from robotics_meta_harness.meta_harness.runtime import CodingSession
from robotics_meta_harness.meta_harness.sandbox import CandidateSandbox

from .test_boundaries import archive
from .test_boundaries import settings


class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}])


async def test_stock_graph_recovers_errors_edits_and_evaluates_same_tree_then_resumes(tmp_path, monkeypatch):
    config = settings(tmp_path)
    evaluated = []
    repositories = []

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
            return ExecuteResponse(output="test passed", exit_code=0)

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

            return [FileUploadResponse(path=p) for p, _ in files]

        def close(self):
            pass

    class TestEvaluator:
        def __init__(self, *args):
            self.development = []

        async def development_evaluation(self, data):
            evaluated.append(data)
            path = private_directory(tmp_path / "dev-result")
            return {"snapshot_digest": "candidate", "verdict": "no_improvement"}, path

    model = ScriptedModel(
        responses=[
            call("execute", command="bad command"),
            call("ls", path="/"),
            call("read_file", file_path="/hello.py"),
            call("write_file", file_path="/experiment.py", content="assert True\n"),
            call("edit_file", file_path="/hello.py", old_string="baseline", new_string="candidate"),
            call("execute", command="python experiment.py"),
            call("evaluate_development"),
            AIMessage(content="Candidate retained for host review."),
            AIMessage(content="Follow-up task received."),
        ]
    )
    monkeypatch.setattr("robotics_meta_harness.meta_harness.runtime.CandidateSandbox", FileTestSandbox)
    monkeypatch.setattr("robotics_meta_harness.meta_harness.runtime.Evaluator", TestEvaluator)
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
    assert "recoverable command error" in journal and "model.request" in journal and "tool.response" in journal
    assert "evaluate_development" in journal
    assert "holdout" not in [
        item.get("name") for line in journal.splitlines() if (item := json.loads(line)).get("event") == "tool.request"
    ]
    followup = await session.run(
        SessionRequest(session_id="coding-test", task="Do not repeat edits. Summarize current state.")
    )
    assert followup["answer"] == "Follow-up task received."
    assert "Do not repeat edits" in session.journal.path.read_text()
    assert repositories[0] == repositories[1]


async def test_holdout_opening_permanently_blocks_further_optimization(tmp_path):
    session = CodingSession(settings(tmp_path), "sealed", None, None)
    (session.root / "sealed.json").write_text("{}")
    with pytest.raises(BoundaryError, match="permanently sealed"):
        await session.run(SessionRequest(session_id="sealed", task="improve"))
