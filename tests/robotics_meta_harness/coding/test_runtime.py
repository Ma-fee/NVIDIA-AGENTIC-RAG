# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real Deep Agents graph contract tests with /history/ filesystem-first architecture."""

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
from robotics_meta_harness.governance.holdout import review_holdout
from robotics_meta_harness.meta.agent import CodingSession
from robotics_meta_harness.meta.config import SessionRequest
from robotics_meta_harness.observability.viewer import format_inspection_markdown
from robotics_meta_harness.observability.viewer import inspect_session
from robotics_meta_harness.runtime.sandbox import CandidateSandbox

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


async def test_stock_graph_recovers_errors_edits_evaluates_and_reads_history_fs(tmp_path, monkeypatch):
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

        def close(self):
            pass

    class TestEvaluator:
        def __init__(self, *args, **kwargs):
            self.development = []
            self.environment = {"fixture": True}
            self.baseline_development = None

        async def development_evaluation(self, data, **_kwargs):
            evaluated.append(data)
            path = private_directory(tmp_path / ("development-" + "a" * 32))
            comparison = {
                "snapshot_digest": digest(data),
                "dataset_digest": "dataset",
                "corpus_digest": "c" * 64,
                "verdict": "eligible_for_host_review",
                "baseline": {config.evaluation.primary_metric: 0.0, "model_calls": 1},
                "candidate": {config.evaluation.primary_metric: 1.0, "model_calls": 1},
                "case_outcomes": {
                    "wins": ["development"],
                    "losses": [],
                    "win_count": 1,
                    "loss_count": 0,
                    "net_case_gain": 1,
                    "stable_pass_regressions": [],
                    "stable_pass_regression_count": 0,
                    "candidate_failure_stages": {"passed": 1},
                },
                "diagnostics": {
                    "candidate": [
                        {
                            "case_id": "development",
                            "trusted": {"accepted": True, "citation_recall": 1.0, "failure_stage": "passed"},
                            "candidate_reported": {"termination_reason": "submitted"},
                        }
                    ]
                },
            }
            (path / "comparison.json").write_text(json.dumps(comparison))
            return comparison, path

    candidate_snap = archive(content=b"print('candidate')\n")
    cand_short = digest(candidate_snap)[:12]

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
            call("evaluate_snapshot", note="improved hello"),
            # Directly inspect Meta-Harness /history/ filesystem and confirm read-only protection!
            call("read_file", file_path="/history/frontier.json"),
            call("read_file", file_path=f"/history/candidates/{cand_short}/repo/hello.py"),
            call("write_file", file_path="/history/frontier.json", content="tampered"),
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
    monkeypatch.setattr(CodingSession, "baseline", lambda self, benchmark=None: archive())
    session = CodingSession(config, "coding-test", model, None)
    outcome = await session.run(
        SessionRequest(session_id="coding-test", task="Improve the target project and verify it.")
    )
    assert outcome["status"] == "completed" and outcome["release_status"] == "not_released"
    assert evaluated == [candidate_snap]
    assert (repositories[0] / "experiment.py").is_file()
    assert "candidate" in (repositories[0] / "hello.py").read_text()
    assert (session.root / "checkpoint.sqlite").stat().st_mode & 0o777 == 0o600
    journal = session.journal.path.read_text()
    assert "recoverable command error" not in journal and "model.request" in journal and "tool.response" in journal
    assert "development.evaluated" in journal
    assert "Improve the target project" not in journal
    assert any("read-only host archive" in str(content) for content in model.observed)
    assert any("per_case_leaders" in str(content) for content in model.observed)
    assert outcome["delivery"]["evaluation_status"] == "evaluated"
    assert outcome["delivery"]["historical_best_candidate"]["snapshot_digest"] == outcome["snapshot_id"]
    assert json.loads(Path(outcome["delivery_manifest"]).read_text()) == outcome["delivery"]
    assert (session.root / "snapshots" / f"{outcome['snapshot_id']}.tar").read_bytes() == evaluated[0]

    # Observability viewer inspects store read-only and renders dual cost ledger + lineage table.
    inspection = inspect_session(session.store)
    assert inspection["cost_ledger"]["offline_search"]["development_evaluations"] == 1
    assert cand_short in format_inspection_markdown(inspection)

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

    # Next session reads cross-session history directly via /history/cross_session.json (no pagination RPC).
    next_model = ScriptedModel(
        responses=[
            call("read_file", file_path="/history/cross_session.json"),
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
    monkeypatch.setattr(CodingSession, "baseline", lambda self, benchmark=None: archive())
    session = CodingSession(config, "snapshot-retry", model, None)
    with pytest.raises(RuntimeError, match="snapshot resource"):
        await session.run(SessionRequest(session_id=session.session_id, task="Work on the candidate."))
    observed_before = list(model.observed)
    assert observed_before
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
        def __init__(self, *args, **kwargs):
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
                "noise_band": 0.0,
                "stable_pass_ids": ["development"],
                "stable_pass_regressions": [],
                "verdict": "no_improvement",
                "classification_counts": {"stable_pass": 1, "stable_fail": 0, "fluctuating": 0, "incomplete": 0},
                "fluctuation_count": 0,
                "baseline_aa": {"mean": 0.5, "per_case": {"development": {"classification": "stable_pass"}}},
                "attempts": [],
            }

    session = CodingSession(config, "replication-tool", ScriptedModel(responses=[]), None)
    selected_id = session.store.save_snapshot(selected_bytes)
    model = ScriptedModel(
        responses=[
            call("replicate_snapshot", snapshot_id=selected_id),
            call("replicate_snapshot"),
            AIMessage(content="Replication requested."),
        ]
    )
    session.model = model
    monkeypatch.setattr("robotics_meta_harness.meta.agent.CandidateSandbox", ReplicationSandbox)
    monkeypatch.setattr("robotics_meta_harness.meta.agent.Evaluator", ReplicationEvaluator)
    monkeypatch.setattr(CodingSession, "baseline", lambda self, benchmark=None: baseline_bytes)
    outcome = await session.run(SessionRequest(session_id="replication-tool", task="Replicate selected and current."))
    assert replicated == [selected_bytes, candidate_bytes]
    assert outcome["delivery"]["validated_replication"]["mean"] == 0.4
    assert outcome["delivery"]["final_validation_basis"] == "independent_development_replication"
    events = [json.loads(line) for line in session.store.global_ledger.path.read_text().splitlines()]
    assert any(event["event"] == "development.replicated" for event in events)
    assert len(list(session.store.replications.glob("*.json"))) == 2
    assert any("replication_id" in str(content) for content in model.observed)


async def test_batch_holdout_seals_session_before_evaluation_and_evaluates_all_candidates(tmp_path):
    config = settings(tmp_path)
    session = CodingSession(config, "batch-sealed", None, None)
    base = archive(content=b"base")
    snap_a = session.store.save_snapshot(archive(content=b"cand-a"))
    snap_b = session.store.save_snapshot(archive(content=b"cand-b"))
    seen_sealed_during_eval = []

    class FakeHoldoutEvaluator:
        async def run(self, snapshot, *, sealed=False):
            assert sealed is True
            seen_sealed_during_eval.append(session.store.is_sealed)
            score = 0.0 if snapshot == base else (1.0 if digest(snapshot) == snap_a else 0.5)
            return (
                {
                    "snapshot_digest": digest(snapshot),
                    "dataset_digest": "holdout-hash",
                    "metrics": {
                        "faults": 0,
                        "task_success_rate": 1.0,
                        "reliability": 1.0,
                        "judge_accept_rate": score,
                    },
                    "cases": [
                        {
                            "case_id": "holdout",
                            "accepted": score == 1.0,
                            "fault": False,
                            "sandbox_runtime": {"image_id": "img", "configuration_digest": "cfg"},
                        }
                    ],
                },
                private_directory(tmp_path / f"holdout-{digest(snapshot)[:8]}"),
            )

        def compare(self, baseline_rep, candidate_rep):
            verdict = (
                "eligible_for_host_review"
                if candidate_rep["metrics"]["judge_accept_rate"] > baseline_rep["metrics"]["judge_accept_rate"]
                else "no_improvement"
            )
            return {"verdict": verdict, "candidate": candidate_rep["metrics"]}

    batch = await review_holdout(
        session.store,
        lambda _b: FakeHoldoutEvaluator(),
        [snap_a, snap_b],
        approve=True,
        baseline_bytes=base,
    )
    assert all(seen_sealed_during_eval) and len(seen_sealed_during_eval) == 3
    assert batch["mode"] == "batch_holdout" and len(batch["results"]) == 2
    assert all(item["host_approved"] is True for item in batch["results"])
    with pytest.raises(BoundaryError, match="permanently sealed"):
        await session.run(SessionRequest(session_id="batch-sealed", task="improve"))


async def test_genesis_prewarm_and_checkout_snapshot_support_short_ids_and_recombination(tmp_path, monkeypatch):
    config = settings(tmp_path)
    config.prewarm_baseline = True
    specialist_bytes = archive("hello.py", b"print('specialist-v1')\n")
    staged_calls = []

    class PrewarmSandbox(CandidateSandbox):
        def __init__(self, root, *_args, **_kwargs):
            self.root = private_directory(root)
            (self.root / "service-lease.json").touch()

        def snapshot(self):
            return specialist_bytes

        def stage_snapshot(self, snapshot, *, short_id, mode="scratch"):
            staged_calls.append((snapshot, short_id, mode))
            return f"/scratch/candidates/{short_id}" if mode == "scratch" else "/workspace/repo"

        def close(self):
            pass

    class PrewarmEvaluator:
        def __init__(self, *args, **kwargs):
            self.development = []
            self.environment = {"fixture": True}
            self.baseline_development = None

        async def run(self, snapshot, *, sealed=False):
            assert sealed is False
            return (
                {
                    "snapshot_digest": digest(snapshot),
                    "metrics": {"judge_accept_rate": 0.0, "faults": 0},
                    "cases": [
                        {
                            "case_id": "development",
                            "group": "table",
                            "accepted": False,
                            "fault": False,
                            "failure_stage": "retrieval_miss",
                            "diagnostics": {"trusted": {"failure_stage": "retrieval_miss"}},
                        }
                    ],
                },
                private_directory(tmp_path / "prewarm-base"),
            )

    session = CodingSession(config, "prewarm-checkout", ScriptedModel(responses=[]), None)
    real_baseline = session.baseline()
    spec_id = session.store.save_snapshot(specialist_bytes)
    model = ScriptedModel(
        responses=[
            # Turn 1: frontier.json is ALREADY prewarmed with baseline failure_stages before any evaluate_snapshot!
            call("read_file", file_path="/history/frontier.json"),
            call("checkout_snapshot", snapshot_id=spec_id[:12], mode="scratch"),
            call("checkout_snapshot", snapshot_id="baseline", mode="replace"),
            AIMessage(content="Inspected prewarmed baseline and staged specialist."),
        ]
    )
    session.model = model
    monkeypatch.setattr("robotics_meta_harness.meta.agent.CandidateSandbox", PrewarmSandbox)
    monkeypatch.setattr("robotics_meta_harness.meta.agent.Evaluator", PrewarmEvaluator)
    await session.run(SessionRequest(session_id="prewarm-checkout", task="Inspect baseline and branch."))
    assert any("retrieval_miss" in str(content) for content in model.observed)
    assert staged_calls == [
        (specialist_bytes, spec_id[:12], "scratch"),
        (real_baseline, "baseline", "replace"),
    ]
