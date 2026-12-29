# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from robotics_meta_harness.harness.framework_tools import filesystem_tools
from robotics_meta_harness.meta_harness.contracts import WorkbenchError
from robotics_meta_harness.meta_harness.runtime.snapshots import read_snapshot
from robotics_meta_harness.rsi.evaluator import diagnostic_profile
from robotics_meta_harness.rsi.evaluator import evaluate_instructions
from robotics_meta_harness.rsi.evaluator import load_dataset
from robotics_meta_harness.rsi.register import RsiApplication
from robotics_meta_harness.rsi.register import RsiHarnessConfig
from robotics_meta_harness.rsi.register import _gate_reasons
from robotics_meta_harness.rsi.release import release_reviewed_session
from robotics_meta_harness.rsi.versioning import _promote_rsi_version
from robotics_meta_harness.rsi.versioning import _select_active
from robotics_meta_harness.rsi.versioning import rollback_active_version
from robotics_meta_harness.rsi.versioning import save_rsi_snapshot
from robotics_meta_harness.rsi.workspace import LAYER_FILES
from robotics_meta_harness.rsi.workspace import changed_layers
from robotics_meta_harness.rsi.workspace import initialize_workspace
from robotics_meta_harness.rsi.workspace import layer_instructions
from robotics_meta_harness.rsi.workspace import load_active_layers
from robotics_meta_harness.rsi.workspace import read_layers
from robotics_meta_harness.rsi.workspace import seed_layers
from robotics_meta_harness.target_agent.retrieval_qa.register import RetrievalQAConfig


def test_filesystem_rejects_unenforced_permissions_and_empty_selection(tmp_path):
    with pytest.raises(ValueError, match="permission"):
        filesystem_tools(tmp_path, permissions=[{"path": "/", "read": False}])
    assert filesystem_tools(tmp_path, tools=[]) == []


def test_active_pointer_compare_and_swap_rejects_stale_release(tmp_path):
    _select_active(tmp_path, "snapshot-0000000000000001", expected_version="placeholder-0")
    with pytest.raises(WorkbenchError, match="changed"):
        _select_active(tmp_path, "snapshot-0000000000000002", expected_version="placeholder-0")
    assert json.loads((tmp_path / "active" / "current.json").read_text())["version_id"] == "snapshot-0000000000000001"


def test_workspace_single_layer_snapshot_promotion_and_rollback(tmp_path):
    root = tmp_path / "evolution"
    workspace = tmp_path / "round" / "workspace"
    active = seed_layers()
    initialize_workspace(workspace, active)
    assert all(oct((workspace / name).stat().st_mode & 0o777) == "0o600" for name in LAYER_FILES.values())
    assert read_layers(workspace) == active
    candidate = dict(active)
    candidate["L3"] = "# L3 Evidence Memory\nCite every returned chunk that supports the answer."
    assert changed_layers(active, candidate) == ["L3"]
    version, directory = save_rsi_snapshot(
        root,
        case_id="case-1",
        session_id="session-1",
        parent_version="placeholder-0",
        layers=candidate,
        primary_layer="L3",
        round_number=1,
    )
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["version_id"] == version and manifest["rsi_primary_layer"] == "L3"
    snapshot = read_snapshot(root, version)
    assert snapshot["decision_instructions"] == layer_instructions(candidate)
    assert snapshot["manifest"]["rsi_layer_sha256"]["L3"] != snapshot["manifest"]["rsi_layer_sha256"]["L1"]
    with pytest.raises(WorkbenchError, match="approval"):
        _promote_rsi_version(
            root,
            case_id="case-1",
            candidate_version_id=version,
            parent_version="placeholder-0",
            baseline_metrics={"answer_success_rate": 0.0},
            candidate_metrics={"answer_success_rate": 1.0},
            round_number=1,
        )
    _promote_rsi_version(
        root,
        case_id="case-1",
        candidate_version_id=version,
        parent_version="placeholder-0",
        baseline_metrics={"answer_success_rate": 0.0},
        candidate_metrics={"answer_success_rate": 1.0},
        round_number=1,
        approve=True,
    )
    active_version, active_layers = load_active_layers(root)
    assert active_version == version and active_layers == candidate
    rolled = rollback_active_version(root, version=version, case_id="case-1", reason="sealed_regression")
    assert rolled.status == "rolled_back"
    assert load_active_layers(root) == ("placeholder-0", seed_layers())


def test_workspace_rejects_symlink_layer_and_detects_multiple_layer_changes(tmp_path):
    workspace = tmp_path / "workspace"
    initialize_workspace(workspace, seed_layers())
    target = workspace / LAYER_FILES["L3"]
    other = tmp_path / "other.md"
    other.write_text("linked content")
    target.unlink()
    target.symlink_to(other)
    with pytest.raises(WorkbenchError):
        read_layers(workspace)
    candidate = dict(seed_layers())
    candidate["L1"] = "new planning"
    candidate["L3"] = "new memory"
    assert changed_layers(seed_layers(), candidate) == ["L1", "L3"]


def test_dataset_loading_and_bottom_up_diagnostic(tmp_path):
    dataset = tmp_path / "cases.json"
    dataset.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "case_id": "case-1",
                        "question": "private question one",
                        "reference_answer": "private answer",
                        "reference_chunk_ids": ["ref"],
                    },
                    {
                        "case_id": "case-2",
                        "question": "private question two",
                        "reference_answer": "private answer",
                        "reference_chunk_ids": ["ref"],
                    },
                ]
            }
        )
    )
    cases, digest = load_dataset(dataset)
    assert len(cases) == 2 and len(digest) == 64

    results = {
        "private question one": {
            "status": "answered",
            "answer": "private answer",
            "citations": ["ref"],
            "observed_chunk_ids": ["ref"],
            "termination_reason": "submitted",
            "retrieval_calls": 1,
            "model_calls": 2,
        },
        "private question two": {
            "status": "answered",
            "answer": "private answer",
            "citations": ["other"],
            "observed_chunk_ids": ["ref", "other"],
            "termination_reason": "submitted",
            "retrieval_calls": 1,
            "model_calls": 2,
        },
    }

    class Runner:
        async def run(self, question):
            return results[question]

    import asyncio

    evaluation, collected = asyncio.run(
        evaluate_instructions(lambda _instructions: Runner(), "instructions", cases, collect_results=False)
    )
    assert collected == {}
    assert evaluation["metrics"]["answer_success_rate"] == 0.5
    assert evaluation["diagnostic"]["suggested_layer"] == "L3"
    assert "private question" not in json.dumps(evaluation)

    fault_profile = diagnostic_profile(
        {"operational_fault_rate": 0.5},
        {"operational_fault": 1},
    )
    assert fault_profile["suggested_layer"] == "invalidate"


def test_rsi_rejects_overlapping_datasets(tmp_path):
    practice = tmp_path / "practice.json"
    sealed = tmp_path / "sealed.json"
    case = {"case_id": "one", "question": "same question", "reference_chunk_ids": ["ref"]}
    practice.write_text(json.dumps([case]))
    sealed.write_text(json.dumps([{**case, "case_id": "other"}]))
    config = RsiHarnessConfig(
        evolver_llm="evolver",
        judge_llm="judge",
        solver=RetrievalQAConfig(llm="solver"),
        practice_dataset=str(practice),
        sealed_dataset=str(sealed),
    )
    with pytest.raises(WorkbenchError, match="disjoint"):
        RsiApplication(config, SimpleNamespace())


def test_gate_is_deterministic_and_requires_single_layer():
    baseline = {
        "answer_success_rate": 0.5,
        "reference_citation_recall": 0.25,
        "answer_contract_rate": 1.0,
        "reference_coverage": 0.5,
        "citation_validity": 1.0,
    }
    improved = {**baseline, "answer_success_rate": 1.0, "reference_citation_recall": 0.75}
    assert _gate_reasons(baseline, baseline, []) == ("Reject", ["no_layer_changed"])
    assert _gate_reasons(baseline, baseline, ["L1", "L3"]) == ("Reject", ["multiple_primary_layers"])
    assert _gate_reasons(baseline, improved, ["L3"]) == ("Accept", ["practice_improved_without_regression"])
    assert _gate_reasons(baseline, {**improved, "operational_fault_rate": 0.5}, ["L3"]) == (
        "Invalidate",
        ["infrastructure_fault"],
    )
    assert _gate_reasons(baseline, {**improved, "citation_validity": 0.5}, ["L3"]) == (
        "Reject",
        ["citation_validity_regression"],
    )


class FakeRunner:
    def __init__(self, instructions):
        self.instructions = instructions

    async def run(self, question):
        if "single most relevant" in self.instructions:
            return {
                "status": "answered",
                "answer": "private answer",
                "citations": ["other"],
                "observed_chunk_ids": ["ref", "other"],
                "termination_reason": "submitted",
                "retrieval_calls": 1,
                "model_calls": 1,
            }
        return {
            "status": "answered",
            "answer": "private answer",
            "citations": ["ref"],
            "observed_chunk_ids": ["ref"],
            "termination_reason": "submitted",
            "retrieval_calls": 1,
            "model_calls": 1,
        }


class FakeEvolverModel:
    def __init__(self):
        self.calls = 0

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, _messages):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "edit_file",
                        "args": {
                            "file_path": "/L3_evidence_memory.md",
                            "old_string": "single most relevant returned chunk ID",
                            "new_string": "all supporting returned chunk IDs",
                        },
                        "id": "edit-1",
                    }
                ],
            )
        if self.calls == 2:
            return AIMessage(
                content="",
                tool_calls=[{"name": "evaluate_practice", "args": {}, "id": "eval-1"}],
            )
        return AIMessage(content="done")


class FakeJudge:
    async def run(self, request):
        payload = json.loads(request)
        accepted = bool(payload.get("solver_answer"))
        return {"status": "completed", "result": {"accepted": accepted, "reason": "checked"}}


@pytest.mark.asyncio
async def test_rsi_application_edits_single_layer_and_stages_without_promotion(tmp_path, monkeypatch):
    practice = tmp_path / "practice.json"
    sealed = tmp_path / "sealed.json"
    payload = {
        "cases": [
            {
                "case_id": "case-1",
                "question": "private question",
                "reference_answer": "private answer",
                "reference_chunk_ids": ["ref"],
            }
        ]
    }
    practice.write_text(json.dumps(payload))
    sealed_payload = json.loads(json.dumps(payload))
    sealed_payload["cases"][0]["case_id"] = "sealed-1"
    sealed_payload["cases"][0]["question"] = "different private sealed question"
    sealed.write_text(json.dumps(sealed_payload))
    config = RsiHarnessConfig(
        evolver_llm="evolver_model",
        judge_llm="judge_model",
        solver=RetrievalQAConfig(llm="solver_model"),
        practice_dataset=str(practice),
        sealed_dataset=str(sealed),
        output_directory=str(tmp_path / "out"),
        evolution_root=str(tmp_path / "evo"),
        max_rounds=1,
        practice_eval_limit=1,
    )
    app = RsiApplication(config, SimpleNamespace())

    async def prepare():
        app._evolver_model = FakeEvolverModel()
        app._factory = FakeRunner
        app._judge = FakeJudge()

    monkeypatch.setattr(app, "_prepare", prepare)
    result = json.loads(await app.run(json.dumps({"session_id": "session-1", "case_id": "case-1"})))
    assert result["status"] == "completed"
    assert result["sealed_verdict"] == "pass"
    assert result["final_version"] != result["baseline_version"]
    ledger = Path(result["ledger"])
    entries = [json.loads(line) for line in ledger.read_text().splitlines()]
    round_entry = next(entry for entry in entries if entry["event"] == "round")
    assert round_entry["verdict"] == "Accept" and round_entry["primary_layer"] == "L3"
    assert "private question" not in ledger.read_text()
    assert "private answer" not in ledger.read_text()
    assert oct(ledger.stat().st_mode & 0o777) == "0o600"
    version, layers = load_active_layers(tmp_path / "evo")
    assert version == result["baseline_version"]
    assert layers == seed_layers()
    assert result["release_status"] == "pending_host_approval"
    with pytest.raises(WorkbenchError, match="approval"):
        release_reviewed_session(tmp_path / "evo", ledger.parent)
    sealed_report = ledger.parent / "final_sealed.json"
    original = sealed_report.read_text()
    altered = json.loads(original)
    altered["sealed_dataset_sha256"] = "0" * 64
    sealed_report.write_text(json.dumps(altered))
    with pytest.raises(WorkbenchError, match="does not match ledger"):
        release_reviewed_session(tmp_path / "evo", ledger.parent, approve=True, evidence_support_verified=True)
    sealed_report.write_text(original)
    decision = release_reviewed_session(tmp_path / "evo", ledger.parent, approve=True, evidence_support_verified=True)
    version, layers = load_active_layers(tmp_path / "evo")
    assert version == decision.candidate_version_id
    assert version != result["final_version"]
    assert decision.parent_version == result["baseline_version"]
    assert "all supporting returned chunk IDs" in layers["L3"]
    rollback_active_version(tmp_path / "evo", version=version, case_id="case-1", reason="review")
    assert load_active_layers(tmp_path / "evo")[0] == result["baseline_version"]


@pytest.mark.asyncio
async def test_multiround_release_rolls_back_to_serving_baseline(tmp_path, monkeypatch):
    practice, sealed = tmp_path / "practice.json", tmp_path / "sealed.json"
    for path, case_id in ((practice, "practice"), (sealed, "sealed")):
        path.write_text(
            json.dumps(
                [
                    {
                        "case_id": case_id,
                        "question": case_id,
                        "reference_answer": "answer",
                        "reference_chunk_ids": ["ref", "ref2"],
                    }
                ]
            )
        )
    config = RsiHarnessConfig(
        evolver_llm="evolver",
        judge_llm="judge",
        solver=RetrievalQAConfig(llm="solver"),
        practice_dataset=str(practice),
        sealed_dataset=str(sealed),
        output_directory=str(tmp_path / "out"),
        evolution_root=str(tmp_path / "evo"),
        max_rounds=2,
        practice_eval_limit=1,
    )

    class TwoRoundModel:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, _tools):
            return self

        async def ainvoke(self, _messages):
            self.calls += 1
            if self.calls in (1, 3):
                first = self.calls == 1
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "edit_file",
                            "args": {
                                "file_path": "/L3_evidence_memory.md" if first else "/L2_loop_control.md",
                                "old_string": "single most relevant returned chunk ID"
                                if first
                                else "Use the available tool and model budgets.",
                                "new_string": "all supporting returned chunk IDs"
                                if first
                                else "Use all supporting evidence.",
                            },
                            "id": f"edit-{self.calls}",
                        }
                    ],
                )
            return AIMessage(content="done")

    class TwoRoundRunner:
        def __init__(self, instructions):
            self.instructions = instructions

        async def run(self, _question):
            citations = ["other"]
            if "all supporting returned" in self.instructions:
                citations = ["ref"]
            if "Use all supporting evidence" in self.instructions:
                citations = ["ref", "ref2"]
            return {
                "status": "answered",
                "answer": "answer",
                "citations": citations,
                "observed_chunk_ids": ["other", "ref", "ref2"],
                "termination_reason": "submitted",
            }

    app = RsiApplication(config, SimpleNamespace())

    async def prepare():
        app._evolver_model = TwoRoundModel()
        app._factory = TwoRoundRunner
        app._judge = FakeJudge()

    monkeypatch.setattr(app, "_prepare", prepare)
    result = json.loads(await app.run(json.dumps({"session_id": "multi", "case_id": "multi"})))
    assert result["sealed_verdict"] == "pass"
    ledger = Path(result["ledger"])
    entries = [json.loads(line) for line in ledger.read_text().splitlines()]
    accepted = [entry for entry in entries if entry.get("verdict") == "Accept"]
    assert len(accepted) == 2
    assert accepted[1]["parent_version"] == accepted[0]["candidate_version"]
    assert load_active_layers(tmp_path / "evo")[0] == "placeholder-0"
    release = release_reviewed_session(tmp_path / "evo", ledger.parent, approve=True, evidence_support_verified=True)
    assert release.parent_version == "placeholder-0"
    assert load_active_layers(tmp_path / "evo")[0] == release.candidate_version_id
    rollback_active_version(tmp_path / "evo", version=release.candidate_version_id, case_id="multi", reason="test")
    assert load_active_layers(tmp_path / "evo")[0] == "placeholder-0"
