# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from robotics_meta_harness.meta_harness.contracts import FailureEvidence
from robotics_meta_harness.meta_harness.contracts import WorkbenchError
from robotics_meta_harness.meta_harness.memory.case_store import StateStore
from robotics_meta_harness.meta_harness.runtime.candidate_snapshots import save_candidate_snapshot
from robotics_meta_harness.meta_harness.runtime.capabilities import trial
from robotics_meta_harness.meta_harness.runtime.capabilities.promotion import promotion_tools
from robotics_meta_harness.meta_harness.runtime.evaluator import ReviewedQACase
from robotics_meta_harness.meta_harness.runtime.evaluator import run_candidate_trial
from robotics_meta_harness.meta_harness.runtime.promotion import evaluate_promotion
from robotics_meta_harness.meta_harness.runtime.release import publish_reviewed_trial
from robotics_meta_harness.meta_harness.runtime.release import rollback_active_version
from robotics_meta_harness.target_agent.retrieval_qa.active_version import load_active_instructions
from robotics_meta_harness.target_agent.retrieval_qa.register import RetrievalQAConfig
from robotics_meta_harness.target_agent.retrieval_qa.register import retrieval_qa_agent

from .target_agent.test_register import FakeBuilder
from .test_candidate_snapshot import _candidate


class Runner:
    def __init__(self, fixes=(), *, seen=True):
        self.fixes = fixes
        self.seen = seen

    async def run(self, question):
        return {
            "status": "answered",
            "termination_reason": "submitted",
            "answer": "Test answer.",
            "citations": ["ref" if question in self.fixes else "other"],
            "observed_chunk_ids": ["ref", "other"] if self.seen or question == "control" else ["other"],
            "model_calls": 1,
            "tool_calls": 1,
        }


def cases():
    return [
        ReviewedQACase(case_id="first", question="first", reference_chunk_ids=["ref"]),
        ReviewedQACase(case_id="second", question="second", reference_chunk_ids=["ref"]),
        ReviewedQACase(case_id="control", question="control", reference_chunk_ids=["ref"], split="holdout"),
    ]


@pytest.mark.parametrize("seen", [True, False])
async def test_retrieval_without_citation_is_not_a_fix(seen):
    plan = _candidate("Find more references").model_copy(
        update={"expected_fixes": ["first"], "primary_metric": "reference_citation_rate"}
    )
    plan = plan.model_copy(update={"source_failure_event_id": "unbound"})
    report = await run_candidate_trial(
        plan.case_id,
        plan,
        cases(),
        Runner(("control",), seen=seen),
        Runner(("control",)),
        candidate_version_id="snapshot-test",
    )
    assert report.baseline_metrics["optimization"]["reference_coverage"] == float(seen)
    assert report.candidate_metrics["optimization"]["reference_coverage"] == 1
    assert report.prediction_misses == ["expected fix did not occur: first"]
    assert evaluate_promotion(report).status == "rejected"


async def test_aggregate_gain_cannot_override_missing_expected_fix():
    plan = _candidate("Fix the wrong case").model_copy(
        update={"expected_fixes": ["first"], "primary_metric": "reference_citation_rate"}
    )
    report = await run_candidate_trial(
        plan.case_id,
        plan,
        cases(),
        Runner(("control",)),
        Runner(("second", "control")),
        candidate_version_id="snapshot-test",
    )
    assert report.outcome == "improved"
    assert report.prediction_misses == ["expected fix did not occur: first"]
    assert evaluate_promotion(report).status == "rejected"


async def test_optimization_error_is_a_regression_even_when_other_case_improves():
    class Broken(Runner):
        async def run(self, question):
            result = await super().run(question)
            if question == "second":
                result.update(status="error", termination_reason="tool_error", citations=[], observed_chunk_ids=[])
            return result

    plan = _candidate("Fix first").model_copy(
        update={"expected_fixes": ["first"], "primary_metric": "reference_citation_rate"}
    )
    report = await run_candidate_trial(
        plan.case_id,
        plan,
        cases(),
        Runner(("control",)),
        Broken(("first", "control")),
        candidate_version_id="snapshot-test",
    )
    assert report.optimization_case_count == 2
    assert report.scored_case_count == 1
    assert "second" in report.unexpected_regressions
    assert evaluate_promotion(report).status == "rejected"


async def test_answer_contract_metric_comes_from_failure_signal():
    class InvalidCitation(Runner):
        async def run(self, question):
            result = await super().run(question)
            if question == "first":
                result["citations"] = ["ref", "unobserved"]
            return result

    plan = _candidate("Repair the contract").model_copy(
        update={"expected_fixes": ["first"], "primary_metric": "answer_contract_rate"}
    )
    report = await run_candidate_trial(
        plan.case_id,
        plan,
        cases(),
        InvalidCitation(("control",)),
        Runner(("first", "control")),
        candidate_version_id="snapshot-test",
        failure_signal="answer_contract_error",
    )
    assert report.primary_metric == "answer_contract_rate on optimization cases"
    assert report.baseline_value == 0.5 and report.candidate_value == 1
    assert report.prediction_hits == ["first"]


async def test_two_trials_publish_and_rollback_to_parent(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "memory", "case-1")
    failure_event_id = store.record_failure(
        FailureEvidence(
            case_id="case-1",
            failure_type="retrieval_unused",
            signal="reference_not_cited",
            surface="retrieval-qa",
            symptoms=["Reference was observed but not cited"],
            safe_summary="Missing reference",
        )
    )
    dataset = tmp_path / "reviewed.json"
    dataset.write_text(json.dumps([case.model_dump() for case in cases()]))
    registry = {"replay": str(dataset)}
    root = tmp_path / "releases"
    runners = {
        "<EVOLVE>": Runner(("control",)),
        "First fix": Runner(("control", "first")),
        "Second fix": Runner(("control", "first", "second")),
    }
    baselines = []

    async def build(*args, baseline_instructions):
        baselines.append(baseline_instructions)
        return runners[baseline_instructions], runners[args[-1]]

    monkeypatch.setattr(trial, "build_instruction_runners", build)
    (evaluate,) = promotion_tools(store)
    parent = "placeholder-0"
    published = []
    for case, instructions in [("first", "First fix"), ("second", "Second fix")]:
        plan = _candidate(instructions).model_copy(
            update={
                "parent_version": parent,
                "expected_fixes": [case],
                "source_failure_event_id": failure_event_id,
                "source_failure_signal": "reference_not_cited",
                "primary_metric": "reference_citation_rate",
            }
        )
        snapshot = root / save_candidate_snapshot(plan, root)
        version = json.loads((snapshot / "manifest.json").read_text())["version_id"]
        (run,) = trial.trial_tools(
            store, root, None, None, None, registry, {"candidate_trial": True}, approved_versions={"replay": version}
        )
        assert "rejected" in await run.ainvoke({"candidate_version_id": "wrong", "experiment_id": "replay"})
        response = json.loads(await run.ainvoke({"candidate_version_id": version, "experiment_id": "replay"}))
        trial_id = response["trial_id"]
        report = store.read_candidate_trial(trial_id)
        assert report.parent_version == parent
        assert report.prediction_hits == [case]
        assert report.candidate_value > report.baseline_value
        assert json.loads(await evaluate.ainvoke({"trial_id": trial_id}))["status"] == "promotable"
        assert set(response) == {"trial_id", "status"}
        with pytest.raises(WorkbenchError, match="evidence review"):
            publish_reviewed_trial(store, root, trial_id, registry, approve=True, evidence_support_verified=False)
        review_packet = store.root / f"{trial_id}.review.json"
        original_review = review_packet.read_text()
        review_packet.write_text("[]")
        with pytest.raises(WorkbenchError, match="review packet has changed"):
            publish_reviewed_trial(store, root, trial_id, registry, approve=True, evidence_support_verified=True)
        review_packet.write_text(original_review)
        original_dataset = dataset.read_text()
        dataset.write_text(original_dataset + "\n")
        with pytest.raises(WorkbenchError, match="dataset no longer matches"):
            publish_reviewed_trial(store, root, trial_id, registry, approve=True, evidence_support_verified=True)
        dataset.write_text(original_dataset)
        publish_reviewed_trial(store, root, trial_id, registry, approve=True, evidence_support_verified=True)
        assert load_active_instructions(root) == (version, instructions)
        published.append(version)
        parent = version
    assert baselines == ["<EVOLVE>", "First fix"]
    assert store.snapshot().remaining_budget.retrieval_calls == 0
    serving_builder = FakeBuilder()
    config = RetrievalQAConfig(llm="test", active_snapshot_root=str(root))
    serving = retrieval_qa_agent.__wrapped__(config, serving_builder)
    try:
        qa = (await anext(serving)).single_fn
        await qa("before rollback")
        assert "Second fix" in serving_builder.model.requests[-1][0].content
        rollback_active_version(store, root, published[-1], reason="verify parent selection")
        assert load_active_instructions(root) == (published[0], "First fix")
        await qa("after rollback")
        prompt = serving_builder.model.requests[-1][0].content
        assert "First fix" in prompt and "Second fix" not in prompt
    finally:
        await serving.aclose()
    assert "rejected" in await evaluate.ainvoke({"trial_id": "fabricated"})
