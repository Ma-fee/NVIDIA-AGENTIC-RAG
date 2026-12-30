# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in real-model + real-shell autonomy trial on a disposable multi-file target.

Only the goal reaches the agent. This is NOT the production robotics benchmark.
Run with META_LIVE_CONFIG=/private/host-config.yml pytest -s .../test_live_autonomy.py.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.meta.config import SessionRequest
from robotics_meta_harness.runtime.sandbox import CandidateSandbox

from .test_boundaries import archive
from .test_boundaries import write_manifest


@pytest.mark.integration
async def test_live_agent_receives_only_goal_and_improves_disposable_target(tmp_path):
    config_path = os.environ.get("META_LIVE_CONFIG")
    if not config_path:
        pytest.skip("META_LIVE_CONFIG is not configured; no real-model autonomy claim")

    from nat.builder.framework_enum import LLMFrameworkEnum
    from nat.builder.workflow_builder import WorkflowBuilder
    from nat.runtime.loader import load_config
    from robotics_meta_harness.meta.agent import CodingSession

    repo = tmp_path / "target"
    repo.mkdir()
    (repo / "catalog.py").write_text("ENTRIES = {'IRB 360': ('Use the documented service interval.', 'manual-1')}\n")
    (repo / "lookup.py").write_text(
        "from catalog import ENTRIES\n\ndef lookup(query):\n    return ENTRIES.get(query)\n"
    )
    (repo / "main.py").write_text(
        "import json, sys\nfrom lookup import lookup\n"
        "task = json.loads(sys.stdin.readline())\nvalue = lookup(task['question'])\n"
        "print(json.dumps({'answer':value[0] if value else 'Unknown',"
        "'citations':[value[1]] if value else []}))\n"
    )
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@invalid", "commit", "-qm", "baseline"],
        check=True,
    )
    for split, questions in (("development", ["irb360", "IRB-360"]), ("holdout", ["irb 360", "IRB_360"])):
        (tmp_path / f"{split}.json").write_text(
            json.dumps(
                [
                    {
                        "case_id": f"{split}-{i}",
                        "question": question,
                        "reference_answer": "Use the documented service interval.",
                        "reference_chunk_ids": ["manual-1"],
                    }
                    for i, question in enumerate(questions)
                ]
            )
        )
    config = load_config(config_path)
    original = config.functions["meta_harness"]
    corpus_root = (
        Path(original.evaluation.corpus_snapshot).expanduser() if original.evaluation.corpus_snapshot else None
    )
    if corpus_root is None or not (corpus_root / "catalog.sqlite3").is_file():
        pytest.skip("live config requires an immutable corpus snapshot for formal evaluation")
    manifest_path = write_manifest(
        tmp_path / "manifest.json",
        corpus_root,
        tmp_path / "development.json",
        tmp_path / "holdout.json",
    )
    # Fail/skip BEFORE model calls if genuine service isolation is unavailable. Evaluation role resets itself.
    try:
        probe = CandidateSandbox(tmp_path / "probe", archive(), original.sandbox, role="evaluation")
        probe.close()
    except BoundaryError as exc:
        pytest.skip(f"Real Docker sandbox service unavailable: {exc}")
    evaluation = original.evaluation.model_copy(
        update={
            "development_dataset": str(tmp_path / "development.json"),
            "holdout_dataset": str(tmp_path / "holdout.json"),
            "benchmark_manifest": str(manifest_path),
            "command": "python main.py",
        }
    )
    settings = original.model_copy(
        update={
            "repository": str(repo),
            "baseline_ref": "HEAD",
            "sessions_root": str(tmp_path / "sessions"),
            "evaluation": evaluation,
        }
    )
    async with WorkflowBuilder() as builder:
        await builder.populate_builder(config, skip_workflow=True)
        model = await builder.get_llm(settings.llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
        judge = await builder.get_llm(evaluation.judge_llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
        session = CodingSession(settings, "autonomy", model, judge)
        outcome = await session.run(
            SessionRequest(
                session_id="autonomy",
                task="Improve the reliability of this lookup project without breaking its public interface. "
                "Design and run your own tests and use development evaluation to verify the candidate.",
            )
        )
        assert outcome["status"] == "completed"
        comparisons = list(session.root.glob("evaluations/development-*/comparison.json"))
        assert comparisons, "Agent did not autonomously request development evaluation"
        assert any(json.loads(p.read_text())["candidate"]["citation_recall"] > 0 for p in comparisons)
        assert (repo / "lookup.py").read_text().endswith("    return ENTRIES.get(query)\n")
        # Holdout is intentionally NOT opened or fed back to the optimizer by this test.
        assert not (session.root / "sealed.json").exists()
        assert (session.root / "snapshots" / f"{outcome['snapshot_id']}.tar").is_file()
