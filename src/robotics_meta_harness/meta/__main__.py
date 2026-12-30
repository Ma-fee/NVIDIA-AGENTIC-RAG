# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only CLI for running coding sessions, read-only session inspection, and sealed holdout review."""

import argparse
import asyncio
import json

from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.workflow_builder import WorkflowBuilder
from nat.runtime.loader import load_config
from robotics_meta_harness.common.fs import BoundaryError
from robotics_meta_harness.evaluation.evaluator import Evaluator
from robotics_meta_harness.governance.holdout import review_holdout
from robotics_meta_harness.observability.viewer import format_inspection_markdown
from robotics_meta_harness.observability.viewer import inspect_session
from robotics_meta_harness.store.session import SessionStore

from .agent import CodingSession
from .config import SessionRequest


async def run(args) -> dict | str:
    config = load_config(args.config)
    settings = config.functions["meta_harness"]
    if args.action == "inspect":
        store = SessionStore(
            settings.sessions_root,
            args.session,
            primary_metric=settings.evaluation.primary_metric,
            direction=settings.evaluation.direction,
            max_snapshot_bytes=settings.sandbox.max_snapshot_bytes,
        )
        report = inspect_session(store)
        return format_inspection_markdown(report) if args.format == "markdown" else report

    async with WorkflowBuilder() as builder:
        await builder.populate_builder(config, skip_workflow=True)
        judge = await builder.get_llm(settings.evaluation.judge_llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
        if args.action == "run":
            model = await builder.get_llm(settings.llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
            session = CodingSession(settings, args.session, model, judge)
            return await session.run(SessionRequest(session_id=args.session, task=args.task))

        SessionRequest(session_id=args.session, task="Host holdout review")
        session = CodingSession(settings, args.session, None, judge)
        benchmark = session.freeze_benchmark()
        baseline_bytes = session.baseline(benchmark)
        snapshot_ids = list(dict.fromkeys([*(args.snapshots or []), *([args.snapshot] if args.snapshot else [])]))
        return await review_holdout(
            session.store,
            lambda base: Evaluator(settings, session.root, base, judge, session.secrets, benchmark=benchmark),
            snapshot_ids,
            approve=args.approve,
            baseline_bytes=baseline_bytes,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config_cli_meta_harness.yml")
    sub = parser.add_subparsers(dest="action", required=True)

    start = sub.add_parser("run", help="Start or resume a Meta-Harness coding session")
    start.add_argument("--session", required=True)
    start.add_argument("--task", help="New task; omit to resume the last interrupted graph")

    inspect_cmd = sub.add_parser("inspect", help="Read-only lineage, frontier, and dual cost-ledger viewer")
    inspect_cmd.add_argument("--session", required=True)
    inspect_cmd.add_argument("--format", choices=("json", "markdown"), default="json")

    review = sub.add_parser("holdout", help="Permanently seal a session and run single or batch Holdout review")
    review.add_argument("--session", required=True)
    review.add_argument("--snapshot", help="Single frozen snapshot SHA-256 to evaluate on Holdout")
    review.add_argument("--snapshots", nargs="+", help="Batch of frozen snapshot SHA-256 IDs for joint Holdout review")
    review.add_argument("--approve", action="store_true", help="Record explicit host review; does not deploy")

    args = parser.parse_args()
    try:
        output = asyncio.run(run(args))
        if isinstance(output, str):
            print(output, end="")
        else:
            print(json.dumps(output, ensure_ascii=False))
    except BoundaryError as exc:
        parser.exit(2, f"Boundary not established: {exc}\n")


if __name__ == "__main__":
    main()
