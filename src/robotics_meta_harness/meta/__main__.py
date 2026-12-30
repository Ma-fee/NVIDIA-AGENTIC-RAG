# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only CLI. Holdout review is intentionally not registered as an Agent/NAT tool."""

import argparse
import asyncio
import fcntl
import json
import os

from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.workflow_builder import WorkflowBuilder
from nat.runtime.loader import load_config
from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.common.storage import digest
from robotics_meta_harness.common.storage import write_new
from robotics_meta_harness.evaluation.evaluator import Evaluator

from .agent import CodingSession
from .config import SessionRequest


async def run(args) -> dict:
    config = load_config(args.config)
    settings = config.functions["meta_harness"]
    async with WorkflowBuilder() as builder:
        await builder.populate_builder(config, skip_workflow=True)
        judge = await builder.get_llm(settings.evaluation.judge_llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
        if args.action == "run":
            model = await builder.get_llm(settings.llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
            session = CodingSession(settings, args.session, model, judge)
            return await session.run(SessionRequest(session_id=args.session, task=args.task))
        # Validate ID through the same request boundary before constructing a filesystem path.
        SessionRequest(session_id=args.session, task="Host holdout review")
        session = CodingSession(settings, args.session, None, judge)
        lock_fd = os.open(session.root / "session.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(lock_fd, "rb+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if len(args.snapshot) != 64 or any(c not in "0123456789abcdef" for c in args.snapshot):
                raise BoundaryError("snapshot ID is invalid")
            path = session.root / "snapshots" / f"{args.snapshot}.tar"
            if path.is_symlink():
                raise BoundaryError("snapshot cannot be a symlink")
            snapshot = path.read_bytes()
            if digest(snapshot) != args.snapshot:
                raise BoundaryError("snapshot hash mismatch")
            evaluator = Evaluator(session.freeze_evaluation(), session.root, session.baseline(), judge, session.secrets)
            # Once holdout has been inspected, this session can never continue optimization.
            write_new(session.root / "sealed.json", json.dumps({"snapshot_id": args.snapshot}).encode())
            return await evaluator.host_holdout(snapshot, approve=args.approve)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config_cli_meta_harness.yml")
    sub = parser.add_subparsers(dest="action", required=True)
    start = sub.add_parser("run")
    start.add_argument("--session", required=True)
    start.add_argument("--task", help="New task; omit to resume the last interrupted graph")
    review = sub.add_parser("holdout")
    review.add_argument("--session", required=True)
    review.add_argument("--snapshot", required=True)
    review.add_argument("--approve", action="store_true", help="Record explicit host review; does not deploy")
    args = parser.parse_args()
    try:
        print(json.dumps(asyncio.run(run(args)), ensure_ascii=False))
    except BoundaryError as exc:
        parser.exit(2, f"Boundary not established: {exc}\n")


if __name__ == "__main__":
    main()
