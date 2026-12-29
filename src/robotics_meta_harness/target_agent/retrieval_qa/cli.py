# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone Target process. Reads a JSON task on stdin; Meta runtime is never imported."""

import argparse
import asyncio
import contextlib
import json
import sys


async def execute(config_file: str, question: str) -> str:
    from nat.builder.workflow_builder import WorkflowBuilder
    from nat.runtime.loader import load_config

    config = load_config(config_file)
    async with WorkflowBuilder.from_config(config) as builder:
        agent = await builder.get_function("retrieval_qa_agent")
        return str(await agent.ainvoke(question))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config_cli_robotics_candidate.yml")
    args = parser.parse_args()
    payload = json.loads(sys.stdin.readline())
    # Library diagnostics do not corrupt the machine-readable stdout protocol.
    with contextlib.redirect_stdout(sys.stderr):
        result = asyncio.run(execute(args.config, payload["question"]))
    print(result)


if __name__ == "__main__":
    main()
