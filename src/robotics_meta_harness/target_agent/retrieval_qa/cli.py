# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone Target process. Reads a JSON task on stdin; Meta runtime is never imported."""

import argparse
import asyncio
import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import ProxyHandler
from urllib.request import build_opener


def stop(process):
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def start_local_retrieval(corpus: Path, scratch: Path) -> tuple[subprocess.Popen, str]:
    if not (corpus / "catalog.sqlite3").is_file():
        raise RuntimeError("frozen local corpus snapshot is unavailable")
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    env = {
        **os.environ,
        "ROBOTICS_LOCAL_CATALOG": "true",
        "ROBOTICS_DATA_ROOT": str(corpus),
        "ROBOTICS_INDEX_DIR": str(corpus),
        "SILICONFLOW_API_KEY": "",
    }
    if model := env.get("META_EMBEDDING_MODEL"):
        # Chroma needs writable sidecars. Use a private, reusable copy, not the immutable mount.
        vectors = scratch / "chroma"
        if not vectors.is_dir():
            with tempfile.TemporaryDirectory(dir=scratch) as staging:
                copied = Path(staging) / "chroma"
                shutil.copytree(corpus / "chroma", copied, copy_function=shutil.copyfile)
                # copytree preserves directory modes, including the staged bundle's 0555.
                copied.chmod(0o700)
                for entry in copied.rglob("*"):
                    entry.chmod(0o700 if entry.is_dir() else 0o600)
                copied.rename(vectors)
        env.update(
            ROBOTICS_VECTOR_DIR=str(vectors),
            ROBOTICS_EMBED_MODEL=model,
            SILICONFLOW_BASE_URL=env["OPENAI_BASE_URL"],
            SILICONFLOW_API_KEY=env["OPENAI_API_KEY"],  # Gateway placeholder, not a provider credential.
        )
    with (
        socket.socket() as listener,
        tempfile.NamedTemporaryFile(dir=scratch, prefix="retrieval-", suffix=".log", delete=False) as log,
    ):
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        fd = listener.fileno()
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app:app",
                "--app-dir",
                "services/retrieval",
                "--fd",
                str(fd),
                "--no-access-log",
            ],
            env=env,
            stdout=log,
            stderr=log,
            pass_fds=(fd,),
        )
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + float(os.environ.get("ROBOTICS_RETRIEVAL_STARTUP_TIMEOUT", "300"))
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("candidate Retrieval Service exited during startup; see private scratch logs")
            try:
                with opener.open(url + "/health", timeout=1) as response:
                    if response.status == 200:
                        return process, url
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("candidate Retrieval Service did not become healthy; see private scratch logs")
    except BaseException:
        stop(process)
        raise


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
    parser.add_argument("--local-retrieval", action="store_true")
    args = parser.parse_args()
    payload = json.loads(sys.stdin.readline())
    service = None
    if args.local_retrieval:
        service, os.environ["ROBOTICS_RETRIEVAL_URL"] = start_local_retrieval(
            Path(os.environ.get("META_CORPUS_ROOT", "/corpus")),
            Path(os.environ.get("META_RETRIEVAL_SCRATCH", "/scratch/retrieval")),
        )
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = asyncio.run(execute(args.config, payload["question"]))
        print(result)
    finally:
        if service is not None:
            stop(service)


if __name__ == "__main__":
    main()
