# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standard stdin/stdout evaluation CLI for the Robotics RAG Target Seed."""

import asyncio
import contextlib
import json
import sys

from .agent import RAGAgent
from .config import TargetSettings
from .retriever import CorpusRetriever


async def run_question(question: str, settings: TargetSettings | None = None) -> dict:
    cfg = settings or TargetSettings.from_env()
    retriever = CorpusRetriever(
        cfg.corpus_root,
        scratch_root=cfg.scratch_root,
        embedding_model=cfg.embedding_model,
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        max_chunk_chars=cfg.max_chunk_chars,
    )
    agent = RAGAgent(cfg, retriever)
    return await agent.run(question)


def main() -> None:
    payload = json.loads(sys.stdin.readline())
    with contextlib.redirect_stdout(sys.stderr):
        outcome = asyncio.run(run_question(payload["question"]))
    print(json.dumps(outcome, ensure_ascii=False))


if __name__ == "__main__":
    main()
