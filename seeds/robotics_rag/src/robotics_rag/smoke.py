# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fast 3-second local corpus & contract smoke test (zero benchmark dataset access)."""

import asyncio
import json
import sys

from .agent import parse_answer
from .config import TargetSettings
from .retriever import CorpusRetriever
from .retriever import tokenize


async def run_smoke(live_model: bool = False) -> dict:
    cfg = TargetSettings.from_env()
    retriever = CorpusRetriever(
        cfg.corpus_root,
        scratch_root=cfg.scratch_root,
        embedding_model=cfg.embedding_model,
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        max_chunk_chars=cfg.max_chunk_chars,
    )
    docs = retriever.list_documents()
    sample = retriever.sample_smoke_item()
    if sample is None:
        raise RuntimeError("frozen corpus contains no ready text/table chunks")
    tokens = tokenize(sample["text"])
    probe_query = " ".join(tokens[:6]) or sample["id"]
    search_result = await retriever.search_chunks(probe_query, top_k=5)
    if not search_result["chunks"]:
        raise RuntimeError("BM25 smoke query returned zero chunks on non-empty corpus")

    synthetic_output = json.dumps(
        {
            "status": "answered",
            "answer": "Smoke contract verification passed.",
            "citations": [sample["id"]],
        }
    )
    parsed = parse_answer(synthetic_output)
    summary = {
        "ok": True,
        "ready_documents": len(docs),
        "sample_chunk_id": sample["id"],
        "retrieved_count": len(search_result["chunks"]),
        "contract_valid": parsed.status == "answered",
    }
    if live_model:
        from .cli import run_question

        live = await run_question(f"Summarize any technical detail mentioning: {probe_query}", cfg)
        summary["live_status"] = live.get("status")
        summary["live_termination"] = live.get("termination_reason")
    return summary


def main() -> None:
    live = "--live" in sys.argv[1:]
    result = asyncio.run(run_smoke(live_model=live))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
