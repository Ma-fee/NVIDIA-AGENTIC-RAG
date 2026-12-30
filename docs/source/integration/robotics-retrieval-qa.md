<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics RAG Target Seed (`seeds/robotics_rag`)

`seeds/robotics_rag/` is the standalone, zero-ceremony **Target Harness** evolved by the Meta-Harness
Coding Agent. It is physically separated from `src/robotics_meta_harness/` so host evaluation, judge
prompts, and control-plane code never enter candidate sandboxes.

## Design Principles

- **Flat, Self-Contained Seed**: Five focused Python modules (`config.py`, `retriever.py`, `tools.py`,
  `prompts.py`, `agent.py`) plus `cli.py` and `smoke.py`, packaged deterministically via
  `directory_snapshot` and initialized inside the sandbox with a local Git `baseline` commit and tag.
- **In-Process Offline Retrieval (No Per-Case Uvicorn Subprocess)**: `CorpusRetriever` opens the staged
  read-only `/corpus/catalog.sqlite3` directly (`?immutable=1`) for BM25 lexical search (supporting both
  `lexical_postings` and direct `items` table/text scoring), document listing, TOC section navigation,
  and ordered section chunk reads. When `META_EMBEDDING_MODEL` is provisioned, `/corpus/chroma` is
  copied once into writable `/scratch/retrieval/chroma` for dense or RRF hybrid retrieval through the
  host model gateway.
- **Transparent Native Tool-Calling Loop**: `RAGAgent` calls `${OPENAI_BASE_URL}/chat/completions`
  directly via `httpx.AsyncClient` without NAT YAML or framework middleware indirection, giving the Meta
  agent unrestricted freedom to evolve query decomposition, reranking, table expansion, or verification
  strategies.

## Immutable Evaluation Contract

`bash run_candidate.sh` reads `{"question": "..."}` from `stdin` and prints one JSON object to `stdout`:

- `status`: `"answered"` or `"insufficient_evidence"`
- `answer`: non-empty grounded answer (`<= 30,000` characters)
- `citations`: up to 20 unique non-empty chunk IDs (`<= 256` characters each; non-empty when `"answered"`)
- `citation_evidence` (optional): maps derived chunk IDs to `{"source_id": "...", "excerpt": "..."}`
- Bounded diagnostics (`termination_reason`, `observed_chunk_ids`, `retrieval_calls`, `tool_calls`,
  `model_calls`, `trace`), which the host treats strictly as untrusted candidate-reported diagnostics.

## Fast Local Smoke Verification

Inside a coding worker (or locally with `META_CORPUS_ROOT` pointed at a staged corpus snapshot), run:

```bash
cd seeds/robotics_rag
PYTHONPATH=src python -m robotics_rag.smoke
# Standalone single-question CLI run:
export META_CORPUS_ROOT=/path/to/frozen/corpus
export OPENAI_BASE_URL="$TARGET_BASE_URL" OPENAI_API_KEY="$TARGET_API_KEY" TARGET_MODEL="$TARGET_MODEL"
printf '%s\n' '{"question":"Your authorized robotics question"}' | bash run_candidate.sh
```
