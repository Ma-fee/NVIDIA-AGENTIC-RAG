# Robotics RAG Target Seed (`seeds/robotics_rag`)

This self-contained project is the evolvable **Target Harness** for grounded technical-manual QA.
You may freely refactor or replace any file, retrieval algorithm, query planner, reranker, or
multi-step verification loop inside this repository, as long as `bash run_candidate.sh` preserves
the host evaluation stdin/stdout contract below.

## Immutable Host Evaluation Contract

- **Entrypoint**: `bash run_candidate.sh`
- **Input (`stdin`)**: One JSON line `{"question": "<user question>"}`
- **Environment supplied by worker**:
  - `META_CORPUS_ROOT` (default `/corpus`): read-only frozen SQLite corpus (`catalog.sqlite3`, optional `documents.json`, optional `chroma/`, optional `wheels/`)
  - `OPENAI_BASE_URL` & `OPENAI_API_KEY`: host gateway endpoint; model must use `TARGET_MODEL` (default `"host-pinned"`) or an explicitly provisioned gateway alias (such as `META_EMBEDDING_MODEL`)
  - `/scratch`: writable scratch directory for temporary caches (e.g., `/scratch/chroma`)
- **Output (`stdout`)**: One JSON object:
  ```json
  {
    "status": "answered" | "insufficient_evidence",
    "answer": "Grounded answer preserving conditions, units, and steps",
    "citations": ["chunk-id-1", "chunk-id-2"],
    "citation_evidence": {
      "derived-id": {"source_id": "original-corpus-chunk-id", "excerpt": "exact substring from corpus"}
    },
    "termination_reason": "submitted",
    "observed_chunk_ids": ["chunk-id-1", "chunk-id-2"],
    "retrieval_calls": 2,
    "tool_calls": 2,
    "model_calls": 3,
    "trace": [{"type": "tool", "name": "search_chunks", "status": "ok"}]
  }
  ```
  Constraints: `citations` has at most 20 unique non-empty IDs (`<= 256` chars each); `"answered"` requires at least 1 citation; `answer` is non-empty (`<= 30000` chars).

## Fast Local Smoke Check (3s, Zero Dataset Leakage)

Before running full `evaluate_snapshot`, verify retrieval and contract health locally:

```bash
PYTHONPATH=src python -m robotics_rag.smoke
```
