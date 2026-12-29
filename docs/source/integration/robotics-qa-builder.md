<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics QA builder agent

The QA builder is a source resident NAT agent under `src/robotics_meta_harness/target_agent/qa_builder/`.
It creates pending review question candidates by interacting with the local chunk retrieval service.

The agent has no filesystem, PDF, MinerU, PostgreSQL, or object storage tool. Its only evidence tools are:

- `list_documents()` lists ready indexed documents.
- `list_sections(document_id)` lists section headings, hierarchy, and pages for navigation.
- `search_chunks(query, top_k, document_id, section_id, include_descendants)` runs hybrid search and can
  restrict results to a document or section. A section requires a document; descendants are included by default.
The model returns candidate JSON after exploration; the parser also accepts a JSON object wrapped in a code fence
or surrounding text. The workflow validates nonempty questions and answers, rejects duplicate questions and evidence
IDs that were not returned during the current run, then writes the accepted candidates. Search returns curated indexed
chunks with a stable index item ID, text, document ID,
and page list. Document and section metadata are discovery aids, not evidence.

## Dataset output

The configured output directory contains:

- `topics.tsv`: `qid`, `question`, and `answer` columns;
- `qrels.txt`: TREC rows `qid Q0 chunk_id 1`;
- `dataset.json`: dataset level `pending_review` metadata.

The chunk IDs in `qrels.txt` are the stable index item IDs. A question may have one or several positive
chunks. The dataset does not store a question type, reasoning trace, answer criteria, or generation graph.
Those are semantic judgments for review and evaluation, rather than part of the stable topic contract.

## Run

Start the local retrieval service first, then run:

```bash
nat run --config_file configs/config_cli_robotics_qa_builder.yml \
  --input "Generate up to 10 varied technical and operational QA candidates from the available chunk collection."
```

The output is always marked `pending_review`. Review the generated topics and qrels before importing them
into `robotics_evaluation` or sending any question to the Agent for a blind run.

## Runtime limits and recovery

`max_candidates` limits output count, not tool calls. Tool/model call quotas are unset; `recursion_limit`
(default 1000) is a graph safety ceiling. `timeout_seconds` applies to individual retrieval HTTP requests;
`task_timeout_seconds` is an optional external task deadline and defaults to null. Tool/argument/answer
errors are returned for correction instead of immediately ending the task.

## Resumable sessions

LangGraph checkpointing is disabled by default. Set `checkpoint_path` in the `qa_builder_agent` config to a
private SQLite file to enable it. With checkpointing enabled, submit JSON input with a stable `session_id`:

```json
{"question":"Continue exploring the robotics manual and create more QA candidates.","session_id":"manual-review-01"}
```

Requests with the same session ID resume the same LangGraph thread and its observed chunk evidence. Candidate
dataset files are stored under a session-specific subdirectory of `output_directory`. With checkpointing disabled,
a session ID still selects that subdirectory, but each invocation starts with fresh graph state.
