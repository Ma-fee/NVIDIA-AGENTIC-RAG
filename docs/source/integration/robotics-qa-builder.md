<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics QA dataset builder

The `qa_builder_agent` NAT entry point runs a **Deep Agents author and a separate Deep Agents reviewer**. It replaces the previous default QA generation path. It does not invoke Target or use a fixed research sequence. The former adversarial QA game workflow has been removed.

## Agent capabilities and boundaries

- The author browses categories and manuals, navigates section trees, searches and pages through evidence, checks coverage against the existing bank, and submits or revises cases. Deep Agents provides planning and a per-thread virtual filesystem (`StateBackend`); it does not expose a host shell or host filesystem. `coverage-design` and `manual-grounding` are discoverable skills loaded on demand.
- The catalog supplies the category labels. For the current ABB collection these are maintenance and repair, troubleshooting, control and operation, programming and simulation, communication and integration, safety, installation and deployment, process applications, and specifications and selection. Coverage is reported as counts, not hard-coded quotas.
- Only a submission with exact text/table passages observed in the current invocation reaches review. The host resolves text and provenance again from the frozen SQLite catalog rather than accepting the retrieval service's text or the model's claims. Each submission gets a fresh reviewer graph with read-only research tools, not the author's history or bank. Reviewer feedback can guide revision; model approval is not human approval.
- Skills and middleware guide tool use; the agent controls its own research sequence. Transient tool failures are returned without exception details. Corpus or storage integrity errors fail closed. Image-only questions are not supported in this version.

## Run with real models

Stage the same corpus you intend to use for evaluation. The `--documents` argument accepts an operator-reviewed library `document_index.json` list (joined on PDF SHA-256), or a projected metadata mapping keyed by index document ID. The staged metadata must include a category for every ready document. Start the local Retrieval Service against **that same snapshot**, not a mutable corpus. See [local offline retrieval](robotics-local-retrieval.md) for service setup.

```bash
set -a; . deploy/.env; set +a
unset ALL_PROXY all_proxy
export META_CORPUS_SNAPSHOT=/private/path/to/staged-corpus
export ROBOTICS_RETRIEVAL_URL=http://127.0.0.1:8765
nat run --config_file configs/config_cli_robotics_qa_builder.yml \
  --input 'Generate one realistic specification question grounded in a named manual and relevant operating conditions.'
```

The profile uses `META_*` for the author and `JUDGE_*` for the reviewer. An explicit sample count in the task is a requested yield, not a tool or model budget. For repeated batches into the same bank, pass `{"question":"...","session_id":"..."}`. Optional `checkpoint_path` stores conversation state and requires that session ID. Checkpoints, retrieval packets sent to providers, and bank records may contain corpus text; use only approved models and private storage. Serialize invocations writing to the same bank. Previously seen evidence must be retrieved again before a new submission.

## Review, publish, and reuse

Each model-reviewed case is a private content-addressed `<sha256>.json` record in the session directory. The record includes the question and reference answer, exact quotes, capability, family, document/section/page provenance, review verdict, and corpus digest. It is still `pending_review`. Inspect for technical correctness, duplicate or translated variants, corpus artifacts, and appropriate coverage before selecting it. Safety-critical cases require qualified human review.

An operator prepares an approval JSON with nonempty `development` and `holdout` lists of approved record hashes. From the trusted host, publish it once to a new directory (for example `robotics-qa-v1`):

```bash
python -m robotics_meta_harness.dataset.publish \
  --corpus "$META_CORPUS_SNAPSHOT" \
  --bank /private/path/to/session-bank \
  --approval /private/path/to/approval.json \
  --output /private/path/to/robotics-qa-v1
```

The manifest's `approved_records` maps each published case ID to its approved bank record digest. This is
host publication provenance, not a digital signature or expert human approval; never overwrite an existing
published directory—publish a newly reviewed version instead. Formal Meta evaluation requires
`META_CORPUS_SNAPSHOT` and `META_BENCHMARK_MANIFEST` and rejects missing files, changed
answers/questions/reference IDs, changed corpus data, digest mismatches, missing approval provenance or
approval entries that do not cover exactly the published cases.

Publication rejects reused case IDs, normalized questions, case families, source documents, and identical normalized evidence text **across** splits (case IDs and questions are also required to be unique within each split). It validates the selected records and corpus again and refuses to overwrite a version. This does not detect every semantic duplicate, related edition, or prior exposure; review those before publication. A holdout must not contain cases previously exposed to Target or Meta optimization. The authoring bank and approval plan are host-owned and must never enter a candidate snapshot, development tool, or shared experiment log.

Use the resulting `development.json` and `holdout.json` as `META_DEVELOPMENT_DATASET` and `META_HOLDOUT_DATASET` and `manifest.json` as `META_BENCHMARK_MANIFEST` with the [Meta Harness evaluator](robotics-meta-research.md). The manifest records both split digests, provenance record IDs, the corpus digest and approval metadata. Retain the original snapshot and use the *same* splits, corpus, evaluator and judge settings for paired comparisons; publish a new version instead of editing a published file. Keep the holdout file and manifest host-only. Generation alone does not measure difficulty, Target improvement, or generalization.

## Design references

- [Deep Agents skills](https://docs.langchain.com/oss/python/deepagents/skills): progressive disclosure and state-local skill injection.
- [Agent Skills](https://www.anthropic.com/research/equipping-agents-for-the-real-world-with-agent-skills): concise, discoverable skills with optional detail.
- [Writing effective tools for agents](https://www.anthropic.com/research/writing-tools-for-agents): distinct tool roles, useful outputs and realistic tool evaluation.
