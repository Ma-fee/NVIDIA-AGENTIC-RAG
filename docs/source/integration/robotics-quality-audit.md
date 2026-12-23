<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics corpus preparation and checks

The corpus is for retrieval with PDF citations, not exact reconstruction of PDF layout. Keep original PDFs and MinerU results unchanged. PostgreSQL stores curated chunks, navigation and image metadata; S3 stores the source files and attachments. Chroma is derived from the curated data. See [local retrieval](robotics-local-retrieval.md) for ingestion and evaluation.

## Prepare a retrieval candidate

Use the tokenizer JSON for the exact embedding model, not a character count or the lexical search tokenizer. The Qwen model's [8B release](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/tree/2c4565515e0f265c6511776e7193b22c0968ddc7) publishes a 32k context. Set the **effective text budget** for your provider and deployment, allowing for wrappers or special tokens. The context in the model card does not by itself establish the provider's payload limit. The following command treats the validated payload budget and downloaded tokenizer as inputs:

```bash
.venv/bin/python -m pipelines.robotics.curation.curate_mineru_document \
  <parts-dir> <original.pdf> --output <scratch-candidate-dir> --no-sync \
  --tokenizer <local-tokenizer.json> --max-input-tokens <effective-text-tokens>
```

The offline curator checks source identity and complete parse segment coverage, removes explicit headers/footers and pagination noise, and retains page references. It keeps existing section/subheading text groups and individual tables intact if they fit. Only over-budget prose is split, preferring existing block or line boundaries; each resulting fragment points to the source elements it contains. Empty tables, tables without searchable text, and over-budget HTML tables are omitted from text indexing and listed with source coordinates and reason in `report.json`. Do not cut HTML tables across cells: that can separate a value from its units or warning. Table images can still be indexed separately. Do not infer that a section is a table of contents from its heading alone. Exact duplicates retain all occurrences; images are deduplicated by exact pixels.

`report.json` records the tokenizer digest, budget, maximum chunk token count and omitted regions. A clean report does not imply full coverage or guarantee that retained text matches the PDF. Check representative citations and any omissions affecting the meaning of neighboring content before promoting a candidate. Missing search results are not evidence that the PDF lacks the content.

## Check structure and inventory

```bash
.venv/bin/python -m pipelines.robotics.curation.audit_curated_quality <candidate-root>
.venv/bin/python -m pipelines.robotics.storage.audit_library_inventory
```

The first command checks artifact schemas, counts, navigation, source pages and references. Put each candidate document in a subdirectory of the candidate root. The second compares local reports with read-only PostgreSQL counts and S3 keys; run it during an idle sync window. It checks inventory, not object bytes or semantic fidelity. Neither command changes the corpus or sends it to a model provider.

After verifying candidate citations, measure retrieval with the [regression cases](robotics-local-retrieval.md#evaluation) against a separate candidate index. Ingestion and search on that service may send content to the configured provider; review data permissions and cost first. Offline candidate generation does not change the existing index.
