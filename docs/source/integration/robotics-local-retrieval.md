<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Experimental local robotics retrieval service

For offline candidate preparation and checks, see [robotics corpus preparation](robotics-quality-audit.md).

`services/retrieval/` is a thin deployment entrypoint for a standalone, local-only retrieval service over curated MinerU output. The layered implementation lives under `services/robotics_knowledge/` (`domain`, `application`, `infrastructure`, `interfaces`). The service reads formal curated data from PostgreSQL's `robotics` schema (`documents`, `sections`, `chunks`, `image_assets`) and reads image objects from the S3-compatible store configured in `deploy/.env`. The retrieval service does not read local `curator_trials/` or `parsed/` directories.

The service is exposed to the Deep Researcher Agent workflow through the NAT source tool `sources/robotics_knowledge_search/` (`_type: robotics_knowledge_search`). The tool is registered as the `robotics_library` data source in `configs/config_web_default_llamaindex.yml`, so the source router, planner, shallow researcher, and deep-researcher workers can call it while the writer agent continues to synthesize from captured sources. It does not modify the main application's knowledge-layer adapter or its Chroma collections.

The service uses SiliconFlow's `Qwen/Qwen3-VL-Embedding-8B` for text, tables, images, and text queries. It does **not** call NVIDIA-hosted or NVIDIA model APIs. LlamaIndex's Chroma vector-store query performs dense similarity retrieval; Chroma persists separate text and image collections. Text/table retrieval is hybrid: dense results are combined with a local SQLite lexical BM25-style index (CJK unigrams/bigrams plus Latin code tokens) using reciprocal rank fusion. The lexical index also stores parsed table rows for row-level matching and section/subheading context for section-title queries. There is no reranker and no caption/OCR generation.

A local SQLite catalog keeps ingestion jobs, index state, lexical postings, fingerprints and an image vector-reuse cache. Image bytes are fetched from object storage and returned through local endpoints; the service returns all recorded occurrences. It indexes exact-pixel assets. Exact duplicates within each source document are represented once. Across documents, `sync_library` hashes image content and stores identical images under one canonical object key (`library/images/<sha256><ext>`), records `content_sha256` and the original `source_name` in `image_assets`, and the retrieval index reuses cached image vectors when the same content fingerprint is ingested again. Raw parsed MinerU files are still retained separately. Scores from dense, lexical and separate modality collections are not calibrated probabilities.

## Security and cost

This prototype has **no authentication or tenant isolation**. Bind only to `127.0.0.1` on a trusted machine and use a single Uvicorn worker. Do not expose it directly to the network, containers on an untrusted network, or the internet; use an authenticated, authorized deployment designed and reviewed for those environments. Other local users may be able to access the API. The `image_url` values are relative local endpoints, not presigned URLs, and responses do not implement the main application's knowledge `Chunk` schema.

Text and images sent for embedding leave the machine and are processed by SiliconFlow. Confirm document permissions and provider data handling first. Ingestion and search incur API charges. Never put the API key in source control, requests, or logs.

## Start

From the repository root, ensure `SILICONFLOW_API_KEY` is set in the shell and the formal storage settings are available in the ignored `deploy/.env` (`ROBOTICS_DATABASE_URL`, `ROBOTICS_S3_ENDPOINT`, `ROBOTICS_S3_REGION`, `ROBOTICS_S3_BUCKET`, `ROBOTICS_S3_ACCESS_KEY`, `ROBOTICS_S3_SECRET_KEY`):

```bash
.venv/bin/python -m uvicorn app:app \
  --app-dir services/retrieval --host 127.0.0.1 --port 8765 --workers 1
```

To verify the key is available without printing it, run `test -n "$SILICONFLOW_API_KEY" && echo configured`. A process started by systemd, cron, or another terminal does not necessarily inherit `.bashrc` variables. When the key is absent, health and navigation remain available; embedding requests fail with HTTP 503. Stop the server with Ctrl+C.

The SQLite catalog and Chroma files default to `retrieval_index/` under `ROBOTICS_DATA_ROOT` (or under `robotics_library/` if the data root is unset). Set `ROBOTICS_DATA_ROOT` to an absolute path outside the repository in `deploy/.env` to keep local data separate from source code. Preserve `ROBOTICS_INDEX_DIR` if you use a nondefault index; update it to the moved index's path before starting the service. An ignored `robotics_library` symlink can preserve compatibility with older commands that reference the repository-relative path. Structured source data is read from PostgreSQL and image bytes from S3; those stores are not moved by changing the local data root.

Optional settings:

| Variable | Default | Meaning |
| --- | --- | --- |
| `SILICONFLOW_BASE_URL` | `https://api.siliconflow.cn/v1` | HTTPS API base URL |
| `ROBOTICS_EMBED_MODEL` | `Qwen/Qwen3-VL-Embedding-8B` | Embedding model for both modalities |
| `ROBOTICS_EMBED_CONCURRENCY` | `2` | Shared maximum simultaneous API requests, 1–8 |
| `ROBOTICS_QUEUE_SIZE` | `16` | Maximum queued ingestion items, 1–256 |
| `ROBOTICS_API_TIMEOUT` | `90` | Request timeout in seconds |
| `ROBOTICS_DATABASE_URL` | `deploy/.env` | PostgreSQL DSN containing the `robotics` schema |
| `ROBOTICS_S3_ENDPOINT` / `ROBOTICS_S3_BUCKET` | `deploy/.env` | S3-compatible endpoint and bucket |
| `ROBOTICS_PUBLIC_BASE_URL` | empty | Optional `http://`/`https://` prefix for returned image URLs; use a trusted loopback or authenticated reverse-proxy URL, never direct public exposure |

A collection is bound to its configured embedding model. Use a new `ROBOTICS_INDEX_DIR` when changing models; do not mix embeddings from different models. Set the matching tokenizer and effective text token budget during offline curation; queries and image inputs still need to fit the provider limits. There is no model reranking.

## Agent tool integration

### Run with the official DeepSeek API

Use `configs/config_web_robotics_deepseek.yml` for a local Agent API that uses [DeepSeek's official API](https://api-docs.deepseek.com/) for chat and the robotics library as its only search source. The default chat model is `deepseek-flash`; set `DEEPSEEK_MODEL` to use another official model that supports tool calling. Put `DEEPSEEK_API_KEY` in the ignored `deploy/.env`. Continue to use `SILICONFLOW_API_KEY` only for Qwen embeddings in the separate retrieval service. Do not reuse the SiliconFlow key for DeepSeek.

Start the retrieval service first, then launch the Agent API from the repository root:

```bash
mkdir -p robotics_library/agent-environment
./scripts/start_as_skill.sh --config_file configs/config_web_robotics_deepseek.yml \
  --host 127.0.0.1 --port 8000
curl --noproxy '*' -fsS http://127.0.0.1:8000/health
curl --noproxy '*' -fsS http://127.0.0.1:8000/v1/data_sources
```

Set `ROBOTICS_RETRIEVAL_URL` if using a different loopback retrieval port. Check that `robotics_library` appears in the source list. Health and source listing do not test a model request. The profile sets `max_content_chars: 32768` as a per-result character guard and `max_tokens: 8192` as the model's maximum output tokens. Neither setting enforces a total input/output token budget; long histories and multiple tool results can exceed a desired context budget. Deep research can additionally truncate older tool messages. Treat this deployment as local and single-user. During a model-backed run, the query and retrieved excerpts may be sent to DeepSeek; confirm that this is permitted separately from embedding upload. Local Relay traces and checkpoints can contain research data; protect their state directory.

### Use PostgreSQL for local Agent state

The robotics profile supports `NAT_JOB_STORE_DB_URL` for jobs, ownership records, events, and artifacts, and `DEEP_RESEARCHER_CHECKPOINT_DB` for LangGraph checkpoints. Set both in the ignored `deploy/.env` before starting the Agent to override its SQLite defaults. For a local installation using one PostgreSQL database, use separate schemas for job storage and checkpoints. The job-store URL can use `postgresql+psycopg://`; the checkpointer requires a plain `postgresql://` URL. Select each schema through the connection's `search_path` and shell-quote URLs containing `&`. Neither setting changes the retrieval service's BM25 or Chroma index.

Changing a URL does not migrate historical data. Stop writers, take consistent SQLite backups that include committed WAL data, initialize the PostgreSQL tables with the installed runtime, and verify migrated job rows, linked ownership records, and event IDs before switching. Do not copy nonempty SQLite checkpoint tables directly into PostgreSQL: their storage formats differ and require a separately validated migration. Preserve both source databases for rollback. Once the new stores receive writes, reconcile those writes before reverting the URLs.

### Register and verify the search plugin

Install the NAT plugin in editable mode and make sure the retrieval service is running:

```bash
uv pip install --python .venv/bin/python --no-deps -e sources/robotics_knowledge_search
.venv/bin/python -m uvicorn app:app --app-dir services/retrieval --host 127.0.0.1 --port 8765 --workers 1
```

Set `ROBOTICS_RETRIEVAL_URL` if the service is on another local URL (default `http://127.0.0.1:8765`). In `configs/config_web_default_llamaindex.yml` the `robotics_library` source registers `robotics_knowledge_search`; agents with no explicit `tools:` list inherit it automatically, and the UI exposes it as a data-source toggle.

The tool's sole input is `query: str`. That shape lets the Deep Researcher source-tool wrapper expose the batch form `queries: str | list[str]` (up to the configured batch limit) without adding another agent-facing retrieval API. The planner uses it to check internal coverage, and researcher workers use it for evidence collection. The orchestrator delegates through `run_research_batch` and the writer never calls source tools directly.

Output follows the existing knowledge-layer citation contract. When all recorded occurrences are on one page, a result contains `Source: <filename>`, `Page: <page>`, and `Citation: <filename>, p.<page>` lines. For a chunk spanning pages or repeated on different pages, the tool lists candidate pages for verification and uses a filename-only citation: the current metadata does not map individual sentences to pages. This avoids asserting an unsupported single page but does not replace checking the original PDF. Results default to text/table modality because image entries currently have no caption text; change `modality` in the tool config only if image results without captions are useful for the workflow. Service timeouts, connection failures, and non-200 responses are returned as error strings rather than crashing the agent.

## Parse a single PDF

The resumable VLM parser and its watchdog accept `--source` with a PDF path relative to `robotics_library/pdf_originals/`. For example:

```bash
setsid .venv/bin/python -u pipelines/robotics/parsing/mineru_watchdog.py \
  --workers 1 --max-workers 1 --source '<category>/<document>/<document>.pdf' \
  >> robotics_library/mineru_watchdog.log 2>&1 &
```

Use `--dry-run --source '<category>/<document>/<document>.pdf'` with `mineru_batch_parse.py` to verify selection without contacting MinerU. Completed checkpoints are reused; this does not force a reparse of an existing completed segment. The watchdog retries failed parser or storage-sync runs; it exits after a successful run. Curate the completed result separately before starting retrieval ingestion.

## Batch curation

Run `.venv/bin/python -m pipelines.robotics.curation.curate_completed_documents --dry-run` to preview PDFs with complete, source-matching segments that are not yet marked curated in PostgreSQL. For a real run, replace `--dry-run` with `--tokenizer <local-tokenizer.json> --max-input-tokens <effective-text-tokens>` to clean them sequentially and sync to PostgreSQL and S3. Failed documents are reported without stopping the batch; rerun after fixing the failures. Run only one batch at a time. This does not build the retrieval index.

Curation sorts and deduplicates section page lists. If an intermediate numbered heading was not extracted, its children attach to the nearest existing numbered ancestor, or become root sections if none exists. Do not infer a language solely from the script heuristic: for a verified source-language mismatch, use the single-document curator's `--language` override and record the observed language and document ID in the source index. The optional `requested_document_id` and `requested_language` index fields preserve the original acquisition request separately.

## API and ingestion

`GET /health` reports configuration without disclosing the key. `GET /documents` lists curated documents, their SHA-256 IDs, and index status. `GET /documents/{id}/sections` and `GET /documents/{id}/sections/{section_id}` expose the existing navigation hierarchy.

Start one asynchronous ingestion using `POST /ingestions` with `{"document_id":"<id>"}`; it reads the document's `chunks` and `image_assets` from PostgreSQL and image bytes from S3. Poll `GET /ingestions/{job_id}` for counts and status. A second ingestion is rejected with 409 while one is active. A bounded queue and worker pool limit work in memory; ingestion and search share the embedding concurrency limit. Transient network and 429/5xx errors are retried with bounded backoff. Jobs and index status are recorded in local SQLite; interrupted and failed jobs are not resumed automatically. Submit the same document again to resume: unchanged items with existing vectors are skipped. Deletions of stale items occur after a successful complete ingestion. A partially indexed document is not searchable. These guarantees apply only to a single service process; multiple workers or independent processes sharing one index are unsupported.

`POST /chunk-search` returns ranked curated text/table chunks and accepts `ranking` as `bm25`, `dense`, or
`hybrid`. `exclude_chunk_ids` excludes chunks already shown in the current trajectory; ranking continues over a
larger candidate pool to fill `top_k`. `POST /section-chunks` reads one selected TOC section directly in PDF/TOC
order with `offset`, `limit` (1–100), and `include_descendants`; it does not embed a query or rank by BM25/vector.
These endpoints support the chunk-native NAT function group `robotics_chunk_tools` documented in the tool README.

`POST /search` accepts for example:

```json
{"query":"更换轴4电机","top_k":5,"modality":"both","document_id":"<id>","section_id":"sec:4.3.13","include_descendants":true}
```

`document_id` and `section_id` are optional, but `section_id` requires a document. Modality can be `text`, `image`, or `both`; text results include tables. Results contain document IDs, type, combined RRF score, and optional `dense_score` / `lexical_score`, text where available, all matching occurrence metadata and, for images, a `GET /images/{item_id}` path (relative by default, or prefixed by `ROBOTICS_PUBLIC_BASE_URL`). Text/table results include an `images` list for image references found in Markdown/HTML table content and rewrite those inline references to image endpoints; image results include `linked_chunks` drawn from direct references or matching section/page context. Table results include `table` metadata with the count of parsed text rows, explicit single-row column headers when available, and lexical row matches. Tables with cell spans or multiple HTML tables are marked `requires_html_context`: row matches are navigation hints, not a reconstruction of the header hierarchy. The NAT tool omits flattened row hints for these tables and uses the original HTML structure. When HTML exceeds the tool limit, it is omitted rather than cut mid-table; verify the cited PDF. For a linked image, `pages` lists only image pages that overlap the returned chunk occurrences; `page` is set only if that overlap identifies a single page. The image's `occurrences` still lists all recorded locations for the deduplicated asset. This bidirectional linking is derived from stored chunk text and image metadata; it does not generate captions or OCR text. Section filtering occurs before vector search and includes child sections by default. Check representative pages and citations before ingestion; results are not a complete PDF reconstruction. Only curated `text` and `table` chunks are eligible for ingestion or as linked text on image results. Manually reviewed `navigation` and `non_body` chunks retain their text and provenance in PostgreSQL but are not retrieval evidence. Replacing a document's curation regenerates its chunks; review and reapply any such classifications before reindexing it.

To baseline approximate-neighbor lookup without sending data to an embedding provider, stop index writers and run:

```bash
.venv/bin/python -m pipelines.robotics.retrieval.audit_ann <index-dir> --sample-size 256 --top-k 10
```

The audit uses a disposable local copy of `chroma/`, so allow temporary disk space for the index. It reports self-hits, other near-zero-distance hits (possible ties), and misses for each collection. Use `--probe-id` to replay a known item ID. This tests retrieval of stored vectors, not relevance for user questions.

## Evaluation

A small IRB 360 regression set lives at `tests/robotics_knowledge/retrieval/eval_cases_irb360.json`; run it against a running service with:

```bash
.venv/bin/python pipelines/robotics/retrieval/evaluate_retrieval.py
```

It calls the service with the configured embedding API, reports per-case hit rank plus Recall@k and MRR, and optionally writes JSON with `--output`. The corpus and cases are experimental; use this as a regression signal, not a universal quality guarantee.

Run the scoped tests with `.venv/bin/pytest tests/robotics_knowledge/retrieval`. Tests mock the embedding provider and use a fake PostgreSQL/S3 backend; they do not establish live API compatibility or retrieval quality.
