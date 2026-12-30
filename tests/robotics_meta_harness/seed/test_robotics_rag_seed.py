# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the standalone seeds/robotics_rag Target Seed and directory_snapshot initializer."""

import json
import sqlite3
import sys
from pathlib import Path

import httpx
import pytest

from robotics_meta_harness.common.snapshot import directory_snapshot
from robotics_meta_harness.common.snapshot import extract_snapshot
from robotics_meta_harness.common.storage import BoundaryError

SEED_ROOT = Path(__file__).resolve().parents[3] / "seeds/robotics_rag"


@pytest.fixture(autouse=True)
def seed_syspath(monkeypatch):
    monkeypatch.syspath_prepend(str(SEED_ROOT / "src"))


def build_seed_corpus(root: Path) -> Path:
    corpus = root / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    doc_id = "d" * 64
    (corpus / "documents.json").write_text(
        json.dumps({doc_id: {"title": "IRB 360 Service Manual", "category": "robotics", "pages": 12}})
    )
    with sqlite3.connect(corpus / "catalog.sqlite3") as db:
        db.execute("CREATE TABLE index_status(document_id TEXT PRIMARY KEY, status TEXT)")
        db.execute("CREATE TABLE items(id TEXT PRIMARY KEY, document_id TEXT, kind TEXT, text TEXT, occurrences TEXT)")
        db.execute("INSERT INTO index_status VALUES (?, 'ready')", (doc_id,))
        db.execute(
            "INSERT INTO items VALUES (?, ?, 'text', ?, ?)",
            (
                "chunk-1",
                doc_id,
                "IRB-360 brake release requires 24 V DC supply.",
                json.dumps([{"section_id": "sec:4.2", "subheading": "Brake release", "pdf_page": 5}]),
            ),
        )
        db.execute(
            "INSERT INTO items VALUES (?, ?, 'table', ?, ?)",
            (
                "table-1",
                doc_id,
                "<table><tr><th>Axis</th><th>Torque</th></tr><tr><td>Axis 1</td><td>45 Nm</td></tr></table>",
                json.dumps([{"section_id": "sec:4.2.1", "subheading": "Torque specs", "pdf_page": 6}]),
            ),
        )
    return corpus


def test_real_robotics_rag_seed_archives_deterministically_without_host_code(tmp_path):
    rev1, snap1 = directory_snapshot(SEED_ROOT)
    rev2, snap2 = directory_snapshot(SEED_ROOT)
    assert rev1 == rev2 and snap1 == snap2
    assert len(snap1) < 200_000
    checkout = tmp_path / "extracted"
    checkout.mkdir()
    extract_snapshot(snap1, checkout, 5 * 1024 * 1024)
    assert (checkout / "run_candidate.sh").is_file()
    assert (checkout / "src/robotics_rag/retriever.py").is_file()
    assert not (checkout / "src/robotics_meta_harness").exists()
    assert not (checkout / ".git").exists()


def test_directory_snapshot_ignores_secrets_and_rejects_escaping_symlinks(tmp_path):
    seed = tmp_path / "custom_seed"
    seed.mkdir()
    (seed / "main.py").write_text("print('ok')\n")
    (seed / ".env").write_text("SECRET_VALUE=should_not_be_archived\n")  # pragma: allowlist secret
    (seed / "__pycache__").mkdir()
    (seed / "__pycache__/main.cpython-313.pyc").write_bytes(b"bytecode")
    _, raw = directory_snapshot(seed)
    assert b"should_not_be_archived" not in raw and b"bytecode" not in raw

    outside = tmp_path / "outside.txt"
    outside.write_text("host file")
    (seed / "abs_escape.txt").symlink_to(outside)
    with pytest.raises(BoundaryError, match="unsafe symlink"):
        directory_snapshot(seed)
    (seed / "abs_escape.txt").unlink()
    (seed / "rel_escape.txt").symlink_to("../outside.txt")
    with pytest.raises(BoundaryError, match="escapes seed root"):
        directory_snapshot(seed)


async def test_in_process_retriever_handles_hyphenated_codes_tables_toc_and_smoke(tmp_path, monkeypatch):
    from robotics_rag.retriever import CorpusRetriever
    from robotics_rag.smoke import run_smoke

    corpus = build_seed_corpus(tmp_path)
    retriever = CorpusRetriever(corpus, scratch_root=tmp_path / "scratch")
    docs = retriever.list_documents()
    assert len(docs) == 1 and docs[0]["title"] == "IRB 360 Service Manual"

    sections = retriever.list_sections("d" * 64)
    assert {sec["id"] for sec in sections} == {"sec:4.2", "sec:4.2.1"}
    sec_chunks = retriever.read_section_chunks("d" * 64, "sec:4.2", include_descendants=True)
    assert {c["id"] for c in sec_chunks["chunks"]} == {"chunk-1", "table-1"}

    # Hyphenated code tokenization matches 'IRB 360' against 'IRB-360', and table cells match '45 Nm'.
    hit_code = await retriever.search_chunks("IRB 360 brake 24 V", top_k=2)
    assert hit_code["chunks"][0]["id"] == "chunk-1"
    hit_table = await retriever.search_chunks("Axis 1 Torque 45 Nm", top_k=2)
    assert hit_table["chunks"][0]["id"] == "table-1"

    monkeypatch.setenv("META_CORPUS_ROOT", str(corpus))
    monkeypatch.setenv("META_RETRIEVAL_SCRATCH", str(tmp_path / "scratch"))
    smoke = await run_smoke(live_model=False)
    assert smoke["ok"] is True and smoke["retrieved_count"] >= 1


async def test_rag_agent_recovers_from_unobserved_citation_and_submits_grounded_answer(tmp_path):
    from robotics_rag.agent import RAGAgent
    from robotics_rag.config import TargetSettings
    from robotics_rag.retriever import CorpusRetriever

    corpus = build_seed_corpus(tmp_path)
    retriever = CorpusRetriever(corpus, scratch_root=tmp_path / "scratch")
    settings = TargetSettings(
        corpus_root=corpus,
        scratch_root=tmp_path / "scratch",
        model="host-pinned",
        base_url="http://gateway.local/v1",
    )
    turns = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        turns.append(body)
        step = len(turns)
        if step == 1:
            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc-1",
                        "type": "function",
                        "function": {
                            "name": "search_chunks",
                            "arguments": json.dumps({"query": "IRB 360 brake release"}),
                        },
                    }
                ],
            }
        elif step == 2:
            # First attempt cites an unobserved hallucinated ID -> agent prompts one self-correction!
            msg = {
                "role": "assistant",
                "content": json.dumps(
                    {"status": "answered", "answer": "Requires 24 V DC.", "citations": ["hallucinated-id"]}
                ),
            }
        else:
            msg = {
                "role": "assistant",
                "content": json.dumps({"status": "answered", "answer": "Requires 24 V DC.", "citations": ["chunk-1"]}),
            }
        return httpx.Response(200, json={"choices": [{"message": msg}]})

    agent = RAGAgent(settings, retriever, http_transport=httpx.MockTransport(handler))
    outcome = await agent.run("What voltage is required for IRB 360 brake release?")
    assert outcome["status"] == "answered"
    assert outcome["termination_reason"] == "submitted"
    assert outcome["citations"] == ["chunk-1"]
    assert outcome["model_calls"] == 3 and outcome["retrieval_calls"] == 1
    assert "chunk-1" in outcome["observed_chunk_ids"]
    assert sys.modules["robotics_rag.agent"] is not None
