# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from hashlib import sha256
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from pipelines.robotics.curation import curate_mineru_document as curator


@pytest.mark.parametrize("sync", [False, True])
def test_curator_preserves_local_evidence_and_sync_is_opt_in(tmp_path, monkeypatch, sync):
    pdf = tmp_path / "manual.pdf"
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.write(pdf)
    parts = tmp_path / "parts"
    part = parts / "pages_0001_0001"
    (part / "output").mkdir(parents=True)
    (part / "state.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "source_sha256": sha256(pdf.read_bytes()).hexdigest(),
                "page_start": 1,
                "page_end": 1,
            }
        )
    )
    table = "<table><tr><td>123</td></tr></table>"
    raw = [
        {"type": "header", "text": "header", "page_idx": 0},
        {"type": "text", "text": "目录", "text_level": 1, "page_idx": 0},
        {"type": "table", "table_body": table, "page_idx": 0},
        {"type": "table", "table_body": None, "page_idx": 0},
    ]
    source = part / "output" / "manual_content_list.json"
    source.write_text(json.dumps(raw))
    tokenizer = tmp_path / "tokenizer.json"
    word_tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    word_tokenizer.pre_tokenizer = Whitespace()
    word_tokenizer.save(str(tokenizer))
    output = tmp_path / "curator_trials" / "candidate"
    identity = SimpleNamespace(modify_document=lambda text: text)
    monkeypatch.setattr(curator, "ROOT", tmp_path)
    monkeypatch.setattr(curator, "load_curator_modifiers", lambda: (identity, identity, identity))
    calls = []

    def run(command, **kwargs):
        assert (output / "report.json").is_file() and (output / "chunks.jsonl").is_file()
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(curator.subprocess, "run", run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "curate_mineru_document",
            str(parts),
            str(pdf),
            "--output",
            str(output),
            "--tokenizer",
            str(tokenizer),
            "--max-input-tokens",
            "20",
            *(["--sync"] if sync else []),
        ],
    )
    curator.main()
    if sync:
        assert calls == [
            (
                [
                    sys.executable,
                    str(curator.REPO / "pipelines" / "robotics" / "storage" / "sync_library.py"),
                    "--source-root",
                    str(tmp_path),
                    "--document-id",
                    sha256(pdf.read_bytes()).hexdigest(),
                ],
                {"cwd": curator.REPO, "check": False},
            ),
        ]
    else:
        assert not calls
    [chunk] = [json.loads(line) for line in (output / "chunks.jsonl").read_text().splitlines()]
    assert chunk["text"] == table
    assert chunk["content_id"] == "c:" + sha256(("table\0" + table).encode()).hexdigest()[:20]
    [location] = chunk["occurrences"][0]["sources"]
    assert (location["pdf_page"], location["element_index"]) == (1, 2)
    report = json.loads((output / "report.json").read_bytes())
    assert report["omitted_text_regions"][0]["element_index"] == 3
    assert report["counts"]["max_chunk_tokens"] <= 20
    assert not (output / "image_groups.jsonl").exists()
    assert json.loads(source.read_bytes()) == raw
