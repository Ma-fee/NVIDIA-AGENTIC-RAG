# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from hashlib import sha256
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.pre_tokenizers import Whitespace

from pipelines.robotics.curation import curate_mineru_document as curator
from pipelines.robotics.curation.embedding_chunks import TextBudget
from pipelines.robotics.curation.embedding_chunks import build_chunks


def _block(text, page, kind="text"):
    return {
        "section_id": "sec:2",
        "subheading": "Example",
        "type": kind,
        "text": text,
        "source": {"pdf_page": page},
        "is_warning": False,
    }


def _words(limit):
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    return TextBudget(tokenizer, limit)


@pytest.mark.parametrize("limit", [4, 10])
def test_existing_semantic_block_is_unchanged_at_or_below_budget(limit):
    blocks = [_block("first paragraph", 1), _block("second paragraph", 2)]
    chunks, omitted = build_chunks(blocks, _words(limit))
    assert not omitted
    assert [chunk["text"] for chunk in chunks] == ["first paragraph\nsecond paragraph"]
    assert chunks[0]["sources"] == [block["source"] for block in blocks]


def test_only_oversized_text_splits_and_page_citations_stay_with_each_fragment():
    blocks = [_block("first paragraph", 1), _block("second paragraph is longer", 2), _block("end", 3)]
    budget = _words(3)
    chunks, omitted = build_chunks(blocks, budget)
    assert not omitted
    assert [chunk["sources"] for chunk in chunks] == [
        [{"pdf_page": 1}],
        [{"pdf_page": 2}],
        [{"pdf_page": 2}, {"pdf_page": 3}],
    ]
    assert "".join(chunk["text"] for chunk in chunks) == "\n".join(block["text"] for block in blocks)
    assert all(budget.count(chunk["text"]) <= budget.limit for chunk in chunks)


def test_multibyte_offsets_split_without_decoding_token_fragments():
    tokenizer = Tokenizer(BPE({char: n for n, char in enumerate(sorted(ByteLevel.alphabet()))}, []))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    budget = TextBudget(tokenizer, 4)
    original = "中文🙂é"
    chunks, omitted = build_chunks([_block(original, 4)], budget)
    assert not omitted
    assert "".join(chunk["text"] for chunk in chunks) == original
    assert all(budget.count(chunk["text"]) <= 4 for chunk in chunks)
    assert all(chunk["sources"] == [{"pdf_page": 4}] for chunk in chunks)


def test_tables_are_not_guessed_or_cut_and_prose_does_not_bridge_gaps():
    valid = "<table><tr><td>42</td></tr></table>"
    too_long = valid.replace("42", "extra words " * 40)
    blocks = [
        _block("before", 1),
        _block("", 2, "table"),
        _block("middle", 3),
        _block(too_long, 4, "table"),
        _block("after", 5),
        _block(valid, 6, "table"),
    ]
    chunks, omitted = build_chunks(blocks, _words(20))
    assert [chunk["text"] for chunk in chunks] == ["before", "middle", "after", valid]
    assert omitted == [
        {"pdf_page": 2, "reason": "table_without_searchable_text"},
        {"pdf_page": 4, "reason": "oversized_table"},
    ]


def test_curator_keeps_local_contents_section_and_remains_offline_by_default(tmp_path, monkeypatch):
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
    _words(20).tokenizer.save(str(tokenizer))
    output = tmp_path / "curator_trials" / "candidate"
    identity = SimpleNamespace(modify_document=lambda text: text)
    monkeypatch.setattr(curator, "ROOT", tmp_path)
    monkeypatch.setattr(curator, "load_curator_modifiers", lambda: (identity, identity, identity))
    monkeypatch.setattr(curator.subprocess, "run", lambda *_a, **_kw: pytest.fail("unexpected sync"))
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
        ],
    )
    curator.main()
    [chunk] = [json.loads(line) for line in (output / "chunks.jsonl").read_text().splitlines()]
    assert chunk["text"] == table
    [location] = chunk["occurrences"][0]["sources"]
    assert (location["pdf_page"], location["element_index"]) == (1, 2)
    report = json.loads((output / "report.json").read_bytes())
    assert report["omitted_text_regions"][0]["element_index"] == 3
    assert report["counts"]["max_chunk_tokens"] <= 20
    assert not (output / "image_groups.jsonl").exists()
    assert json.loads(source.read_bytes()) == raw
