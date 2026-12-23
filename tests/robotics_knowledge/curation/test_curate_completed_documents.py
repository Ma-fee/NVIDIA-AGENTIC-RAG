# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for selecting completed documents for batch curation."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter


def _load_script():
    path = Path(__file__).resolve().parents[3] / "pipelines" / "robotics" / "curation" / "curate_completed_documents.py"
    spec = importlib.util.spec_from_file_location("curate_completed_documents", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


batch = _load_script()


def _make_pdf(path: Path, pages: int = 3) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    writer.add_metadata({"/Title": path.stem})
    for _ in range(pages):
        writer.add_blank_page(width=100, height=100)
    with path.open("wb") as stream:
        writer.write(stream)
    return batch.file_sha256(path)


def _make_part(parts: Path, start: int, end: int, source_hash: str, *, status: str = "complete") -> Path:
    part = parts / f"pages_{start:04d}_{end:04d}"
    output = part / "output"
    output.mkdir(parents=True)
    (output / "sample_content_list.json").write_text("[]", encoding="utf-8")
    (part / "state.json").write_text(
        json.dumps({"status": status, "source_sha256": source_hash, "page_start": start, "page_end": end}),
        encoding="utf-8",
    )
    return part


def test_completed_parts_requires_exact_cover_and_source_hash(tmp_path):
    pdf = tmp_path / "source.pdf"
    digest = _make_pdf(pdf)
    parts = tmp_path / "parts"
    _make_part(parts, 1, 2, digest)
    second = _make_part(parts, 3, 3, digest)
    assert batch.completed_parts(pdf, parts, digest)
    assert not batch.completed_parts(pdf, parts, "wrong-hash")

    (second / "output" / "sample_content_list.json").unlink()
    assert not batch.completed_parts(pdf, parts, digest)


@pytest.mark.parametrize("ranges", [[(1, 1), (3, 3)], [(1, 2), (2, 3)], [(1, 4)]])
def test_completed_parts_rejects_gaps_overlaps_and_excess(tmp_path, ranges):
    pdf = tmp_path / "source.pdf"
    digest = _make_pdf(pdf)
    parts = tmp_path / "parts"
    for start, end in ranges:
        _make_part(parts, start, end, digest)
    assert not batch.completed_parts(pdf, parts, digest)


def test_completed_parts_rejects_invalid_or_unfinished_state(tmp_path):
    pdf = tmp_path / "source.pdf"
    digest = _make_pdf(pdf)
    parts = tmp_path / "parts"
    part = _make_part(parts, 1, 3, digest, status="submitted")
    assert not batch.completed_parts(pdf, parts, digest)
    (part / "state.json").write_text("not json", encoding="utf-8")
    assert not batch.completed_parts(pdf, parts, digest)


def test_main_skips_curated_and_continues_after_failure(tmp_path, monkeypatch):
    source = tmp_path / "pdf_originals"
    parsed = tmp_path / "parsed"
    curated = tmp_path / "curator_trials"
    documents = []
    for name, status in [("a", "not_curated"), ("b", "curated"), ("c", "not_curated")]:
        pdf = source / "category" / name / f"{name}.pdf"
        digest = _make_pdf(pdf, pages=1)
        _make_part(parsed / "category" / name / name / "mineru_vlm_parts", 1, 1, digest)
        documents.append(SimpleNamespace(id=digest, curation_status=status))
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "SOURCE", source)
    monkeypatch.setattr(batch, "PARSED", parsed)
    monkeypatch.setattr(batch, "CURATED", curated)
    monkeypatch.setattr(batch.Settings, "from_env", lambda: SimpleNamespace(database_url="test"))
    monkeypatch.setattr(batch, "PostgresCatalog", lambda dsn: SimpleNamespace(documents=lambda **kwargs: documents))
    tokenizer = tmp_path / "tokenizer.json"
    monkeypatch.setattr(
        sys, "argv", ["curate_completed_documents.py", "--tokenizer", str(tokenizer), "--max-input-tokens", "137"]
    )
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=1 if command[4].endswith("a.pdf") else 0)

    monkeypatch.setattr(batch.subprocess, "run", run)
    assert batch.main() == 1
    assert all(command[1:3] == ["-m", "pipelines.robotics.curation.curate_mineru_document"] for command, _ in calls)
    assert [Path(command[4]).name for command, _ in calls] == ["a.pdf", "c.pdf"]
    assert all(
        command[-5:] == ["--tokenizer", str(tokenizer), "--max-input-tokens", "137", "--sync"] for command, _ in calls
    )
    assert all(kwargs["env"]["ROBOTICS_DATA_ROOT"] == str(tmp_path) for _, kwargs in calls)
