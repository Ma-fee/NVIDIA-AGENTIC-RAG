# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Target selection and restart behavior for the MinerU pipeline."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_script(name: str):
    path = Path(__file__).resolve().parents[3] / "pipelines" / "robotics" / "parsing" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mineru_batch_parse = _load_script("mineru_batch_parse")
mineru_watchdog = _load_script("mineru_watchdog")

SAMPLE_NAME = "small_sample_document.pdf"


def _prepare_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    source = tmp_path / "pdf_originals"
    dest = tmp_path / "parsed"
    selected = source / "category" / SAMPLE_NAME
    selected.parent.mkdir(parents=True)
    selected.write_bytes(b"test pdf")
    other = source / "category" / "other.pdf"
    other.write_bytes(b"other test pdf")
    # An old sample output must not prevent normal parsing of this PDF.
    sample = dest / "category" / "mineru_vlm" / "full.md"
    sample.parent.mkdir(parents=True)
    sample.write_text("old sample", encoding="utf-8")
    monkeypatch.setattr(mineru_batch_parse, "SOURCE", source)
    monkeypatch.setattr(mineru_batch_parse, "DEST", dest)
    return source, selected


@pytest.mark.parametrize("single", [False, True])
def test_dry_run_selects_requested_pdf_even_with_old_sample(tmp_path, monkeypatch, single):
    source, selected = _prepare_sources(tmp_path, monkeypatch)
    called = []
    monkeypatch.setattr(mineru_batch_parse, "process", lambda pdf, token, dry_run: called.append((pdf, token, dry_run)))
    args = ["mineru_batch_parse.py", "--dry-run"]
    if single:
        args.extend(["--source", f"category/{SAMPLE_NAME}"])
    monkeypatch.setattr(sys, "argv", args)

    assert mineru_batch_parse.main() == 0
    assert {call[0] for call in called} == ({selected} if single else set(source.rglob("*.pdf")))
    assert all(token is None and dry_run for _, token, dry_run in called)


@pytest.mark.parametrize("bad_path", ["../outside.pdf", "/tmp/outside.pdf", "category/missing.pdf"])
def test_source_rejects_outside_or_missing_pdf(tmp_path, monkeypatch, bad_path):
    _prepare_sources(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["mineru_batch_parse.py", "--dry-run", "--source", bad_path])
    with pytest.raises(SystemExit) as exc:
        mineru_batch_parse.main()
    assert exc.value.code == 2


def test_failed_sync_is_reported_for_watchdog_retry(tmp_path, monkeypatch):
    _, selected = _prepare_sources(tmp_path, monkeypatch)
    seen = []
    monkeypatch.setattr(sys, "argv", ["mineru_batch_parse.py", "--source", f"category/{SAMPLE_NAME}"])
    monkeypatch.setattr(mineru_batch_parse, "token_value", lambda: "test-token")
    monkeypatch.setattr(mineru_batch_parse, "process", lambda path, token: seen.append(path) or "document-hash")
    monkeypatch.setattr(mineru_batch_parse, "heartbeat_loop", lambda stop: None)
    monkeypatch.setattr(mineru_batch_parse.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=1))

    assert mineru_batch_parse.main() == 1
    assert seen == [selected]


def test_watchdog_passes_source_to_child(tmp_path, monkeypatch):
    for name in ("WATCHDOG_LOCK", "WATCHDOG_PID", "CHILD_PID", "HEARTBEAT", "LOG"):
        monkeypatch.setattr(mineru_watchdog, name, tmp_path / name.lower())
    monkeypatch.setattr(mineru_watchdog.signal, "signal", lambda *args: None)
    commands = []

    def start_child(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(pid=123, poll=lambda: 0)

    monkeypatch.setattr(mineru_watchdog.subprocess, "Popen", start_child)
    monkeypatch.setattr(sys, "argv", ["mineru_watchdog.py", "--source", "category/sample document.pdf"])

    assert mineru_watchdog.main() == 0
    assert len(commands) == 1
    assert commands[0][-2:] == ["--source", "category/sample document.pdf"]
