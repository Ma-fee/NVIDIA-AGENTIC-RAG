#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Curate every fully parsed PDF not yet marked curated in PostgreSQL.

Each document is processed by the single-document Curator script and synced to
PostgreSQL plus S3 before the next document starts. Failed documents are logged
and skipped so a later run can resume safely.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError
from robotics_knowledge.infrastructure.config import Settings
from robotics_knowledge.infrastructure.postgres import PostgresCatalog

REPO = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("ROBOTICS_DATA_ROOT", REPO / "robotics_library")).resolve()
SOURCE = ROOT / "pdf_originals"
PARSED = ROOT / "parsed"
CURATED = ROOT / "curator_trials"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def completed_parts(pdf: Path, parts_dir: Path, source_hash: str) -> bool:
    """Return whether complete, source-matching parts cover the PDF exactly once."""
    if not parts_dir.is_dir():
        return False
    try:
        page_count = len(PdfReader(pdf).pages)
        ranges = []
        for part_dir in sorted(parts_dir.glob("pages_*")):
            state = json.loads((part_dir / "state.json").read_text(encoding="utf-8"))
            if (
                not isinstance(state, dict)
                or state.get("status") != "complete"
                or state.get("source_sha256") != source_hash
            ):
                return False
            start, end = state.get("page_start"), state.get("page_end")
            if not isinstance(start, int) or not isinstance(end, int) or start < 1 or end < start:
                return False
            if not (part_dir / "output").is_dir() or len(list((part_dir / "output").glob("*_content_list.json"))) != 1:
                return False
            ranges.append((start, end))
    except (OSError, ValueError, PdfReadError):
        return False
    if not ranges:
        return False
    cursor = 1
    for start, end in sorted(ranges):
        if start != cursor:
            return False
        cursor = end + 1
    return cursor == page_count + 1


def output_directory(pdf: Path, source_root: Path, pdf_hash: str, curated_root: Path) -> Path:
    """Use a stable ID-prefixed directory, safe from title collisions."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", pdf.stem).strip("._-")[:72] or "document"
    relative = pdf.relative_to(source_root).as_posix()
    category = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(relative).parts[0])[:24]
    return curated_root / f"{pdf_hash[:12]}_{category}_{stem}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="process at most N eligible PDFs")
    parser.add_argument("--dry-run", action="store_true", help="list eligible documents without curation/sync")
    parser.add_argument("--tokenizer", type=Path, help="Local tokenizer.json for the embedding model")
    parser.add_argument("--max-input-tokens", type=int, help="Effective text token budget per embedding input")
    args = parser.parse_args()
    if not args.dry_run and (args.tokenizer is None or not args.max_input_tokens or args.max_input_tokens < 1):
        parser.error("curation requires --tokenizer and a positive --max-input-tokens")

    if not SOURCE.is_dir():
        parser.error(f"PDF source directory does not exist: {SOURCE}")

    if args.limit < 0:
        parser.error("--limit must be non-negative")

    catalog = PostgresCatalog(Settings.from_env().database_url)
    documents = {doc.id: doc for doc in catalog.documents(curated_only=False)}
    eligible: list[tuple[Path, Path, str]] = []
    pending: list[str] = []
    for pdf in sorted(SOURCE.rglob("*.pdf")):
        parts_dir = PARSED / pdf.relative_to(SOURCE).parent / pdf.stem / "mineru_vlm_parts"
        try:
            pdf_hash = file_sha256(pdf)
        except OSError:
            pending.append(pdf.name)
            continue
        if not completed_parts(pdf, parts_dir, pdf_hash):
            pending.append(pdf.name)
            continue
        document = documents.get(pdf_hash)
        if document is None:
            print(f"SKIP {pdf.name}: document is not registered in PostgreSQL", flush=True)
            continue
        if document.curation_status == "curated":
            print(f"SKIP {pdf.name}: already curated", flush=True)
            continue
        eligible.append((pdf, parts_dir, pdf_hash))

    print(
        f"Discovered {len(eligible)} fully parsed uncurated documents; "
        f"{len(pending)} PDFs have incomplete or missing segments.",
        flush=True,
    )
    if args.limit:
        eligible = eligible[: args.limit]
    if args.dry_run:
        for pdf, parts_dir, pdf_hash in eligible:
            print(f"READY {pdf_hash[:12]} {pdf} parts={parts_dir}", flush=True)
        return 0

    failures = 0
    for index, (pdf, parts_dir, pdf_hash) in enumerate(eligible, start=1):
        output = output_directory(pdf, SOURCE, pdf_hash, CURATED)
        print(f"[{index}/{len(eligible)}] CURATING {pdf.name}", flush=True)
        command = [
            sys.executable,
            "-m",
            "pipelines.robotics.curation.curate_mineru_document",
            str(parts_dir),
            str(pdf),
            "--output",
            str(output),
            "--tokenizer",
            str(args.tokenizer.resolve()),
            "--max-input-tokens",
            str(args.max_input_tokens),
            "--sync",
        ]
        result = subprocess.run(command, cwd=REPO, env={**os.environ, "ROBOTICS_DATA_ROOT": str(ROOT)}, check=False)
        if result.returncode:
            failures += 1
            print(f"[{index}/{len(eligible)}] FAILED {pdf.name} exit={result.returncode}; continuing", flush=True)
        else:
            print(f"[{index}/{len(eligible)}] COMPLETE {pdf.name} sha256={pdf_hash}", flush=True)
    print(f"Batch finished: eligible={len(eligible)} failures={failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
