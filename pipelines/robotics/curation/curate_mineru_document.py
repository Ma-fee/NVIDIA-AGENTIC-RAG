#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare one complete MinerU document for retrieval without modifying its source.

Load the lightweight Curator modifiers directly, without starting its full
Xenna/Ray runtime. Storage sync is an explicit CLI option.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

from pipelines.robotics.curation.document_curation import DocumentCurationOptions
from pipelines.robotics.curation.document_curation import curate_document
from pipelines.robotics.curation.document_curation import normalize_navigation

__all__ = ["main", "normalize_navigation"]

REPO = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("ROBOTICS_DATA_ROOT", REPO / "robotics_library")).resolve()
CURATOR = Path(os.environ.get("ROBOTICS_CURATOR_SOURCE", REPO.parent / "Curator" / "nemo_curator"))
DEPS = Path(os.environ.get("ROBOTICS_CURATOR_DEPS", ROOT / ".curator_deps"))
sys.path.insert(0, str(DEPS))


def load_curator_modifiers():
    # Avoid heavy package __init__ only; execute the unmodified Curator source.
    names = [
        "nemo_curator",
        "nemo_curator.stages",
        "nemo_curator.stages.text",
        "nemo_curator.stages.text.modifiers",
        "nemo_curator.stages.text.modifiers.string",
        "nemo_curator.stages.text.modifiers.unicode",
    ]
    for name in names:
        mod = types.ModuleType(name)
        mod.__path__ = [str(CURATOR.joinpath(*name.split(".")[1:]))]
        sys.modules[name] = mod

    def load(name, file):
        spec = importlib.util.spec_from_file_location(name, CURATOR / file)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    load("nemo_curator.stages.text.modifiers.doc_modifier", "stages/text/modifiers/doc_modifier.py")
    line = load(
        "nemo_curator.stages.text.modifiers.string.line_remover", "stages/text/modifiers/string/line_remover.py"
    )
    nl = load(
        "nemo_curator.stages.text.modifiers.string.newline_normalizer",
        "stages/text/modifiers/string/newline_normalizer.py",
    )
    uni = load(
        "nemo_curator.stages.text.modifiers.unicode.unicode_reformatter",
        "stages/text/modifiers/unicode/unicode_reformatter.py",
    )
    return (
        line.LineRemover(["下一页继续", "续前页", "Continued on next page", "Continued from previous page"]),
        nl.NewlineNormalizer(),
        uni.UnicodeReformatter(unescape_html=False, fix_encoding=True, normalization="NFKC"),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts_dir", type=Path)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True, help="Local tokenizer.json for the embedding model")
    ap.add_argument(
        "--max-input-tokens", type=int, required=True, help="Effective text token budget per embedding input"
    )
    ap.add_argument("--language", default="auto", help="Language code override, or auto (Han/Latin heuristic)")
    ap.add_argument(
        "--sync",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Explicitly sync curated output to S3/PostgreSQL after curation",
    )
    args = ap.parse_args()
    if args.max_input_tokens < 1:
        ap.error("--max-input-tokens must be positive")
    if args.sync and not args.output.resolve().is_relative_to((ROOT / "curator_trials").resolve()):
        ap.error("--sync requires --output under ROBOTICS_DATA_ROOT/curator_trials")
    result = curate_document(
        DocumentCurationOptions(
            parts_dir=args.parts_dir,
            pdf=args.pdf,
            output=args.output,
            tokenizer=args.tokenizer,
            max_input_tokens=args.max_input_tokens,
            language=args.language,
        ),
        load_curator_modifiers,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.sync:
        sync_script = REPO / "pipelines" / "robotics" / "storage" / "sync_library.py"
        completed = subprocess.run(
            [sys.executable, str(sync_script), "--source-root", str(ROOT), "--document-id", result["pdf_sha256"]],
            cwd=REPO,
            check=False,
        )
        if completed.returncode != 0:
            raise SystemExit(f"Sync failed with exit code {completed.returncode}")


if __name__ == "__main__":
    main()
