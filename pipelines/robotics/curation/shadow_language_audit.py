#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Experimental read-only Curator language detector comparison; never publishes results."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any


def load_detector(source: Path, model: Path) -> Any:
    """Load unmodified Curator filter modules without initializing the full Curator runtime."""
    for name in (
        "nemo_curator",
        "nemo_curator.stages",
        "nemo_curator.stages.text",
        "nemo_curator.stages.text.filters",
        "nemo_curator.stages.text.filters.fasttext",
    ):
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module

    def load(name: str, relative: str) -> Any:
        spec = importlib.util.spec_from_file_location(name, source / relative)
        if spec is None or spec.loader is None:
            raise RuntimeError("Cannot load Curator module")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    load("nemo_curator.stages.text.filters.doc_filter", "stages/text/filters/doc_filter.py")
    filters = load(
        "nemo_curator.stages.text.filters.fasttext.fasttext_filters", "stages/text/filters/fasttext/fasttext_filters.py"
    )
    detector = filters.FastTextLangId(model_path=str(model))
    detector.model_check_or_download()
    detector.load_model()
    return detector


def sample_chunks(path: Path, max_chars: int) -> str:
    parts = []
    total = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("text", "")
            if not isinstance(text, str):
                raise ValueError("Chunk text must be a string")
            if text:
                parts.append(text)
                total += len(text) + 1
            if total >= max_chars:
                break
    return " ".join(parts)[:max_chars]


def compare(root: Path, detector: Any, max_chars: int) -> dict[str, Any]:
    documents = []
    for report_path in sorted(root.glob("*/report.json")):
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            text = sample_chunks(report_path.parent / "chunks.jsonl", max_chars)
            prediction = ast.literal_eval(detector.score_document(text)) if text.strip() else None
            if prediction is not None and (
                not isinstance(prediction, list)
                or len(prediction) != 2
                or not isinstance(prediction[0], (int, float))
                or not isinstance(prediction[1], str)
            ):
                raise ValueError("Invalid detector result")
            documents.append(
                {
                    "document_id": report["pdf_sha256"],
                    "directory": report_path.parent.name,
                    "report_language": report["document_language"],
                    "predicted_language": prediction[1] if prediction else None,
                    "score": prediction[0] if prediction else None,
                    "sample_chars": len(text),
                    "status": "compared" if prediction else "insufficient_text",
                }
            )
        except (OSError, ValueError, KeyError, TypeError, SyntaxError) as exc:
            documents.append(
                {"directory": report_path.parent.name, "status": "error", "error_type": type(exc).__name__}
            )
    return {
        "scope": "experimental; first deduplicated chunks only; not ground truth or a production decision",
        "sampling": {"method": "first_chunk_characters", "max_chars": max_chars},
        "documents": documents,
        "documents_checked": len(documents),
        "differences": sum(
            d["status"] == "compared" and d["report_language"] != d["predicted_language"] for d in documents
        ),
        "not_compared": sum(d["status"] != "compared" for d in documents),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curator_root", type=Path)
    parser.add_argument("--curator-source", type=Path, required=True, help="Path to nemo_curator source directory")
    parser.add_argument("--model", type=Path, required=True, help="Local fastText language model file")
    parser.add_argument("--max-chars", type=int, default=30000)
    args = parser.parse_args()
    if not args.curator_root.is_dir() or args.max_chars < 1:
        print("Invalid input directory or sample limit", file=sys.stderr)
        return 2
    try:
        with args.model.open("rb") as stream:
            model_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        detector = load_detector(args.curator_source, args.model)
        result = compare(args.curator_root, detector, args.max_chars)
    except Exception as exc:
        print(f"Shadow audit failed: {type(exc).__name__}", file=sys.stderr)
        return 2
    result["model_sha256"] = model_hash
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if not result["documents_checked"] or result["not_compared"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
