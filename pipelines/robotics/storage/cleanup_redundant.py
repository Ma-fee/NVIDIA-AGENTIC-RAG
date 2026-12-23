#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Remove heavy, regenerable MinerU artifacts after verifying their outputs exist.

The default is a dry run. Pass --apply to unlink files. Incomplete parse parts are
never touched. Retained: original PDFs, images, content_list.json, full.md,
state.json, layout_boxes.pdf, *_origin.pdf, and all curated/metadata files.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from robotics_knowledge.application.library_sync import artifact_type_for

TARGET_TYPES = {
    "result_zip",
    "part_input_pdf",
    "full_html",
    "full_docx",
    "full_tex",
    "model_json",
    "layout_json",
    "content_list_v2_json",
}


def candidates(root: Path):
    parsed = root / "parsed"
    if not parsed.exists():
        return
    for parts_root in parsed.rglob("mineru_vlm_parts"):
        for part in sorted(p for p in parts_root.iterdir() if p.is_dir()):
            state_path = part / "state.json"
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            output = part / "output"
            content_lists = list(output.glob("*_content_list.json")) if output.exists() else []
            if state.get("status") != "complete" or len(content_lists) != 1:
                continue
            for path in part.rglob("*"):
                if path.is_file():
                    rel = path.relative_to(part).as_posix()
                    if artifact_type_for(path.name, rel) in TARGET_TYPES:
                        yield path

    for sample in parsed.rglob("mineru_vlm"):
        if "mineru_vlm_parts" in sample.parts:
            continue
        content_lists = list(sample.glob("*_content_list.json"))
        if not (sample / "full.md").is_file() or len(content_lists) != 1:
            continue
        for path in sample.rglob("*"):
            if path.is_file():
                rel = path.relative_to(sample).as_posix()
                if artifact_type_for(path.name, rel) in TARGET_TYPES:
                    yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    counts = Counter()
    sizes = Counter()
    targets = list(candidates(args.source_root.resolve()))
    for path in targets:
        rel = path.as_posix()
        kind = next(
            (
                k
                for k in ("result.zip", "input.pdf", "full.html", "full.docx", "full.tex", "layout.json")
                if rel.endswith(k)
            ),
            None,
        )
        if rel.endswith("_model.json"):
            kind = "model_json"
        elif rel.endswith("_content_list_v2.json"):
            kind = "content_list_v2"
        kind = kind or "other"
        counts[kind] += 1
        sizes[kind] += path.stat().st_size
    total = sum(sizes.values())
    print(
        json.dumps(
            {
                "apply": args.apply,
                "files": len(targets),
                "bytes": total,
                "MB": round(total / 1048576, 1),
                "by_type": {k: {"files": counts[k], "MB": round(v / 1048576, 1)} for k, v in sizes.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if not args.apply:
        return
    deleted = 0
    for path in targets:
        try:
            path.unlink()
            deleted += 1
        except FileNotFoundError:
            pass
    print(f"deleted {deleted} files")


if __name__ == "__main__":
    main()
