#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare one complete MinerU document for retrieval without modifying its source.

Uses Curator's actual lightweight modifiers directly from a checkout. Its package
initializer imports the full Xenna/Ray runtime, so this prototype loads these
independent Python modules under a private package namespace instead. No Curator
pipeline, GPU deduplication, or language-identification model is implied.
"""

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

from PIL import Image
from pypdf import PdfReader
from tokenizers import Tokenizer

from pipelines.robotics.curation.embedding_chunks import TextBudget
from pipelines.robotics.curation.embedding_chunks import build_chunks
from pipelines.robotics.curation.image_identity import pixel_digest
from pipelines.robotics.parsing.mineru_local_parts import iter_verified_parts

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


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def jsonl(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def image_fingerprint(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return rgb.size, pixel_digest(rgb)


def normalize_navigation(sections):
    """Sort page references and attach each section to its nearest existing ancestor."""
    for section in sections.values():
        section["pages"] = sorted(set(section["pages"]))
        parent = section["parent_id"]
        while parent and parent not in sections:
            ancestor = parent.rpartition(".")[0]
            parent = ancestor or None
        section["parent_id"] = parent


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
    tokenizer_bytes = args.tokenizer.read_bytes()
    budget = TextBudget(Tokenizer.from_buffer(tokenizer_bytes), args.max_input_tokens)
    args.output.mkdir(parents=True, exist_ok=True)
    line_remover, newline, unicode_fix = load_curator_modifiers()
    pdf_pages = len(PdfReader(args.pdf).pages)
    pdf_hash = sha(args.pdf.read_bytes())
    parts = [
        (args.parts_dir / part_name, start, elements)
        for part_name, start, _, elements in iter_verified_parts(args.parts_dir, pdf_hash, pdf_pages)
    ]
    all_text = "\n".join(
        text for _, _, data in parts for x in data if x.get("type") == "text" and isinstance(text := x.get("text"), str)
    )
    han = len(re.findall(r"[\u4e00-\u9fff]", all_text))
    latin = len(re.findall(r"[A-Za-z]", all_text))
    # Document-level heuristic, not a trained language classifier.
    lang = args.language if args.language != "auto" else ("zh" if han >= latin * 0.2 else "en")

    sections = {}
    blocks = []
    images = []
    cleaned_markdown = []
    noise = collections.Counter()
    section_key = "front"
    sections[section_key] = {
        "id": section_key,
        "number": None,
        "title": "Front matter",
        "parent_id": None,
        "pages": [],
        "subheadings": [],
    }
    subheading = ""
    warnings = {"危险", "警告", "小心", "注意", "DANGER", "WARNING", "CAUTION", "NOTICE"}
    # Numbered section titles provide optional navigation context, not an exclusion rule.
    numbered = re.compile(r"^(\d+(?:\.\d+){0,5})\s+([^\n]{1,100})$")
    for directory, start, data in parts:
        for idx, item in enumerate(data):
            typ = item.get("type", "")
            page = start + item["page_idx"]
            location = {"pdf_page": page, "bbox": item.get("bbox"), "part": directory.name, "element_index": idx}
            if typ in ("header", "footer", "page_number"):
                noise[typ] += 1
                continue
            raw = (
                item.get("text", "")
                if typ in ("text", "aside_text")
                else item.get("table_body", "")
                if typ == "table"
                else item.get("content", "")
            )
            raw = raw if isinstance(raw, str) else ""
            text = newline.modify_document(line_remover.modify_document(unicode_fix.modify_document(raw))).strip()
            if raw and not text and typ != "table":
                noise["pagination_line"] += 1
                continue
            if typ == "text" and text and item.get("text_level"):
                m = numbered.match(text)
                if m:
                    number, title = m.groups()
                    section_key = "sec:" + number
                    parent_num = number.rpartition(".")[0]
                    parent = "sec:" + parent_num if parent_num else None
                    if section_key not in sections:
                        sections[section_key] = {
                            "id": section_key,
                            "number": number,
                            "title": title,
                            "parent_id": parent,
                            "pages": [],
                            "subheadings": [],
                        }
                    if page not in sections[section_key]["pages"]:
                        sections[section_key]["pages"].append(page)
                    subheading = ""
                else:
                    subheading = text
                    if text and text not in sections[section_key]["subheadings"]:
                        sections[section_key]["subheadings"].append(text)
            if typ in ("image", "table"):
                paths = []
                if item.get("img_path"):
                    paths.append(item["img_path"])
                if typ == "table":
                    paths.extend(re.findall(r'<img[^>]+src=[\'"]([^\'"]+)', text))
                for rel in dict.fromkeys(paths):
                    path = directory / "output" / rel
                    if path.is_file():
                        images.append(
                            {
                                "source": str(path.resolve()),
                                "role": "table_image" if typ == "table" and rel == item.get("img_path") else "image",
                                "section_id": section_key,
                                **location,
                            }
                        )
            if typ not in ("text", "aside_text", "table", "image"):
                noise["other:" + typ] += 1
                continue
            if typ == "image":
                # Keep a navigable image reference in the human-readable output.
                image_path = directory / "output" / item.get("img_path", "")
                if image_path.is_file():
                    cleaned_markdown.append(f"![PDF page {page}]({image_path.resolve().as_uri()})")
                continue
            if not text and typ != "table":
                continue
            if typ == "table":
                # Resolve embedded image references relative to the source part.
                text_for_md = re.sub(
                    r"(<img[^>]+src=[\'\"])([^\'\"]+)",
                    lambda m: m.group(1) + (directory / "output" / m.group(2)).resolve().as_uri(),
                    text,
                )
                if text_for_md:
                    cleaned_markdown.append(text_for_md)
            elif item.get("text_level"):
                cleaned_markdown.append("## " + text)
            else:
                cleaned_markdown.append(text)
            blocks.append(
                {
                    "type": "table" if typ == "table" else ("heading" if item.get("text_level") else "text"),
                    "text": text,
                    "section_id": section_key,
                    "subheading": subheading,
                    "is_warning": subheading.upper() in warnings or text.upper() in warnings,
                    "source": location,
                }
            )

    # Include empty tables as boundaries so prose is not joined across a missing region.
    chunks, omitted = build_chunks(blocks, budget)
    blocks = [b for b in blocks if b["text"]]
    # Group identical text/table blocks, while retaining all contexts.
    seen = {}
    unique = []
    for b in blocks:
        key = (b["type"], b["text"])
        if key not in seen:
            obj = {
                "block_id": "b:" + sha((b["type"] + "\0" + b["text"]).encode())[:20],
                "type": b["type"],
                "text": b["text"],
                "occurrences": [],
            }
            seen[key] = obj
            unique.append(obj)
        seen[key]["occurrences"].append({k: v for k, v in b.items() if k not in ("type", "text")})

    # Exact chunks as reusable content, each occurrence retains its own section/sources.
    grouped_chunks = {}
    for c in chunks:
        key = (c["kind"], c["text"])
        if key not in grouped_chunks:
            grouped_chunks[key] = {
                "content_id": "c:" + sha((c["kind"] + "\0" + c["text"]).encode())[:20],
                "kind": c["kind"],
                "text": c["text"],
                "occurrences": [],
            }
        grouped_chunks[key]["occurrences"].append({k: v for k, v in c.items() if k not in ("kind", "text")})

    assets = {}
    for im in images:
        path = Path(im["source"])
        try:
            size, pix = image_fingerprint(path)
        except (OSError, Image.DecompressionBombError):
            noise["unreadable_image"] += 1
            continue
        if pix not in assets:
            assets[pix] = {
                "asset_id": "img:" + pix[:20],
                "size": list(size),
                "source": im["source"],
                "occurrences": [],
            }
        assets[pix]["occurrences"].append(im)
    # Pages on sections include all content, not only repeated section headings.
    for b in blocks:
        pp = b["source"]["pdf_page"]
        if pp not in sections[b["section_id"]]["pages"]:
            sections[b["section_id"]]["pages"].append(pp)
    normalize_navigation(sections)
    result = {
        "pdf": str(args.pdf.resolve()),
        "pdf_sha256": pdf_hash,
        "pdf_pages": pdf_pages,
        "document_language": lang,
        "language_method": "manual override"
        if args.language != "auto"
        else "document-level Han/Latin heuristic; not trained language model",
        "language_counts": {"han": han, "latin": latin},
        "classification": "existing directory only; not inferred",
        "source_category": args.pdf.parent.parent.name,
        "curator_components": ["LineRemover", "NewlineNormalizer", "UnicodeReformatter"],
        "unicode_settings": {"encoding_repair": True, "normalization": "NFKC", "unescape_html": False},
        "curator_execution": "unmodified modifier classes loaded directly; no full Ray/Curator pipeline",
        "embedding_text_budget": {"max_input_tokens": budget.limit, "tokenizer_sha256": sha(tokenizer_bytes)},
        "counts": {
            "source_elements": sum(len(d) for _, _, d in parts),
            "retained_blocks": len(blocks),
            "unique_exact_blocks": len(unique),
            "chunks_occurrences": len(chunks),
            "unique_exact_chunks": len(grouped_chunks),
            "max_chunk_tokens": max((budget.count(c["text"]) for c in grouped_chunks.values()), default=0),
            "section_nodes": len(sections),
            "image_occurrences": len(images),
            "exact_pixel_unique_assets": len(assets),
        },
        "removed_from_derived_index": dict(noise),
        "omitted_text_regions": omitted,
    }
    dump(args.output / "report.json", result)
    dump(args.output / "navigation.json", list(sections.values()))
    jsonl(args.output / "blocks.jsonl", unique)
    jsonl(args.output / "chunks.jsonl", grouped_chunks.values())
    jsonl(args.output / "image_assets.jsonl", assets.values())
    (args.output / "cleaned.md").write_text("\n\n".join(cleaned_markdown) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.sync:
        sync_script = REPO / "pipelines" / "robotics" / "storage" / "sync_library.py"
        completed = subprocess.run(
            [sys.executable, str(sync_script), "--source-root", str(ROOT), "--document-id", pdf_hash],
            cwd=REPO,
            check=False,
        )
        if completed.returncode != 0:
            raise SystemExit(f"Sync failed with exit code {completed.returncode}")


if __name__ == "__main__":
    main()
