#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prototype: curate one complete MinerU document without modifying its output.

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
import math
import os
import re
import subprocess
import sys
import types
from pathlib import Path

from PIL import Image
from PIL import ImageChops
from PIL import ImageStat
from pypdf import PdfReader

from pipelines.robotics.curation.image_identity import pixel_digest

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
        pixel_hash = pixel_digest(rgb)
        thumb = rgb.resize((32, 32), Image.Resampling.LANCZOS)
        return rgb.size, pixel_hash, thumb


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
    ap.add_argument("--language", default="auto", help="Language code override, or auto (Han/Latin heuristic)")
    ap.add_argument(
        "--sync",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Sync curated output to S3/PostgreSQL (default: auto when output is under curator_trials)",
    )
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    line_remover, newline, unicode_fix = load_curator_modifiers()
    parts = []
    for directory in sorted(args.parts_dir.glob("pages_*")):
        state = json.loads((directory / "state.json").read_text())
        if state.get("status") != "complete":
            raise ValueError(f"Incomplete segment: {directory}")
        content_files = list((directory / "output").glob("*_content_list.json"))
        if len(content_files) != 1:
            raise ValueError(f"Expected one content_list.json in {directory}")
        parts.append((directory, state, json.loads(content_files[0].read_text())))
    pdf_pages = len(PdfReader(args.pdf).pages)
    pages = [p for _, st, _ in parts for p in range(st["page_start"], st["page_end"] + 1)]
    if pages != list(range(1, pdf_pages + 1)):
        raise ValueError("Segments do not cover the full PDF exactly once")
    pdf_hash = sha(args.pdf.read_bytes())
    if any(st.get("source_sha256") != pdf_hash for _, st, _ in parts):
        raise ValueError("Input PDF does not match segment source hash")
    all_text = "\n".join(x.get("text", "") for _, _, data in parts for x in data if x.get("type") == "text")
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
    in_toc = False
    warnings = {"危险", "警告", "小心", "注意", "DANGER", "WARNING", "CAUTION", "NOTICE"}
    # Numbered ABB section titles; duplicate page header occurrences share ID.
    numbered = re.compile(r"^(\d+(?:\.\d+){0,5})\s+([^\n]{1,100})$")
    for directory, state, data in parts:
        for idx, item in enumerate(data):
            typ = item.get("type", "")
            page = state["page_start"] + item["page_idx"]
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
            text = newline.modify_document(line_remover.modify_document(unicode_fix.modify_document(raw))).strip()
            if raw and not text:
                noise["pagination_line"] += 1
                continue
            if typ == "text" and item.get("text_level"):
                if text in ("目录", "Contents", "Table of contents"):
                    in_toc = True
                elif in_toc and text not in ("目录", "Contents", "Table of contents"):
                    in_toc = False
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
            if in_toc:
                noise["table_of_contents_element"] += 1
                continue
            if typ not in ("text", "aside_text", "table", "image"):
                noise["other:" + typ] += 1
                continue
            if typ == "image":
                # Keep a navigable image reference in the human-readable output.
                image_path = directory / "output" / item.get("img_path", "")
                if image_path.is_file():
                    cleaned_markdown.append(f"![PDF page {page}]({image_path.resolve().as_uri()})")
                continue
            if not text:
                continue
            if typ == "table":
                # Resolve embedded image references relative to the source part.
                text_for_md = re.sub(
                    r"(<img[^>]+src=[\'\"])([^\'\"]+)",
                    lambda m: m.group(1) + (directory / "output" / m.group(2)).resolve().as_uri(),
                    text,
                )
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

    # Group exact identical text/table blocks, while retaining all contexts.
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

    # Ordered chunks retain document occurrence, so navigation is not collapsed.
    chunks = []
    current = None

    def flush():
        nonlocal current
        if current:
            current["chunk_id"] = f"chunk:{len(chunks) + 1:05d}"
            chunks.append(current)
            current = None

    for b in blocks:
        # Heading is useful context but not a standalone vector.
        if b["type"] == "heading":
            flush()
            continue
        if b["type"] == "table":
            flush()
            # Keep full HTML. Oversized tables are explicitly flagged for later row-aware splitting.
            current = {
                "section_id": b["section_id"],
                "subheading": b["subheading"],
                "kind": "table",
                "text": b["text"],
                "sources": [b["source"]],
                "is_warning": b["is_warning"],
            }
            flush()
            continue
        if not current or current["section_id"] != b["section_id"] or current["subheading"] != b["subheading"]:
            flush()
            current = {
                "section_id": b["section_id"],
                "subheading": b["subheading"],
                "kind": "text",
                "text": "",
                "sources": [],
                "is_warning": False,
            }
        current["text"] += ("\n" if current["text"] else "") + b["text"]
        current["sources"].append(b["source"])
        current["is_warning"] = current["is_warning"] or b["is_warning"]
    flush()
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
            size, pix, thumb = image_fingerprint(path)
        except Exception as exc:
            im["error"] = str(exc)
            continue
        if pix not in assets:
            assets[pix] = {
                "asset_id": "img:" + pix[:20],
                "size": list(size),
                "source": im["source"],
                "occurrences": [],
                "_thumb": thumb,
            }
        assets[pix]["occurrences"].append(im)
    # Find visually near-identical small images, not generic diagrams. Candidates
    # are reported separately; exact pixels are the only automatic asset merge.
    small = [x for x in assets.values() if max(x["size"]) <= 160]
    candidates = []
    for i, a in enumerate(small):
        for b in small[i + 1 :]:
            if abs(a["size"][0] / a["size"][1] - b["size"][0] / b["size"][1]) > 0.08:
                continue
            rms = math.sqrt(sum(v * v for v in ImageStat.Stat(ImageChops.difference(a["_thumb"], b["_thumb"])).rms) / 3)
            if rms <= 8:
                candidates.append({"a": a["asset_id"], "b": b["asset_id"], "rms": round(rms, 3)})
    # Group near-identical icons for this prototype and keep every occurrence;
    # the contact sheet allows inspection of the actual matches.
    parent = {a["asset_id"]: a["asset_id"] for a in assets.values()}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pair in candidates:
        a, b = find(pair["a"]), find(pair["b"])
        if a != b:
            parent[b] = a
    groups = {}
    for asset in assets.values():
        del asset["_thumb"]
        group_id = find(asset["asset_id"])
        group = groups.setdefault(
            group_id,
            {"group_id": group_id, "representative": asset["source"], "member_asset_ids": [], "occurrences": []},
        )
        group["member_asset_ids"].append(asset["asset_id"])
        group["occurrences"].extend(asset["occurrences"])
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
        "counts": {
            "source_elements": sum(len(d) for _, _, d in parts),
            "retained_blocks": len(blocks),
            "unique_exact_blocks": len(unique),
            "chunks_occurrences": len(chunks),
            "unique_exact_chunks": len(grouped_chunks),
            "max_chunk_chars": max((len(c["text"]) for c in chunks), default=0),
            "section_nodes": len(sections),
            "image_occurrences": len(images),
            "exact_pixel_unique_assets": len(assets),
            "near_icon_candidate_pairs": len(candidates),
            "visual_asset_groups": len(groups),
        },
        "removed_from_derived_index": dict(noise),
        "limits": [
            "chunks follow section/subheading/table boundaries with no character or token cap",
            "no tokenizer or embedding performed",
            "numbered-heading hierarchy is document-specific and needs evaluation on other layouts",
            "near small-icon groups use a prototype visual threshold and require validation across other documents",
            "no actual vector index or multimodal embeddings created",
        ],
    }
    dump(args.output / "report.json", result)
    dump(args.output / "navigation.json", list(sections.values()))
    jsonl(args.output / "blocks.jsonl", unique)
    jsonl(args.output / "chunks.jsonl", grouped_chunks.values())
    jsonl(args.output / "image_assets.jsonl", assets.values())
    jsonl(args.output / "image_groups.jsonl", groups.values())
    (args.output / "cleaned.md").write_text("\n\n".join(cleaned_markdown) + "\n", encoding="utf-8")
    dump(args.output / "near_icon_candidates.json", candidates)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    try:
        args.output.resolve().relative_to((ROOT / "curator_trials").resolve())
        under_curator_trials = True
    except ValueError:
        under_curator_trials = False
    do_sync = under_curator_trials if args.sync is None else args.sync
    if do_sync and not under_curator_trials:
        raise SystemExit("--sync requires --output under ROBOTICS_DATA_ROOT/curator_trials")
    if do_sync:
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
