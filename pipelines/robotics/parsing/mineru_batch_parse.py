#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resume-capable MinerU VLM extraction of the robotics PDF library.

Run from the repository root: .venv/bin/python pipelines/robotics/parsing/mineru_batch_parse.py
Credentials: MINERU_API_TOKEN environment variable or the repository's ignored deploy/.env.
ROBOTICS_DATA_ROOT selects the staging directory (default: robotics_library).
Interrupt with Ctrl-C; rerun the same command to resume submitted and completed parts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait
from pathlib import Path

import requests
from pypdf import PdfReader
from pypdf import PdfWriter
from pypdf.annotations import Rectangle
from pypdf.generic import ArrayObject
from pypdf.generic import FloatObject
from pypdf.generic import NameObject
from pypdf.generic import NumberObject
from pypdf.generic import TextStringObject

REPO = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("ROBOTICS_DATA_ROOT", REPO / "robotics_library")).resolve()
SOURCE = ROOT / "pdf_originals"
DEST = ROOT / "parsed"
SYNC_LIBRARY = REPO / "pipelines" / "robotics" / "storage" / "sync_library.py"
MAX_PAGES = 200
API = "https://mineru.net/api/v4"
HEARTBEAT = ROOT / "mineru_batch.heartbeat.json"


def token_value():
    token = os.environ.get("MINERU_API_TOKEN")
    if token:
        return token
    env = REPO / "deploy/.env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("MINERU_API_TOKEN="):
                return line.partition("=")[2].strip().strip("\"'")
    raise RuntimeError("MINERU_API_TOKEN not configured")


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def heartbeat_loop(stop):
    while True:
        try:
            atomic_json(
                HEARTBEAT, {"pid": os.getpid(), "updated_at": time.time(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            )
        except OSError:
            pass
        if stop.wait(10):
            return


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def request(method, url, **kwargs):
    for attempt in range(5):
        try:
            response = requests.request(method, url, timeout=90, **kwargs)
            if response.status_code in (429, 500, 502, 503, 504):
                print(f"HTTP {response.status_code}; retrying", flush=True)
                time.sleep(min(10 * (attempt + 1), 60))
                continue
            if not response.ok:
                raise RuntimeError(f"MinerU HTTP status {response.status_code}")
            return response
        except requests.RequestException:
            if attempt == 4:
                raise RuntimeError("Network or TLS error; retry by restarting the script") from None
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("Service rate limited or unavailable; resume later")


def api_result(response):
    body = response.json()
    if body.get("code") != 0:
        raise RuntimeError(f"MinerU API error code {body.get('code')}")
    return body["data"]


def create_part(source, start, end, target):
    if start == 1 and end == len(PdfReader(source).pages):
        return source
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    reader = PdfReader(source)
    writer = PdfWriter()
    for page in reader.pages[start - 1 : end]:
        writer.add_page(page)
    with tmp.open("wb") as f:
        writer.write(f)
    os.replace(tmp, target)
    return target


def box_pdf(folder):
    layout = folder / "layout.json"
    pdfs = list(folder.glob("*_origin.pdf"))
    if not layout.exists() or len(pdfs) != 1:
        return False
    reader = PdfReader(pdfs[0])
    writer = PdfWriter()
    writer.append(reader)
    data = json.loads(layout.read_text(encoding="utf-8"))["pdf_info"]
    colors = {
        "title": (1, 0, 0),
        "text": (0, 0.4, 1),
        "table": (0, 0.6, 0),
        "image": (1, 0.5, 0),
        "footer": (0.5, 0.5, 0.5),
        "header": (0.5, 0.5, 0.5),
    }
    for item in data:
        idx = item["page_idx"]
        page = reader.pages[idx]
        w, h = map(float, item["page_size"])
        pw, ph = float(page.mediabox.width), float(page.mediabox.height)
        for block in item.get("preproc_blocks", []) + item.get("discarded_blocks", []):
            if "bbox" not in block:
                continue
            x0, y0, x1, y1 = block["bbox"]
            label = str(block.get("type", "unknown"))
            annotation = Rectangle(rect=(x0 * pw / w, (h - y1) * ph / h, x1 * pw / w, (h - y0) * ph / h))
            annotation[NameObject("/C")] = ArrayObject([FloatObject(c) for c in colors.get(label, (0.6, 0, 0.8))])
            annotation[NameObject("/Border")] = ArrayObject([NumberObject(0), NumberObject(0), FloatObject(1)])
            annotation[NameObject("/Contents")] = TextStringObject(label)
            writer.add_annotation(idx, annotation)
    with (folder / "layout_boxes.pdf").open("wb") as f:
        writer.write(f)
    return True


def extract_zip(path, out):
    with zipfile.ZipFile(path) as archive:
        base = out.resolve()
        for item in archive.infolist():
            if not (base / item.filename).resolve().is_relative_to(base) or stat.S_ISLNK(item.external_attr >> 16):
                raise RuntimeError("Unsafe archive path")
        out.mkdir(parents=True, exist_ok=True)
        archive.extractall(out)


def process(source, token, dry_run=False):
    rel = source.relative_to(SOURCE)
    folder = DEST / rel.parent / source.stem
    count = len(PdfReader(source).pages)
    parts = [(s, min(s + MAX_PAGES - 1, count)) for s in range(1, count + 1, MAX_PAGES)]
    print(f"{rel}: {count} pages, {len(parts)} parts", flush=True)
    if dry_run:
        return None
    source_hash = digest(source)
    headers = {"Authorization": "Bearer " + token}
    for start, end in parts:
        label = f"pages_{start:04d}_{end:04d}"
        part_dir = folder / "mineru_vlm_parts" / label
        state_path = part_dir / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        if state and state.get("source_sha256") != source_hash:
            raise RuntimeError(f"Source changed; refusing to reuse checkpoint: {rel}")
        if state.get("status") == "complete":
            print(f"  {label}: completed, skipping", flush=True)
            continue
        part_dir.mkdir(parents=True, exist_ok=True)
        part = create_part(source, start, end, part_dir / "input.pdf")
        if not state.get("batch_id"):
            body = {
                "files": [{"name": part.name, "is_ocr": False}],
                "model_version": "vlm",
                "enable_table": True,
                "enable_formula": True,
                "language": "en",
                "extra_formats": ["docx", "html", "latex"],
            }
            # The signed URL is not persisted. Request a fresh URL for every upload
            # attempt: an interrupted upload may otherwise keep reusing a dead URL.
            for attempt in range(5):
                data = api_result(request("POST", API + "/file-urls/batch", headers=headers, json=body))
                try:
                    with part.open("rb") as f:
                        response = requests.put(data["file_urls"][0], data=f, timeout=180)
                    if response.ok:
                        break
                    if response.status_code not in (429, 500, 502, 503, 504):
                        raise RuntimeError(f"Upload HTTP status {response.status_code}")
                except requests.RequestException:
                    pass
                if attempt == 4:
                    raise RuntimeError("Upload failed; resume later")
                print("  Upload interrupted; retrying with a fresh URL", flush=True)
                time.sleep(min(5 * (2**attempt), 60))
            state = {
                "status": "submitted",
                "batch_id": data["batch_id"],
                "source_sha256": source_hash,
                "source_file": str(rel),
                "page_start": start,
                "page_end": end,
            }
            atomic_json(state_path, state)
            print(f"  {label}: submitted", flush=True)
        while True:
            data = api_result(request("GET", API + "/extract-results/batch/" + state["batch_id"], headers=headers))
            results = data.get("extract_result", [])
            result = results[0] if results else {}
            status = result.get("state")
            if status == "failed":
                state["status"] = "failed"
                atomic_json(state_path, state)
                raise RuntimeError(f"{rel} {label}: MinerU task failed; inspect dashboard")
            if status == "done":
                break
            if state.get("status") == "failed":
                raise RuntimeError(f"{rel} {label}: previous task failed; inspect dashboard")
            print(f"  {label}: {status or 'waiting'}", flush=True)
            time.sleep(10)
        archive_path = part_dir / "result.zip"
        if not archive_path.exists():
            response = request("GET", result["full_zip_url"])
            temp = archive_path.with_suffix(".tmp")
            temp.write_bytes(response.content)
            os.replace(temp, archive_path)
        output = part_dir / "output"
        extract_zip(archive_path, output)
        try:
            state["boxes_generated"] = box_pdf(output)
        except Exception as e:
            state["boxes_generated"] = False
            print("  Box generation failed:", type(e).__name__, flush=True)
        state["status"] = "complete"
        atomic_json(state_path, state)
        print(f"  {label}: saved", flush=True)
        if part != source and part.exists():
            part.unlink()
    return source_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--source", type=Path, help="process one PDF, specified relative to pdf_originals")
    parser.add_argument("--limit", type=int, default=0, help="process at most N source PDFs")
    parser.add_argument("--workers", type=int, default=2, help="initial active-task limit")
    parser.add_argument("--max-workers", type=int, default=4, help="hard cap for active tasks and queue")
    parser.add_argument(
        "--ramp-every", type=int, default=3, help="successful PDFs before increasing concurrency by one"
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= args.max_workers <= 4:
        parser.error("require 1 <= --workers <= --max-workers <= 4")
    if args.ramp_every < 1:
        parser.error("--ramp-every must be positive")
    if args.source is not None:
        root = SOURCE.resolve()
        selected = (SOURCE / args.source).resolve()
        if args.source.is_absolute() or not selected.is_relative_to(root):
            parser.error("--source must be a PDF path relative to pdf_originals")
        if not selected.is_file() or selected.suffix.lower() != ".pdf":
            parser.error("--source must name an existing PDF under pdf_originals")
        files = [SOURCE / selected.relative_to(root)]
    else:
        files = sorted(SOURCE.rglob("*.pdf"))
        if args.limit:
            files = files[: args.limit]
    token = None if args.dry_run else token_value()
    # A sliding window submits only --workers documents at a time. Each worker
    # waits for all its page parts, so active remote tasks never exceed the cap.
    if args.dry_run:
        for source in files:
            process(source, None, True)
        return 0
    errors = 0
    index = 0
    target = args.workers
    successful = 0
    stop_heartbeat = threading.Event()
    threading.Thread(target=heartbeat_loop, args=(stop_heartbeat,), daemon=True).start()
    try:
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            active = {}
            while index < len(files) or active:
                while index < len(files) and len(active) < target:
                    source = files[index]
                    index += 1
                    print(f"QUEUE {len(active) + 1}/{target} (cap {args.max_workers}): {source.name}", flush=True)
                    active[pool.submit(process, source, token)] = source
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    source = active.pop(future)
                    try:
                        source_hash = future.result()
                        if source_hash:
                            print(f"  Syncing {source.name} to object storage and PostgreSQL", flush=True)
                            sync = subprocess.run(
                                [
                                    sys.executable,
                                    str(SYNC_LIBRARY),
                                    "--source-root",
                                    str(ROOT),
                                    "--document-id",
                                    source_hash,
                                ],
                                cwd=str(REPO),
                                check=False,
                            )
                            if sync.returncode:
                                errors += 1
                                print(f"  Storage sync failed for {source.name}; local files retained", flush=True)
                                continue
                        successful += 1
                        if successful % args.ramp_every == 0 and target < args.max_workers:
                            target += 1
                            message = (
                                f"Increasing active-task limit to {target}/{args.max_workers} "
                                f"after {successful} successful PDFs"
                            )
                            print(message, flush=True)
                    except Exception as e:
                        errors += 1
                        detail = "network request failed" if isinstance(e, requests.RequestException) else str(e)
                        print(f"ERROR {source.name}: {type(e).__name__}: {detail}", flush=True)
                        print(
                            "Continuing with remaining documents; failed document will be retried on the next run.",
                            flush=True,
                        )
    finally:
        stop_heartbeat.set()
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
