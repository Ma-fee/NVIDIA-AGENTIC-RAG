#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resumable public ABB PDF download; stores PDF + metadata, never TXT.
Usage: python3 download_pdfs.py [target_total] [workers=3]. Defaults to the plan size.
Set HTTP_PROXY/HTTPS_PROXY externally as required by your network.
"""

import concurrent.futures as cf
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import pymupdf
import requests
from collect import META
from collect import PDFS
from collect import classify

STATE = META / "download_state.json"


def get_pdf(m):
    i = m["identification"]
    num = i["documentNumber"]
    url = m.get("direct_url")
    row = {
        "document_id": num,
        "title": m["displayTitle"]["title"],
        "language": ",".join(i["languageCodes"]),
        "revision": i.get("revision", ""),
        "published_date": m.get("publishedDate"),
        "document_kind": m["documentKind"],
        "source_url": m["currentRevisionUrl"],
        "latest_url": m["latestRevisionUrl"],
        "download_url": url,
        "queries": m.get("queries", []),
    }
    try:
        if not url or not url.startswith("https://library.e.abb.com/public/"):
            raise ValueError("No verified ABB public PDF URL")
        for attempt in range(2):
            try:
                r = requests.get(url, timeout=(12, 40))
                r.raise_for_status()
                content = r.content
                if not content.lstrip().startswith(b"%PDF-"):
                    raise ValueError("Not a PDF")
                break
            except (requests.RequestException, ValueError):
                if attempt == 1:
                    raise
                time.sleep(2)
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            if doc.is_encrypted:
                raise ValueError("Encrypted PDF; no decryption attempted")
            pages = len(doc)
            sample = "\n".join(doc[n].get_text() for n in range(min(pages, 25)))
            if num.startswith(("3HAC", "3HEA")):
                # Translation suffix is not always printed; check family identifier.
                family = re.sub(r"-\d{3}$", "", num)
                if family not in re.sub(r"\s+", "", sample):
                    raise ValueError("PDF document family identifier mismatch")
            cat, tags = classify(m, sample)
            scene = m.get("curated_scene")
            overrides = {
                "控制与操作": "03_Control_and_Operation",
                "编程与仿真": "04_Programming_and_Simulation",
                "通信与集成": "05_Communication_and_Integration",
                "安全": "06_Safety",
                "安装与部署": "07_Installation_and_Deployment",
                "工艺应用": "08_Process_Applications",
                "规格与选型": "09_Specifications_and_Selection",
                "故障诊断": "02_Troubleshooting",
            }
            if scene in overrides:
                cat = overrides[scene]
            row["legacy"] = m.get("legacy", False)
            row["note"] = m.get("note", "")
        stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", num + "__" + row["title"])[:170]
        row.update(
            status="ok",
            category=cat,
            tags=tags,
            pdf_path=str(Path(cat) / (stem + ".pdf")),
            pages=pages,
            bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
            classification_basis="标题、ABB元数据及前25页关键词；自动初步分类",
            downloaded_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        )
        return row, content
    except Exception as e:
        row.update(status="failed", error=str(e))
        return row, None


def main(target, workers):
    state = json.loads(STATE.read_text()) if STATE.exists() else []
    plan = json.loads((META / "plan.json").read_text())
    selected = {m["identification"]["documentNumber"] for m in plan}
    done = {x["document_id"] for x in state if x["status"] == "ok" and x["document_id"] in selected}
    hashes = {x["sha256"] for x in state if x["status"] == "ok"}
    target = min(target, len(selected)) if target is not None else len(selected)
    plan = [m for m in plan if m["identification"]["documentNumber"] not in done]
    # Only schedule as many new successful files as required; top up after failures.
    total = len(done)
    cursor = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        while total < target and cursor < len(plan):
            batch = plan[cursor : cursor + min(workers, target - total)]
            cursor += len(batch)
            futures = [pool.submit(get_pdf, m) for m in batch]
            for future in cf.as_completed(futures):
                row, content = future.result()
                if row["status"] == "ok" and row["sha256"] in hashes:
                    row.update(status="failed", error="Duplicate content SHA256")
                    content = None
                if row["status"] == "ok":
                    path = PDFS / row["pdf_path"]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temp = path.with_suffix(".pdf.part")
                    temp.write_bytes(content)
                    temp.replace(path)
                    total += 1
                    done.add(row["document_id"])
                    hashes.add(row["sha256"])
                    print(
                        f"[{total}/{target}] OK {row['document_id']} {row['title']} ({row['pages']} pages)", flush=True
                    )
                else:
                    print("FAIL", row["document_id"], row["error"], flush=True)
                state.append(row)
                tmp = STATE.with_suffix(".json.part")
                tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2))
                tmp.replace(STATE)
            time.sleep(0.3)
    print("SUCCESS TOTAL", total, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None, int(sys.argv[2]) if len(sys.argv) > 2 else 3)
