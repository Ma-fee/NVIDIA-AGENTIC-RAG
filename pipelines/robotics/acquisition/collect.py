#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect or download public ABB PDFs under ROBOTICS_DATA_ROOT."""

import collections
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import pymupdf as fitz
import requests

REPO = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("ROBOTICS_DATA_ROOT", REPO / "robotics_library")).resolve()
META = ROOT / "metadata"
PDFS = ROOT / "pdf_originals"
META.mkdir(parents=True, exist_ok=True)
API = "https://discoveryapi.library.abb.com/api/public/documents"
QUERIES = [
    "IRB 1100",
    "IRB 1200",
    "IRB 1300",
    "IRB 1600",
    "IRB 2600",
    "IRB 4600",
    "IRB 6700",
    "IRB 7600",
    "IRB 360",
    "IRB 14000",
    "IRB 460",
    "IRB 660",
    "IRB 2400",
    "IRB 4600 calibration",
    "IRC5",
    "OmniCore",
    "FlexPendant",
    "RAPID",
    "RobotStudio",
    "RobotWare",
    "robot troubleshooting",
    "robot maintenance",
    "SafeMove",
    "MultiMove",
    "Conveyor tracking",
    "Integrated Vision",
    "Force Control",
    "PROFINET IRC5",
    "EtherNet/IP OmniCore",
    "Arc welding",
    "Spot welding",
    "robot calibration",
]


def fetch(q):
    payload = {
        "Filters": [{"Criteria": 3, "Origin": 1, "Values": [q]}, {"Criteria": 4, "Origin": 1, "Values": ["zh", "en"]}],
        "ResultsControl": {"PageNumber": 1, "PageSize": 60},
        "Display": {"IncludeAllRevisions": False},
    }
    for attempt in range(3):
        try:
            r = requests.post(API, json=payload, timeout=50)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def collect():
    docs = {}
    for q in QUERIES:
        f = META / ("search_" + re.sub(r"[^\w-]", "_", q) + ".json")
        if f.exists():
            data = json.loads(f.read_text())
        else:
            data = fetch(q)
            f.write_text(json.dumps({"query": q, "response": data}, ensure_ascii=False, indent=2))
            time.sleep(0.3)
        data = data.get("response", data)
        print(q, data.get("numberOfAllHits"), flush=True)
        for d in data.get("documents", []):
            m = d["metadata"]
            i = m["identification"]
            key = (i["documentNumber"], i.get("part", ""), tuple(i["languageCodes"]))
            if m.get("fileSuffix", "").lower() != "pdf" or m.get("documentKind") not in [
                "Manual",
                "Technical specification",
                "Instruction",
                "Service instruction",
                "Data sheet",
            ]:
                continue
            if not re.search(
                r"IRB|IRC5|OmniCore|Robot|RAPID|FlexPendant|SafeMove|MultiMove|Welding|"
                r"Conveyor tracking|Integrated Vision|Force Control",
                m["displayTitle"]["title"],
                re.I,
            ):
                continue
            if key not in docs:
                docs[key] = dict(m, queries=[q])
            elif q not in docs[key]["queries"]:
                docs[key]["queries"].append(q)
    # Select one language per document family; ABB 3HAC suffixes encode translations.
    families = {}
    for m in docs.values():
        i = m["identification"]
        num = i["documentNumber"]
        family = re.sub(r"-\d{3}$", "", num) if num.startswith(("3HAC", "3HEA")) else num
        key = (family, i.get("part", ""))
        rank = (0 if "zh" in i["languageCodes"] else 1, -len(m["queries"]))
        if key not in families or rank < families[key][0]:
            families[key] = (rank, m)
    candidates = [v[1] for v in families.values()]
    (META / "candidates.json").write_text(json.dumps(candidates, ensure_ascii=False, indent=2))
    print("Distinct candidates:", len(candidates), flush=True)


def classify(m, text=""):
    title = m["displayTitle"]["title"]
    s = title.lower()
    tags = []
    if re.search(r"troubleshoot|故障|诊断", s):
        cat = "02_Troubleshooting"
        tags = ["维修", "故障诊断"]
    elif re.search(r"safemove|safety|安全", s):
        cat = "06_Safety"
        tags = ["安全", "控制"]
    elif re.search(r"calibrat|校准|installation|安装", s):
        cat = "07_Installation_and_Deployment"
        tags = ["安装", "校准"]
    elif re.search(r"profinet|profibus|devicenet|ethernet|ethercat|opc|modbus|i/o|io system|communication|socket", s):
        cat = "05_Communication_and_Integration"
        tags = ["通信", "控制", "系统集成"]
    elif re.search(r"rapid|robotstudio|robot control mate|programming|pc sdk|robot web services", s):
        cat = "04_Programming_and_Simulation"
        tags = ["编程", "控制"]
    elif re.search(r"weld|dispens|paint|vision|force control|pallet|machin|pickmaster", s):
        cat = "08_Process_Applications"
        tags = ["工艺应用", "控制"]
    elif m["documentKind"] in ["Technical specification", "Data sheet"]:
        cat = "09_Specifications_and_Selection"
        tags = ["规格", "选型"]
    elif re.search(r"product manual", s):
        cat = "01_Maintenance_and_Repair"
        tags = ["维护", "维修"]
    else:
        cat = "03_Control_and_Operation"
        tags = ["控制", "操作"]
    for label, pat in [
        ("维护", r"\bmaintenance\b|维护|保养"),
        ("维修", r"\brepair\b|维修"),
        ("故障诊断", r"troubleshoot|故障排除"),
        ("校准", r"\bcalibration\b|校准"),
        ("安装", r"\binstallation\b|安装"),
        ("备件", r"spare parts|备件"),
    ]:
        if re.search(pat, text, re.I) and label not in tags:
            tags.append(label)
    return cat, tags


def plan():
    candidates = json.loads((META / "candidates.json").read_text())
    buckets = collections.defaultdict(list)
    for m in candidates:
        cat, _ = classify(m)
        buckets[cat].append(m)
    quotas = {
        "01_Maintenance_and_Repair": 24,
        "02_Troubleshooting": 8,
        "03_Control_and_Operation": 18,
        "04_Programming_and_Simulation": 18,
        "05_Communication_and_Integration": 16,
        "06_Safety": 10,
        "07_Installation_and_Deployment": 8,
        "08_Process_Applications": 10,
        "09_Specifications_and_Selection": 8,
    }
    selected = []
    remaining = []
    for cat, ms in sorted(buckets.items()):
        ms.sort(
            key=lambda m: (
                0 if "zh" in m["identification"]["languageCodes"] else 1,
                -len(m["queries"]),
                m["displayTitle"]["title"],
            )
        )
        n = quotas.get(cat, 0)
        selected += ms[:n]
        remaining += ms[n:]
        print(cat, len(ms), "select", min(n, len(ms)), flush=True)
    while len(selected) < 150 and remaining:
        # Round-robin leftovers keeps a varied reserve for failed downloads.
        selected.append(remaining.pop(0))
    (META / "plan.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2))
    return selected


def download(limit=120):
    ms = json.loads((META / "plan.json").read_text()) if (META / "plan.json").exists() else plan()
    statefile = META / "download_state.json"
    state = json.loads(statefile.read_text()) if statefile.exists() else []
    done = {x["document_id"] for x in state if x.get("status") == "ok"}
    total = len(done)
    hashes = {x["sha256"] for x in state if x.get("status") == "ok"}
    for m in ms:
        if total >= limit:
            break
        ident = m["identification"]
        num = ident["documentNumber"]
        if num in done:
            continue
        title = m["displayTitle"]["title"]
        stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", num + "__" + title)[:170]
        row = {
            "document_id": num,
            "title": title,
            "language": ",".join(ident["languageCodes"]),
            "revision": ident.get("revision", ""),
            "published_date": m.get("publishedDate"),
            "document_kind": m["documentKind"],
            "source_url": m.get("currentRevisionUrl") or m["latestRevisionUrl"],
            "latest_url": m["latestRevisionUrl"],
            "queries": m["queries"],
        }
        try:
            for attempt in range(3):
                try:
                    r = requests.get(m.get("direct_url") or row["source_url"], timeout=(20, 150))
                    r.raise_for_status()
                    if not r.content[:1024].lstrip().startswith(b"%PDF-"):
                        raise ValueError("Response is not PDF")
                    break
                except (requests.RequestException, ValueError):
                    if attempt == 2:
                        raise
                    time.sleep(2)
            content = r.content
            sha = hashlib.sha256(content).hexdigest()
            if sha in hashes:
                raise ValueError("Duplicate PDF checksum")
            doc = fitz.open(stream=content, filetype="pdf")
            if doc.is_encrypted:
                raise ValueError("Encrypted document, skipped")
            pages = len(doc)
            toc = "\n".join(p.get_text() for p in list(doc)[:25])
            cat, tags = classify(m, toc)
            rel = Path(cat) / (stem + ".pdf")
            out = PDFS / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".pdf.part")
            tmp.write_bytes(content)
            tmp.replace(out)
            doc.close()
            row.update(
                status="ok",
                download_url=m.get("direct_url") or row["source_url"],
                category=cat,
                tags=tags,
                pdf_path=str(rel),
                pages=pages,
                bytes=len(content),
                sha256=sha,
                classification_basis="标题、官方元数据及前25页关键词；自动初步分类",
                downloaded_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            )
            total += 1
            done.add(num)
            hashes.add(sha)
            print(f"[{total}/{limit}] OK {num} {title} ({pages} pages)", flush=True)
        except Exception as e:
            row.update(status="failed", error=str(e))
            print("FAIL", num, str(e), flush=True)
        state.append(row)
        statefile.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        time.sleep(0.3)
    print("TOTAL SUCCESS", total, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "collect"
    if cmd == "collect":
        collect()
        plan()
    elif cmd == "download":
        download(int(sys.argv[2]) if len(sys.argv) > 2 else 120)
