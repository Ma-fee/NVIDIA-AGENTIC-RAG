# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import collections
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from collect import META
from collect import classify

all_docs = {}
for f in list(META.glob("search_*.json")) + list(META.glob("manual_*.json")):
    data = json.loads(f.read_text())
    q = data["query"]
    for d in data["response"].get("documents", []):
        m = d["metadata"]
        i = m["identification"]
        num = i["documentNumber"]
        title = m["displayTitle"]["title"]
        if m.get("fileSuffix", "").lower() != "pdf":
            continue
        if m.get("documentKind") not in [
            "Manual",
            "Technical specification",
            "Instruction",
            "Service instruction",
            "Data sheet",
        ]:
            continue
        if not num.startswith(("3HAC", "3HEA")) and not re.search(
            r"IRB\s*\d|IRC5|OmniCore|RobotStudio|FlexPendant|SafeMove|MultiMove|robotic|robot ", title, re.I
        ):
            continue
        if re.search(r"rapid tripfix|fix-o-rapid|conductivity|ph/redox", title, re.I):
            continue
        family = re.sub(r"-\d{3}$", "", num) if num.startswith(("3HAC", "3HEA")) else num
        key = (family, i.get("part", ""))
        m["queries"] = [q]
        if key not in all_docs or (
            "zh" in i["languageCodes"] and "zh" not in all_docs[key]["identification"]["languageCodes"]
        ):
            all_docs[key] = m
# Prefer Chinese across identical titles even when ABB assigns independent IDs.
by_title = {}
for m in all_docs.values():
    title = m["displayTitle"]["title"]
    key = re.sub(r"[^a-z0-9]", "", title.lower())
    if key not in by_title or (
        "zh" in m["identification"]["languageCodes"] and "zh" not in by_title[key]["identification"]["languageCodes"]
    ):
        by_title[key] = m
ms = list(by_title.values())
(META / "candidates.json").write_text(json.dumps(ms, ensure_ascii=False, indent=2))
buckets = collections.defaultdict(list)
for m in ms:
    buckets[classify(m)[0]].append(m)
quotas = {
    "01_Maintenance_and_Repair": 30,
    "02_Troubleshooting": 8,
    "03_Control_and_Operation": 18,
    "04_Programming_and_Simulation": 16,
    "05_Communication_and_Integration": 16,
    "06_Safety": 8,
    "07_Installation_and_Deployment": 6,
    "08_Process_Applications": 12,
    "09_Specifications_and_Selection": 6,
}
selected = []
left = collections.defaultdict(list)
for cat, items in sorted(buckets.items()):
    items.sort(
        key=lambda m: (
            0 if "zh" in m["identification"]["languageCodes"] else 1,
            0 if m["documentKind"] == "Manual" else 1,
            m["displayTitle"]["title"],
        )
    )
    n = quotas[cat]
    selected += items[:n]
    left[cat] = items[n:]
    print(cat, len(items), "initial", len(items[:n]), flush=True)
while len(selected) < 160 and any(left.values()):
    for cat, items in sorted(left.items()):
        if items:
            selected.append(items.pop(0))
# Fetch public metadata with bounded concurrency; never use private endpoints.
cache = META / "public_details"
cache.mkdir(exist_ok=True)


def details_for(m):
    num = m["identification"]["documentNumber"]
    path = cache / (re.sub(r"[^\w-]", "_", num) + ".json")
    try:
        if path.exists():
            d = json.loads(path.read_text())
        else:
            for attempt in range(3):
                try:
                    r = requests.post(
                        "https://discoveryapi.library.abb.com/api/public/documents/metadata/basic",
                        json=[m["identification"]],
                        timeout=35,
                    )
                    r.raise_for_status()
                    d = r.json()[0]
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    time.sleep(2)
            path.write_text(json.dumps(d, ensure_ascii=False, indent=2))
            time.sleep(0.2)
        if d["metadata"]["identification"]["documentNumber"] != num:
            raise ValueError("Document identity mismatch")
        pd = d.get("publicDetails", {})
        thumb = pd.get("thumbnailUrl", "")
        m["direct_url"] = (
            thumb[:-4] if thumb.lower().endswith(".pdf.jpg") else pd.get("downloadUrl") or m["currentRevisionUrl"]
        )
        print("metadata", num, flush=True)
    except Exception as e:
        m["metadata_error"] = str(e)
        print("metadata FAIL", num, str(e), flush=True)
    return m


with ThreadPoolExecutor(max_workers=3) as pool:
    selected = list(pool.map(details_for, selected))
print("plan", len(selected), flush=True)
(META / "plan.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2))
for n, m in enumerate(selected[:120], 1):
    print(n, m["identification"]["documentNumber"], m["displayTitle"]["title"], flush=True)
