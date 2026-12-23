# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select PDFs by engineering scenario and archive out-of-scope downloads."""

import json
import shutil

from collect import META
from collect import PDFS
from collect import ROOT

p = json.loads((META / "plan.json").read_text())
lookup = {m["identification"]["documentNumber"]: m for m in p}
ids_by_scene = {
    "维护与维修": [
        "3HAC047138-010",
        "3HAC054949-010",
        "3HAC052983-010",
        "3HAC078007-010",
        "3HAC035728-010",
        "3HAC046983-010",
        "3HAC027400-010",
        "3HAC026660-010",
        "3HAC030005-010",
        "3HAC039842-010",
        "3HAC044266-010",
        "3HAC097281-010",
    ],
    "控制与操作": [
        "3HAC050798-010",
        "3HAC066554-010",
        "3HAC050991-010",
        "3HAC050961-010",
        "3HAC073318-010",
        "3HAC050948-010",
        "3HAC052986-010",
    ],
    "编程与仿真": [
        "3HAC032104-010",
        "3HAC050917-010",
        "3HAC065038-010",
        "3HAC065039-010",
        "3HAC065040-010",
        "3HAC073107-010",
        "3HAC046417-001",
    ],
    "通信与集成": [
        "3HAC066558-010",
        "3HAC066565-010",
        "3HAC066562-010",
        "3HAC074394-001",
        "3HAC070208-010",
        "3HAC082346-010",
        "3HAC090257-010",
        "3HAC082295-010",
    ],
    "安全": ["3HAC066559-010", "3HAC052610-001", "3HAC027098-001", "3HAC093252-010"],
    "安装与部署": ["4GAA412009915", "3HEA801232-001"],
    "工艺应用": [
        "3HAC044251-010",
        "3HAC067707-010",
        "3HAC090251-010",
        "3HAC083267-010",
        "3HAC091307-010",
        "3HAC080110-010",
        "3HAC089025-001",
        "3HAC054885-001",
    ],
    "规格与选型": ["3HAC081417-010", "3HAC073650-010", "3HAC079184-010", "3HAC066568-010", "3HAC026932-001"],
}
selected = []
for scene, ids in ids_by_scene.items():
    for num in ids:
        m = lookup[num]
        m["curated_scene"] = scene
        selected.append(m)
# This official legacy IRC5 troubleshooting manual is explicitly marked as legacy.
u = "https://library.e.abb.com/public/e6617595547fc6c2c1257cc5004451bd/Operating%20manual_Trouble%20shooting_3HAC020738-001_revK_en.pdf"
selected.append(
    {
        "identification": {"documentNumber": "3HAC020738-001", "part": "", "languageCodes": ["en"], "revision": "K"},
        "displayTitle": {"languageCode": "en", "title": "Operating manual - Trouble shooting, IRC5 (legacy)"},
        "documentKind": "Manual",
        "fileSuffix": "pdf",
        "currentRevisionUrl": u,
        "latestRevisionUrl": "https://library.abb.com/share?q=3HAC020738",
        "direct_url": u,
        "queries": ["IRC5 troubleshooting"],
        "curated_scene": "故障诊断",
        "legacy": True,
        "note": "旧版 IRC5 故障排除手册；适用版本请查 PDF，不代表现行机型最新要求。",
    }
)
assert len(selected) == 54, len(selected)
(META / "plan.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2))
keep = {m["identification"]["documentNumber"] for m in selected}
state = json.loads((META / "download_state.json").read_text())
archive = ROOT / "excluded_pdfs"
archive.mkdir(parents=True, exist_ok=True)
excluded = []
for row in state:
    if row["status"] == "ok" and row["document_id"] not in keep:
        src = PDFS / row["pdf_path"]
        dst = archive / src.name
        if src.exists():
            shutil.move(str(src), str(dst))
        row["status"] = "excluded_by_scope"
        row["archive_path"] = str(dst)
        excluded.append(row["document_id"])
(META / "download_state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2))
(META / "scope.json").write_text(
    json.dumps(
        {
            "target": 54,
            "pdf_only_no_txt": True,
            "scenarios": ids_by_scene,
            "extra_scenarios": ["故障诊断"],
            "excluded_downloaded_ids": excluded,
            "excluded_archive": str(archive),
        },
        ensure_ascii=False,
        indent=2,
    )
)
print(
    "Selected",
    len(selected),
    "Archived redundant saved PDFs",
    len(excluded),
    "Already included",
    sum(x["status"] == "ok" for x in state),
)
