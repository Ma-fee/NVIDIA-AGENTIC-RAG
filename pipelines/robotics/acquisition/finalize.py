#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate downloaded PDFs and create metadata indexes, without TXT extraction."""

import collections
import csv
import hashlib
import json
import re
import time

import pymupdf
from collect import META
from collect import PDFS
from collect import ROOT
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.styles import PatternFill

state = json.loads((META / "download_state.json").read_text())
plan = json.loads((META / "plan.json").read_text())
selected = {m["identification"]["documentNumber"]: m for m in plan}
rows = {r["document_id"]: r for r in state if r["status"] == "ok" and r["document_id"] in selected}
assert rows.keys() == selected.keys(), "The acquisition plan is not completely downloaded"
index_path = META / "document_index.json"
reviewed = {
    entry["sha256"]: entry
    for entry in (json.loads(index_path.read_text()) if index_path.exists() else [])
    if entry.get("requested_document_id") and entry.get("requested_language")
}
verified = []
hashes = set()
for num, row in rows.items():
    p = PDFS / row["pdf_path"]
    assert p.exists(), str(p)
    content = p.read_bytes()
    sha = hashlib.sha256(content).hexdigest()
    assert sha == row["sha256"] and sha not in hashes, num
    hashes.add(sha)
    with pymupdf.open(p) as d:
        assert not d.is_encrypted and len(d) == row["pages"], num
        # Validate page structure and first/last page readability, no text export.
        for page in d:
            page.rect
        sample = "\n".join(d[i].get_text() for i in range(min(25, len(d))))
        d[-1].get_text()
        if num.startswith(("3HAC", "3HEA")):
            assert re.sub(r"-\d{3}$", "", num) in re.sub(r"\s+", "", sample), num
    row["scene"] = selected[num].get("curated_scene", row["category"])
    row["models"] = ",".join(
        dict.fromkeys(
            re.findall(r"\b(?:IRB|CRB)\s*\d+|IRC5\w*|OmniCore|RobotStudio|FlexPendant|GoFa", row["title"], re.I)
        )
    )
    row["robotware"] = ",".join(dict.fromkeys(re.findall(r"RW\s*\d+|RobotWare\s*\d+", row["title"], re.I)))
    row["verified_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    row.pop("text_path", None)
    row.pop("extracted_chars", None)
    decision = reviewed.get(sha)
    if decision and decision["requested_document_id"] == num:
        for field in ("document_id", "language", "requested_document_id", "requested_language"):
            row[field] = decision[field]
    verified.append(row)
verified.sort(key=lambda r: (r["category"], r["document_id"]))
actual = {p.relative_to(PDFS).as_posix() for p in PDFS.rglob("*.pdf") if p.is_file() and not p.name.startswith("._")}
assert actual == {r["pdf_path"] for r in verified}, "Downloaded PDF inventory differs from the acquisition plan"
index_path.write_text(json.dumps(verified, ensure_ascii=False, indent=2))
fields = [
    ("document_id", "文档编号"),
    ("title", "标题"),
    ("scene", "场景分类"),
    ("category", "目录分类"),
    ("tags", "主题标签"),
    ("models", "机型或平台"),
    ("robotware", "RobotWare版本"),
    ("language", "语言"),
    ("revision", "修订版本"),
    ("published_date", "ABB发布日期"),
    ("document_kind", "文档类型"),
    ("pages", "页数"),
    ("bytes", "文件字节数"),
    ("pdf_path", "PDF相对路径"),
    ("source_url", "ABB原始链接"),
    ("download_url", "ABB实际下载链接"),
    ("sha256", "SHA256"),
    ("note", "备注"),
    ("downloaded_at", "下载时间"),
    ("verified_at", "校验时间"),
]
with (META / "document_index.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow([b for a, b in fields])
    w.writerows(
        [[",".join(r.get(a, [])) if isinstance(r.get(a), list) else r.get(a, "") for a, b in fields] for r in verified]
    )
wb = Workbook()
ws = wb.active
ws.title = "资料索引"
ws.append([b for a, b in fields])
for r in verified:
    ws.append([",".join(r.get(a, [])) if isinstance(r.get(a), list) else r.get(a, "") for a, b in fields])
ws.freeze_panes = "D2"
ws.auto_filter.ref = ws.dimensions
for cell in ws[1]:
    cell.font = Font(bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", fgColor="203864")
for column in ws.columns:
    key = column[0].column_letter
    ws.column_dimensions[key].width = min(65, max(16, max(len(str(c.value or "")) for c in column[:20]) + 2))
for n, r in enumerate(verified, 2):
    for col in [15, 16]:
        ws.cell(n, col).hyperlink = ws.cell(n, col).value
        ws.cell(n, col).style = "Hyperlink"
wb.save(META / "document_index.xlsx")
counts = collections.Counter(r["category"] for r in verified)
size = sum(r["bytes"] for r in verified)
langs = collections.Counter(r["language"] for r in verified)
summary = {
    "pdf_count": len(verified),
    "unique_sha256_count": len(hashes),
    "total_bytes": size,
    "categories": dict(counts),
    "languages": dict(langs),
    "legacy_documents": [r["document_id"] for r in verified if r.get("legacy")],
    "verification": (
        "全部PDF: 文件存在、SHA256、无重复、可打开、全部页面结构、页数、首页与末页可读、3HAC/3HEA正文编号与元数据匹配"
    ),
    "no_pdf_to_txt": True,
}
(META / "validation_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
lines = [
    "# ABB 工业机器人资料库",
    "",
    f"已下载并校验 **{len(verified)} 份不同 PDF**，合计 **{size / 1024 / 1024:.1f} MiB**。",
    "",
    "## 场景分类",
    "",
]
lines += [f"- {cat}：{n} 份" for cat, n in sorted(counts.items())]
lines += [
    "",
    "维护与维修综合手册通常同时包含安装、保养、零部件更换、校准、备件等内容，因此只保存一份，索引使用多个主题标签。分类基于标题、ABB元数据与少量前部页面关键词，未逐章人工审定。",
    "",
    "## 文件说明",
    "",
    "- PDF 原文：按场景保存在 `pdf_originals/` 下。",
    "- `metadata/document_index.xlsx`、`.csv`、`.json`：标题、分类、主题标签、机型、语言、修订版、"
    "页数、来源、文件路径和SHA256。",
    "- `metadata/validation_report.json`：数量、大小、语言及完整性检查结果。"
    "- `metadata/download_state.json`：完整下载历史（含失败重试和移出精选范围的记录）；当前有效清单以资料索引为准。",
    "- `pipelines/robotics/acquisition/download_pdfs.py`：按采集计划断点续传，跳过已成功下载的文件。"
    "- 没有导出 PDF 全文 TXT。下载日志属于运行记录，不是 PDF 文本解析结果。",
    "",
    "## 断点续传",
    "",
    "需要 Python 3、requests、PyMuPDF；重新生成 XLSX 另需 openpyxl。",
    "",
    "```bash",
    "python3 -m pip install requests PyMuPDF openpyxl",
    "# Run from the Deep Researcher Agent repository root",
    "python3 pipelines/robotics/acquisition/download_pdfs.py",
    "```",
    "",
    "网络需要代理时使用当前 HTTP_PROXY/HTTPS_PROXY；直连时可在命令前设置 `HTTPS_PROXY= HTTP_PROXY= ALL_PROXY=`。",
    "",
    "## 使用注意",
    "",
    "- 3HAC020738-001（K）是旧版 IRC5 故障排除手册，已在索引标记为旧版。"
    "不能将其直接视为所有 IRC5/RobotWare 版本的现行指导。",
    "- 按实际机器人型号、控制器、RobotWare和修订版选择文档；维修操作应由合格人员遵循安全程序执行。",
    "- 全部来源为 ABB 公开文件；不包含需要登录授权的资料。版权归 ABB，使用与传播应遵守 ABB 的相关条款。",
]
(ROOT / "README.md").write_text("\n".join(lines) + "\n")
print(json.dumps(summary, ensure_ascii=False, indent=2))
