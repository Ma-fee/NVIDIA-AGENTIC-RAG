# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Classify corpus artifacts by file name and path within a parse part."""


def artifact_type_for(name: str, rel: str) -> str:
    leaf = name.lower()
    if rel == "state.json":
        return "parse_state"
    if rel == "input.pdf":
        return "part_input_pdf"
    if rel == "result.zip":
        return "result_zip"
    if rel.startswith("output/images/"):
        return "image"
    if leaf == "full.md":
        return "full_markdown"
    if leaf == "layout.json":
        return "layout_json"
    if leaf.endswith("_content_list_v2.json"):
        return "content_list_v2_json"
    if leaf.endswith("_content_list.json"):
        return "content_list_json"
    if leaf.endswith("_model.json"):
        return "model_json"
    if leaf.endswith("_origin.pdf"):
        return "origin_pdf"
    if leaf == "layout_boxes.pdf":
        return "layout_boxes_pdf"
    if leaf == "full.docx":
        return "full_docx"
    if leaf == "full.html":
        return "full_html"
    if leaf == "full.tex":
        return "full_tex"
    return "parsed_other"


def curated_type(name: str) -> str:
    return "curated_" + name.replace(".", "_").replace("-", "_")
