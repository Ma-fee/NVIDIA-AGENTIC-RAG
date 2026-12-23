# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the complete local MinerU v1 parts of a verified PDF, without network access."""

import json
from pathlib import Path


def iter_verified_parts(parts: Path, doc: str, pages: int):
    ranges = []
    for part in parts.glob("pages_*"):
        state = json.loads((part / "state.json").read_bytes())
        start, end = state["page_start"], state["page_end"]
        if (
            state["status"] != "complete"
            or state["source_sha256"] != doc
            or type(start) is not int
            or type(end) is not int
            or not 1 <= start <= end <= pages
            or part.name != f"pages_{start:04d}_{end:04d}"
        ):
            raise ValueError("Invalid MinerU checkpoint")
        ranges.append((start, end, part))
    expected = 1
    for start, end, part in sorted(ranges):
        artifacts = list((part / "output").glob("*_content_list.json"))
        if start != expected or len(artifacts) != 1:
            raise ValueError("Expected complete, non-overlapping parts with exactly one content list each")
        elements = json.loads(artifacts[0].read_bytes())
        if not isinstance(elements, list) or any(
            type(element["page_idx"]) is not int or not 0 <= element["page_idx"] <= end - start for element in elements
        ):
            raise ValueError("Invalid MinerU content list or element page")
        yield part.name, start, end, elements
        expected = end + 1
    if expected != pages + 1:
        raise ValueError("Parts do not cover every PDF page")
