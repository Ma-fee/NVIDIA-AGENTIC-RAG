# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Offline HTML table adapter: expand geometry without sending cell values to pandas."""

from __future__ import annotations

from copy import copy
from io import StringIO

import pandas as pd
from bs4 import BeautifulSoup
from bs4 import Tag

MEDIA_SELECTOR = "img, svg, math, object, embed, iframe, audio, video, canvas, input"


def single_table(html: str) -> Tag:
    tables = BeautifulSoup(html, "lxml").find_all("table")
    if len(tables) != 1:
        raise ValueError("Expected one non-nested table")
    return tables[0]


def cell_text(cell: Tag) -> str:
    element = copy(cell)
    for line_break in element.find_all("br"):
        line_break.replace_with(" ")
    return " ".join(element.get_text().split())


def expand_cell_tokens(table: Tag) -> tuple[list[list[str]], dict[str, Tag]]:
    """Expand spans with pandas while keeping the original cells available to callers."""
    tagged = copy(table)
    cells = table.find_all(["td", "th"])
    source = {f"robotics-cell-{index}": cell for index, cell in enumerate(cells)}
    for token, cell in zip(source, tagged.find_all(["td", "th"]), strict=True):
        cell.name = "td"
        cell.string = token
    # Avoid pandas inferring headers; consumers establish semantics independently.
    for head in tagged.find_all("thead"):
        head.name = "tbody"
    frames = pd.read_html(
        StringIO(str(tagged)), flavor="lxml", header=None, keep_default_na=False, displayed_only=False
    )
    if len(frames) != 1:
        raise ValueError("Expected one parsed table")
    grid = frames[0].values.tolist()
    if any(token != "" and token not in source for row in grid for token in row):
        raise ValueError("Unexpected cell token in parsed table")
    return grid, source


def expand_text_grid(table: Tag) -> list[list[str]]:
    grid, source = expand_cell_tokens(table)
    values = {token: cell_text(cell) for token, cell in source.items()}
    values[""] = ""  # pandas pads ragged rows with an empty string.
    return [[values[token] for token in row] for row in grid]
