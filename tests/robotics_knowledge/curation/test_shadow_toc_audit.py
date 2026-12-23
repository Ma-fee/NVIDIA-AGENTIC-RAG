# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from pipelines.robotics.curation.shadow_toc_audit import Window
from pipelines.robotics.curation.shadow_toc_audit import _audit_pdf
from pipelines.robotics.curation.shadow_toc_audit import _label
from pipelines.robotics.curation.shadow_toc_audit import classify_page
from pipelines.robotics.curation.shadow_toc_audit import link_centers
from pipelines.robotics.curation.shadow_toc_audit import outline_window
from pipelines.robotics.parsing.mineru_local_parts import iter_verified_parts


class Destination:
    def __init__(self, title, page):
        self.title = title
        self.page = page


class Annotation:
    def __init__(self, rect, *, subtype="/Link", destination=True):
        self.data = {"/Subtype": subtype, "/Rect": rect}
        if destination:
            self.data["/Dest"] = [4, "/Fit"]

    def get_object(self):
        return self.data


class Page(dict):
    rotation = 0
    cropbox = (0, 0, 100, 100)
    mediabox = (0, 0, 100, 100)


def test_outline_range_stops_before_body_and_abstains_on_ambiguous_bookmarks():
    class Reader:
        pages = [object() for _ in range(10)]
        outline = [Destination("Cover", 0), Destination("İçindekiler", 2), Destination("Overview", 4)]

        @staticmethod
        def get_destination_page_number(entry):
            return entry.page

    assert _label(" İÇİNDEKİLER ") == "içindekiler"
    assert outline_window(Reader()) == Window(3, 5)
    Reader.outline = [Destination("Cover", 0), Destination("Contents", 2)]
    assert outline_window(Reader()) is None
    Reader.outline.append(Destination("Contents", 3))
    assert outline_window(Reader()) is None


def test_internal_link_rows_distinguish_navigation_from_a_local_directory_heading():
    page = Page({"/Annots": [Annotation([0, 90 - row, 20, 100 - row]) for row in (10, 20, 30)]})
    page["/Annots"].append(Annotation([30, 50, 40, 60], destination=False))
    centers = link_centers(page)
    assert len(centers) == 3
    heading = {"type": "text", "text_level": 2, "text": "目录", "bbox": [100, 100, 800, 140]}
    contents = {
        "type": "text",
        "text": "1 第一章 …… 1\n2 第二章 …… 5\n索引 9",
        "bbox": [0, 0, 1000, 200],
    }
    outcomes = classify_page(10, [heading, contents], Window(10, 12), centers, 20, set())
    assert outcomes == {0: "pending_review", 1: "pending_review"}
    # Link rectangles only become TOC evidence when several page-numbered entries align.
    centers = {(x, y) for y in (20.0, 40.0, 60.0) for x in (25.0, 975.0)}
    assert classify_page(10, [heading, contents], Window(10, 12), centers, 20, set()) == {
        0: "exclude_toc",
        1: "exclude_toc",
    }
    body = classify_page(10, [heading], Window(1, 10), centers, 20, {0})
    assert body == {0: "retain"}


def test_page_without_a_toc_heading_does_not_exclude_body_and_ambiguous_pages_abstain():
    contents = {"type": "text", "text": "Chapter 1 ...... 1\nChapter 2 ...... 3", "bbox": [0, 0, 1000, 200]}
    linked = {(x, y) for y in (20.0, 40.0, 60.0) for x in (10.0, 990.0)}
    assert classify_page(4, [contents], Window(3, 6), linked, 10, {0}) == {0: "exclude_toc"}
    assert classify_page(6, [contents], Window(3, 8), set(), 10, {0}) == {0: "pending_review"}
    assert classify_page(11, [contents], None, linked, 10, {0}) == {0: "pending_review"}
    body = {"type": "text", "text": "the word directory appears in ordinary prose", "bbox": [0, 0, 1000, 200]}
    assert classify_page(12, [body], Window(3, 11), linked, 20, set()) == {0: "retain"}
    running_heading = {"type": "header", "text": "目录", "bbox": [100, 10, 800, 30]}
    assert classify_page(5, [running_heading, contents], Window(3, 8), linked, 10, set()) == {1: "exclude_toc"}
    ambiguous = {"type": "text", "text": "ordinary paragraph", "bbox": [0, 50, 1000, 100]}
    assert classify_page(5, [running_heading, ambiguous], Window(3, 8), linked, 10, set()) == {1: "pending_review"}


def test_cropbox_or_rotation_disables_link_evidence():
    page = Page({"/Annots": [Annotation([1, 1, 2, 2])]})
    page.rotation = 90
    assert link_centers(page) == set()
    page.rotation = 0
    page.cropbox = (1, 1, 99, 99)
    assert link_centers(page) == set()


def test_shared_verified_part_reader_requires_full_page_coverage(tmp_path):
    root = tmp_path / "parts"
    part = root / "pages_0001_0002"
    (part / "output").mkdir(parents=True)
    (part / "state.json").write_text(
        json.dumps({"status": "complete", "source_sha256": "a" * 64, "page_start": 1, "page_end": 2})
    )
    (part / "output" / "content_content_list.json").write_text(json.dumps([{"page_idx": 1, "type": "text"}]))
    rows = list(iter_verified_parts(root, "a" * 64, 2))
    assert rows[0][:3] == ("pages_0001_0002", 1, 2)
    with pytest.raises(ValueError, match="cover"):
        list(iter_verified_parts(root, "a" * 64, 3))


def test_reported_review_point_requires_same_element_and_matches_pdf_decision(tmp_path):
    class OutlineReader:
        outline = [Destination("Cover", 0), Destination("Contents", 1), Destination("Body", 2)]
        pages = [Page({"/Annots": []}) for _ in range(4)]
        pages[1]["/Annots"] = [Annotation([0, 80 - y, 20, 90 - y]) for y in range(0, 80, 10)]

        @staticmethod
        def get_destination_page_number(entry):
            return entry.page

    parts = tmp_path / "parts"
    part = parts / "pages_0001_0004"
    (part / "output").mkdir(parents=True)
    (part / "state.json").write_text(
        json.dumps({"status": "complete", "source_sha256": "b" * 64, "page_start": 1, "page_end": 4})
    )
    elements = [
        {"page_idx": 1, "type": "text", "text_level": 2, "text": "Contents", "bbox": [0, 0, 100, 50]},
        {
            "page_idx": 1,
            "type": "text",
            "text": "First chapter .... 1\nSecond chapter .... 2",
            "bbox": [0, 0, 1000, 100],
        },
        {"page_idx": 3, "type": "table", "table_body": "<table></table>", "bbox": [0, 0, 500, 500]},
    ]
    (part / "output" / "content_content_list.json").write_text(json.dumps(elements))
    result = _audit_pdf(OutlineReader(), parts, "b" * 64, 4, [], lambda text: text)
    assert result["nonempty_table_regions_retained_after_legacy_exclusion"] == 1
    assert result["changes_by_kind"]["table"]["exclude_toc->retain"] == 1
