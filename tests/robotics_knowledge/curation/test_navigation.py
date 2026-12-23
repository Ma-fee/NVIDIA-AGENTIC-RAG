# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pipelines.robotics.curation.curate_mineru_document import normalize_navigation


def test_navigation_uses_nearest_existing_ancestor_and_sorts_pages():
    sections = {
        "sec:4.1.1": {"parent_id": "sec:4.1", "pages": [5, 3, 5]},
        "sec:4": {"parent_id": None, "pages": [2]},
        "sec:4.1.1.1": {"parent_id": "sec:4.1.1", "pages": [6]},
        "sec:5.1": {"parent_id": "sec:5", "pages": []},
    }

    normalize_navigation(sections)

    assert sections["sec:4.1.1"] == {"parent_id": "sec:4", "pages": [3, 5]}
    assert sections["sec:4.1.1.1"]["parent_id"] == "sec:4.1.1"
    assert sections["sec:5.1"]["parent_id"] is None
