# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from robotics_knowledge.application.retrieval.evidence import table_payload


def test_table_evidence_does_not_infer_headers_or_flatten_merged_layout():
    ambiguous = table_payload("<table><tr><td>A</td><td>12</td></tr></table>")
    assert ambiguous == {"row_count": 1, "headers": [], "requires_html_context": False, "matched_rows": []}
    merged_html = (
        '<table><tr><th colspan="2">Connector A</th><th colspan="2">Connector B</th></tr>'
        "<tr><th>Name</th><th>Pin</th><th>Name</th><th>Pin</th></tr>"
        "<tr><td>X</td><td>12</td><td>Y</td><td>13</td></tr></table>"
    )
    hint = {"row_index": 2, "text": "X | 12 | Y | 13"}
    assert table_payload(merged_html, [hint]) == {
        "row_count": 3,
        "headers": [],
        "requires_html_context": True,
        "matched_rows": [hint],
    }
