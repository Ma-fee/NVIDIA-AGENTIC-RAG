# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

from pipelines.robotics.curation.shadow_language_audit import compare
from pipelines.robotics.curation.shadow_language_audit import sample_chunks


class Detector:
    def score_document(self, text):
        assert text.strip()
        return "[0.95, 'tr']"


def test_shadow_comparison_is_read_only_and_reports_difference(tmp_path):
    doc = tmp_path / "document"
    doc.mkdir()
    report = {"pdf_sha256": "abc", "document_language": "en"}
    (doc / "report.json").write_text(json.dumps(report))
    (doc / "chunks.jsonl").write_text(json.dumps({"text": "robot bakımı"}) + "\n")
    before = (doc / "report.json").read_bytes()
    result = compare(tmp_path, Detector(), 30)
    assert result["differences"] == 1
    assert result["documents"][0]["predicted_language"] == "tr"
    assert (doc / "report.json").read_bytes() == before


def test_empty_missing_and_bounded_sample(tmp_path):
    doc = tmp_path / "empty"
    doc.mkdir()
    (doc / "report.json").write_text(json.dumps({"pdf_sha256": "x", "document_language": "en"}))
    (doc / "chunks.jsonl").write_text(json.dumps({"text": ""}) + "\n")
    assert compare(tmp_path, Detector(), 5)["not_compared"] == 1
    (doc / "chunks.jsonl").write_text(json.dumps({"text": "abcdefgh"}) + "\n")
    assert sample_chunks(doc / "chunks.jsonl", 3) == "abc"
    (doc / "chunks.jsonl").unlink()
    assert compare(tmp_path, Detector(), 5)["documents"][0]["status"] == "error"
