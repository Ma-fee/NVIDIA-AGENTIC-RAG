# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional small integration test against local curated data, without paid API calls."""

import importlib.util
import json
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from robotics_knowledge.domain.models import Chunk
from robotics_knowledge.domain.models import Document
from robotics_knowledge.domain.models import ImageAsset
from robotics_knowledge.domain.models import Section
from robotics_knowledge.interfaces.retrieval_api import create_app

ROOT = Path(__file__).resolve().parents[3] / "robotics_library"
SPEC = importlib.util.spec_from_file_location("robotics_test_fakes", Path(__file__).with_name("test_retrieval_api.py"))
test_module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = test_module
SPEC.loader.exec_module(test_module)


@pytest.mark.skipif(
    not (ROOT / "curator_trials/IRB_360/report.json").is_file(), reason="Local robotics data not available"
)
def test_irb_sample_with_fake_api(tmp_path, monkeypatch):
    source = ROOT / "curator_trials/IRB_360"
    report = json.loads((source / "report.json").read_text())
    document_id = report["pdf_sha256"]
    navigation = json.loads((source / "navigation.json").read_text())
    with (source / "chunks.jsonl").open() as f:
        chunks = [Chunk(**json.loads(next(f))) for _ in range(4)]
    with (source / "image_assets.jsonl").open() as f:
        images = []
        for _ in range(2):
            row = json.loads(next(f))
            images.append(
                ImageAsset(row["asset_id"], row.get("size", []), f"images/{row['asset_id']}.jpg", row["occurrences"])
            )
    sections = [
        Section(
            n["id"],
            i,
            n.get("number"),
            n.get("title", ""),
            n.get("parent_id"),
            n.get("pages", []),
            n.get("subheadings", []),
        )
        for i, n in enumerate(navigation)
    ]
    docs = [
        Document(
            id=document_id,
            code=None,
            title=Path(report["pdf"]).stem,
            category=report.get("source_category") or "",
            language=report.get("document_language"),
            page_count=report.get("pdf_pages"),
            revision=None,
            source_filename="irb360.pdf",
            source_object_key=f"documents/{document_id}/source/irb360.pdf",
        )
    ]
    catalog = test_module.FakeCatalog(
        docs,
        {document_id: sections},
        {document_id: chunks},
        {document_id: images},
    )
    objects = test_module.FakeObjects({img.source_object_key: b"fake-image" for img in images})
    monkeypatch.setenv("ROBOTICS_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-key")

    def embed(_request):
        return httpx.Response(200, json={"data": [{"embedding": [1.0, 0.5, 0.25]}]})

    app = create_app(transport=httpx.MockTransport(embed), catalog=catalog, objects=objects)
    with TestClient(app) as client:
        response = client.post("/ingestions", json={"document_id": document_id})
        assert response.status_code == 202
        job_url = "/ingestions/" + response.json()["job_id"]
        for _ in range(200):
            job = client.get(job_url).json()
            if job["status"] not in ("queued", "running"):
                break
            time.sleep(0.05)
        assert job["status"] == "complete", job
        assert job["failed"] == 0
        assert job["embedded"] + job["reused"] == 6
        result = client.post("/search", json={"query": "IRB 360", "document_id": document_id}).json()["results"]
        assert len(result["text"]) == 4
        assert len(result["image"]) == 2
        assert client.get(result["image"][0]["image_url"]).status_code == 200
