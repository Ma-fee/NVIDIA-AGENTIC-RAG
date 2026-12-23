# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the offline archive and catalog sync."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from robotics_knowledge.application.library_sync import source_key_resolver
from robotics_knowledge.application.library_sync import sync_library
from robotics_knowledge.application.library_sync import upload_candidate


class FakeObjects:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def ensure_bucket(self) -> None:
        pass

    def has_object_with_size(self, key: str, size: int) -> bool:
        return key in self.objects and len(self.objects[key]) == size

    def upload_file(self, key: str, path: Path, content_type: str) -> None:
        self.objects[key] = path.read_bytes()

    def read_bytes(self, key: str) -> bytes:
        return self.objects[key]


class RecordingCatalog:
    def __init__(self):
        self.events = []

    def apply_migrations(self):
        self.events.append(("migrations",))

    def upsert_document(self, document):
        self.events.append(("document", document))

    def update_parse_status(self, document_id, status):
        self.events.append(("parse_status", document_id, status))

    def replace_curation(self, document_id, *records):
        self.events.append(("curation", document_id, records))


def test_sync_dry_run_archive_and_curation_contract(tmp_path):
    def put(relative, content):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    pdf = b"test PDF bytes"
    doc_id = hashlib.sha256(pdf).hexdigest()
    part = "parsed/manual/mineru_vlm_parts/pages_0001_0001"
    image = put(f"{part}/output/images/diagram.jpg", b"test image bytes")
    put("pdf_originals/01_Manuals/DOC-1__Manual.pdf", pdf)
    put(
        f"{part}/state.json",
        json.dumps({"source_sha256": doc_id, "page_start": 1, "page_end": 1, "status": "complete"}).encode(),
    )
    put(f"{part}/output/layout.json", b"{}")
    curated = "curator_trials/candidate"
    occurrence = {"section_id": "sec:1", "sources": [{"pdf_page": 1}]}
    put(f"{curated}/report.json", json.dumps({"pdf_sha256": doc_id}).encode())
    put(f"{curated}/navigation.json", json.dumps([{"id": "sec:1", "title": "Motor", "pages": [1]}]).encode())
    put(
        f"{curated}/chunks.jsonl",
        json.dumps({"content_id": "chunk1", "kind": "text", "text": "Motor", "occurrences": [occurrence]}).encode(),
    )
    put(
        f"{curated}/image_assets.jsonl",
        json.dumps({"asset_id": "img1", "source": str(image), "occurrences": [{"pdf_page": 1}]}).encode(),
    )

    objects = FakeObjects()
    catalog = RecordingCatalog()
    dry = sync_library(tmp_path, document_id=doc_id, catalog=catalog, objects=objects, dry_run=True)
    assert dry["by_type"] == {
        "original_pdf": 1,
        "parse_state": 1,
        "image": 1,
        "curated_report_json": 1,
        "curated_navigation_json": 1,
        "curated_chunks_jsonl": 1,
        "curated_image_assets_jsonl": 1,
    }
    assert not catalog.events and not objects.objects

    synced = sync_library(tmp_path, document_id=doc_id, catalog=catalog, objects=objects, workers=1)
    assert synced == {"documents": 1, "files": 7, "uploaded": 7, "skipped": 0, "bytes": dry["bytes"], "curated": 1}
    assert [event[0] for event in catalog.events] == ["migrations", "document", "parse_status", "curation"]
    assert catalog.events[1][1].id == doc_id
    assert catalog.events[2] == ("parse_status", doc_id, "complete")
    assert catalog.events[3][1] == doc_id
    sections, blocks, chunks, images, groups = catalog.events[3][2]
    assert not blocks and not groups
    assert sections[0].pages == [1]
    assert chunks[0].text == "Motor" and chunks[0].occurrences == [occurrence]
    canonical_key = f"library/images/{hashlib.sha256(image.read_bytes()).hexdigest()}.jpg"
    assert images[0].source_object_key == canonical_key and images[0].source_name == "diagram.jpg"
    assert objects.objects[canonical_key] == image.read_bytes()
    assert not any(key.endswith("/layout.json") for key in objects.objects)
    again = sync_library(tmp_path, document_id=doc_id, catalog=catalog, objects=objects, workers=1)
    assert again == {**synced, "uploaded": 0, "skipped": 7}


def test_upload_candidate_uploads_one_canonical_image_object(tmp_path):
    content = b"identical-image-bytes"
    first = tmp_path / "a.jpg"
    second = tmp_path / "b.jpg"
    first.write_bytes(content)
    second.write_bytes(content)
    objects = FakeObjects()
    first_item = {
        "artifact_type": "image",
        "object_key": "documents/doc1/parsed/p/output/images/a.jpg",
        "path": first,
    }
    second_item = {
        "artifact_type": "image",
        "object_key": "documents/doc2/parsed/p/output/images/b.jpg",
        "path": second,
    }

    first_result = upload_candidate(first_item, objects)
    second_result = upload_candidate(second_item, objects)

    expected_sha = hashlib.sha256(content).hexdigest()
    expected_canonical = f"library/images/{expected_sha}.jpg"
    assert first_result["content_sha256"] == expected_sha
    assert second_result["content_sha256"] == expected_sha
    assert first_result["canonical_key"] == expected_canonical
    assert second_result["canonical_key"] == expected_canonical
    assert first_item["object_key"] in objects.objects
    assert second_item["object_key"] in objects.objects
    assert expected_canonical in objects.objects


def test_source_key_resolver_aliases_images_to_canonical_key():
    canonical = "library/images/" + "a" * 64 + ".jpg"
    path_to_key = {
        "local/a.jpg": "documents/" + "d" * 64 + "/parsed/pages_0001_0200/output/images/orig.jpg",
    }
    aliases = {
        "documents/" + "d" * 64 + "/parsed/pages_0001_0200/output/images/orig.jpg": canonical,
    }
    resolve = source_key_resolver(path_to_key, "d" * 64, aliases)

    assert resolve("local/a.jpg") == canonical
    assert resolve("file:///old/staging/mineru_vlm_parts/pages_0001_0200/output/images/orig.jpg") == canonical
