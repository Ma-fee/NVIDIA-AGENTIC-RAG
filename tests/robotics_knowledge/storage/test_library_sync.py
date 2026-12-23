# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for canonical image deduplication helpers in library sync."""

from __future__ import annotations

import hashlib
from pathlib import Path

from robotics_knowledge.application.library_sync import source_key_resolver
from robotics_knowledge.application.library_sync import upload_candidate


class FakeObjects:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def has_object_with_size(self, key: str, size: int) -> bool:
        return key in self.objects and len(self.objects[key]) == size

    def upload_file(self, key: str, path: Path, content_type: str) -> None:
        self.objects[key] = path.read_bytes()

    def read_bytes(self, key: str) -> bytes:
        return self.objects[key]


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
