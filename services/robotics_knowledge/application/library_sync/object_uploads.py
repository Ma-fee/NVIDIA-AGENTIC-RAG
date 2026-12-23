# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Archive a local artifact and derive its canonical image key when applicable."""

from __future__ import annotations

import mimetypes

from robotics_knowledge.application.library_sync.local_files import sha256_file
from robotics_knowledge.domain.ports import ObjectStore


def upload_candidate(item, objects: ObjectStore):
    path = item["path"]
    key = item["object_key"]
    size = path.stat().st_size
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    skipped = objects.has_object_with_size(key, size)
    if not skipped:
        objects.upload_file(key, path, content_type)
    canonical_key = None
    content_sha256 = None
    if item["artifact_type"] == "image":
        content_sha256 = sha256_file(path)
        canonical_key = f"library/images/{content_sha256}{path.suffix.lower()}"
        if not objects.has_object_with_size(canonical_key, size):
            objects.upload_file(canonical_key, path, content_type)
    return {
        **item,
        "size_bytes": size,
        "skipped": skipped,
        "content_type": content_type,
        "canonical_key": canonical_key,
        "content_sha256": content_sha256,
    }
