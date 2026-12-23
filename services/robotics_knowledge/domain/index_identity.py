# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stable identities shared by index ingestion and retrieval evidence."""

import hashlib

SEARCHABLE_CHUNK_KINDS = frozenset({"text", "table"})


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def index_item_id(document_id: str, kind: str, content_id: str) -> str:
    return digest(f"{document_id}:{kind}:{content_id}".encode())
