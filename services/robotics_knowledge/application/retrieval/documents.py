# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Curated document lookup shared by retrieval and ingestion."""

import asyncio

from robotics_knowledge.domain.errors import NotFoundError
from robotics_knowledge.domain.models import Document
from robotics_knowledge.domain.ports import LibraryCatalog


async def require_curated_document(catalog: LibraryCatalog, document_id: str) -> Document:
    doc = await asyncio.to_thread(catalog.document, document_id, True)
    if not doc:
        raise NotFoundError("Curated document not found")
    return doc
