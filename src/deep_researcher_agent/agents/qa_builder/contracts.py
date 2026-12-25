# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small, stable contracts for generated QA datasets."""

from __future__ import annotations

from pydantic import BaseModel
from pydantic import Field


class QASample(BaseModel):
    """One topic row. Evidence is stored separately in qrels.txt."""

    qid: str = Field(pattern=r"^qa-[0-9]{6}$")
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class QARelation(BaseModel):
    """One positive question to chunk relation in TREC qrels format."""

    qid: str = Field(pattern=r"^qa-[0-9]{6}$")
    chunk_id: str = Field(min_length=1)
    relevance: int = Field(default=1, ge=1)
