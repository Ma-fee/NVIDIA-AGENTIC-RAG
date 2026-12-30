# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable benchmark case contracts and split integrity checks."""

import json
import re
from pathlib import Path

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_validator

from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.common.storage import digest


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    case_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    reference_chunk_ids: list[str] = Field(min_length=1)
    group: str = "default"

    @field_validator("reference_chunk_ids")
    @classmethod
    def valid_reference_ids(cls, values):
        if any(not value for value in values) or len(values) != len(set(values)):
            raise ValueError("reference chunk IDs must be nonempty and unique")
        return values


def normalize_question(question: str) -> str:
    return re.sub(r"\s+", " ", question.casefold()).strip()


def load_cases(path: str) -> tuple[list[Case], str]:
    raw = Path(path).expanduser().read_bytes()
    data = json.loads(raw)
    cases = [Case.model_validate(item) for item in (data["cases"] if isinstance(data, dict) else data)]
    if (
        not cases
        or len({case.case_id for case in cases}) != len(cases)
        or len({normalize_question(case.question) for case in cases}) != len(cases)
    ):
        raise BoundaryError("evaluation cases must be nonempty with unique IDs and questions")
    return cases, digest(raw)


def check_disjoint(development: list[Case], holdout: list[Case]) -> None:
    if {case.case_id for case in development} & {case.case_id for case in holdout} or {
        normalize_question(case.question) for case in development
    } & {normalize_question(case.question) for case in holdout}:
        raise BoundaryError("development and holdout must be independent; historical semantic review is also required")
