# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared Evolution record types; structural validation does not grant access."""

import json
from typing import Annotated
from typing import Self
from urllib.parse import unquote
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import AfterValidator
from pydantic import AwareDatetime
from pydantic import BaseModel
from pydantic import BeforeValidator
from pydantic import ConfigDict
from pydantic import Field
from pydantic import PlainSerializer
from pydantic import StringConstraints
from pydantic import ValidationError
from pydantic import model_validator
from pydantic_core import PydanticCustomError

from ..domain.common import canonical_uuid4
from ..domain.common import normalize_utc
from ..domain.common import utc_wire
from ..domain.enums import DatasetSplit
from ..domain.enums import Difficulty

EvolutionID = Annotated[UUID, BeforeValidator(canonical_uuid4)]
ScopeID = EvolutionID
Timestamp = Annotated[AwareDatetime, AfterValidator(normalize_utc), PlainSerializer(utc_wire, when_used="json")]
Digest = Annotated[str, StringConstraints(strict=True, min_length=71, max_length=71, pattern=r"^sha256:[0-9a-f]{64}$")]
ShortText = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=128)]
Tag = Annotated[str, StringConstraints(strict=True, max_length=64)]
Tags = Annotated[tuple[Tag, ...], Field(max_length=32)]


def _check_uri(value: str) -> str:
    if not value.startswith(("artifact://", "document://", "trace://")):
        raise ValueError("expected an internal Evolution URI")
    decoded = unquote(value, errors="strict")
    if any(char in decoded for char in "?#@\\%") or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in decoded):
        raise ValueError("unsafe characters in Evolution URI")
    if any(char in value for char in "?#@\\") or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError("unsafe characters in Evolution URI")
    parts = urlsplit(decoded)
    if not parts.netloc or any(segment in {".", ".."} for segment in (parts.netloc + parts.path).split("/")):
        raise ValueError("invalid Evolution URI location")
    return value


SafeURI = Annotated[str, StringConstraints(strict=True, max_length=2048), AfterValidator(_check_uri)]


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError("non-finite JSON value")


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, hide_input_in_errors=True)

    @classmethod
    def model_validate_json(cls, json_data: str | bytes | bytearray, **kwargs) -> Self:
        # Pydantic's normal JSON parser accepts duplicate keys; scan before normal validation.
        try:
            json.loads(json_data, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            raise ValidationError.from_exception_data(
                cls.__name__,
                [{"type": PydanticCustomError("invalid_evolution_json", "Invalid Evolution JSON"), "input": None}],
                hide_input=True,
            ) from None
        return super().model_validate_json(json_data, **kwargs)


class ArtifactRef(Record):
    artifact_id: EvolutionID
    uri: SafeURI
    immutable_version: Annotated[str, StringConstraints(strict=True, min_length=1)]
    digest: Digest
    media_type: Annotated[str, StringConstraints(strict=True, min_length=1)]
    content_encoding: Annotated[str, StringConstraints(strict=True, min_length=1)] | None = None


class _Metadata(Record):
    @model_validator(mode="after")
    def check_size(self) -> Self:
        if len(self.model_dump_json().encode("utf-8")) > 8192:
            raise ValueError("metadata exceeds 8 KiB")
        return self


MetadataText = Annotated[str, StringConstraints(strict=True, max_length=128)]


class DatasetMetadata(_Metadata):
    language: MetadataText | None = None
    domain: MetadataText | None = None
    tags: Tags = ()
    generation_method: MetadataText | None = None
    source_system: MetadataText | None = None


class TaskMetadata(_Metadata):
    language: MetadataText | None = None
    category: MetadataText | None = None
    difficulty: Difficulty | None = None
    tags: Tags = ()
    generation_method: MetadataText | None = None
    split: DatasetSplit | None = None
