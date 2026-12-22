# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed P0-03 §16 plan input, bound to externally verified Publisher bytes."""

import json
from dataclasses import dataclass
from typing import Annotated
from typing import Literal
from typing import Self
from uuid import UUID

from pydantic import Field
from pydantic import StrictInt
from pydantic import model_validator
from sqlalchemy import select

from ...schemas.common import ArtifactRef
from ...schemas.common import EvolutionID
from ...schemas.common import Record
from ...schemas.task import Identifier
from ..schema import runs
from ..schema import tasks
from .base import PlanMismatch
from .base import ScopeMismatch
from .base import VerifiedReferences
from .base import require_verified


class PlanEntryV1(Record):
    run_id: EvolutionID
    request_key: EvolutionID
    task_id: EvolutionID
    series_id: EvolutionID
    attempt: Annotated[StrictInt, Field(ge=1)]
    retry_of_run_id: EvolutionID | None
    eval_item_id: Identifier
    rep_index: Annotated[StrictInt, Field(ge=0)]


class PlanManifestV1(Record):
    schema_version: Literal["1"]
    scope_id: EvolutionID
    experiment_id: EvolutionID
    dataset_id: EvolutionID | None
    entries: Annotated[tuple[PlanEntryV1, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_entries(self) -> Self:
        run_ids = [entry.run_id for entry in self.entries]
        if run_ids != sorted(set(run_ids)):
            raise ValueError("manifest run IDs must be unique and ordered")
        for name in ("request_key", "eval_item_id"):
            if len({getattr(entry, name) for entry in self.entries}) != len(self.entries):
                raise ValueError("manifest request keys and item IDs must be unique")
        return self


@dataclass(frozen=True)
class VerifiedPlan:
    """Trusted caller attests these exact bytes were opened and verified for this ref.

    The repository neither fetches bytes nor verifies a publisher. This is not client input.
    """

    reference: ArtifactRef
    manifest: PlanManifestV1

    @classmethod
    def from_verified_bytes(
        cls, scope_id: UUID, reference: ArtifactRef, content: bytes, *, verification: VerifiedReferences
    ) -> Self:
        require_verified(scope_id, (reference,), verification)
        manifest = PlanManifestV1.model_validate_json(content.decode("utf-8"))
        canonical = json.dumps(
            manifest.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        if canonical.encode("utf-8") != content:
            raise PlanMismatch("manifest bytes are not canonical UTF-8 JSON")
        if manifest.scope_id != scope_id:
            raise ScopeMismatch("verified manifest scope differs from authorized scope")
        return cls(reference, manifest)


def validate_plan_binding(plan, scope_id, experiment_id, dataset_id):
    manifest = PlanManifestV1.model_validate(plan.manifest.model_dump(mode="python"))
    if manifest.scope_id != scope_id:
        raise ScopeMismatch("verified manifest scope differs from authorized scope")
    if manifest.experiment_id != experiment_id or manifest.dataset_id != dataset_id:
        raise PlanMismatch("manifest experiment or dataset does not match")
    return manifest


def compare_registered_runs(tx, manifest):
    columns = ("run_id", "request_key", "task_id", "series_id", "attempt", "retry_of_run_id")
    actual = tx.execute(
        select(*(runs.c[name] for name in columns), tasks.c.dataset_id)
        .select_from(runs.join(tasks, (runs.c.scope_id == tasks.c.scope_id) & (runs.c.task_id == tasks.c.task_id)))
        .where(
            runs.c.scope_id == manifest.scope_id,
            tasks.c.scope_id == manifest.scope_id,
            runs.c.experiment_id == manifest.experiment_id,
        )
        .order_by(runs.c.run_id)
    )
    expected = {tuple(getattr(entry, name) for name in columns) + (manifest.dataset_id,) for entry in manifest.entries}
    if {tuple(row) for row in actual} != expected:
        raise PlanMismatch("manifest entries do not match registered runs and their datasets")
