# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluation records with versioned and discriminated metric scales and values."""

from typing import Annotated
from typing import Literal
from typing import Self

from pydantic import Field
from pydantic import StrictBool
from pydantic import model_validator

from ..domain.enums import EvaluationStatus
from ..domain.enums import MetricKind
from ..domain.enums import MetricStatus
from .common import ArtifactRef
from .common import EvolutionID
from .common import Record
from .common import ScopeID
from .common import ShortText
from .common import Timestamp
from .experiment import EvaluatorConfigSnapshot
from .experiment import ModelRef
from .experiment import check_lifecycle
from .task import EvidenceRef
from .task import SafeText

Score = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class _Scale(Record):
    scale_id: ShortText
    scale_version: ShortText


class NumericScale(_Scale):
    kind: Literal[MetricKind.NUMERIC]
    minimum: Score | None = None
    maximum: Score | None = None
    unit: ShortText | None = None

    @model_validator(mode="after")
    def check_bounds(self) -> Self:
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("metric scale bounds are out of order")
        return self


class BooleanScale(_Scale):
    kind: Literal[MetricKind.BOOLEAN]


class CategoricalScale(_Scale):
    kind: Literal[MetricKind.CATEGORICAL]
    labels: Annotated[tuple[ShortText, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_labels(self) -> Self:
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("metric labels must be unique")
        return self


MetricScale = Annotated[NumericScale | BooleanScale | CategoricalScale, Field(discriminator="kind")]


class NumericValue(Record):
    kind: Literal[MetricKind.NUMERIC]
    score: Score


class BooleanValue(Record):
    kind: Literal[MetricKind.BOOLEAN]
    passed: StrictBool


class CategoricalValue(Record):
    kind: Literal[MetricKind.CATEGORICAL]
    label: ShortText


MetricValue = Annotated[NumericValue | BooleanValue | CategoricalValue, Field(discriminator="kind")]


class MetricResult(Record):
    name: ShortText
    metric_version: ShortText
    scale: MetricScale
    status: MetricStatus
    value: MetricValue | None = None
    reasoning: SafeText | None = None
    error_type: ShortText | None = None
    error_message: SafeText | None = None
    evidence_refs: tuple[EvidenceRef, ...] = ()

    @model_validator(mode="after")
    def check_result(self) -> Self:
        if (self.value is not None) != (self.status == MetricStatus.SCORED):
            raise ValueError("only SCORED metrics require a value")
        if self.status == MetricStatus.ERROR and self.error_type is None:
            raise ValueError("an ERROR metric requires an error type")
        if self.value is None:
            return self
        if self.value.kind != self.scale.kind:
            raise ValueError("metric value kind must match its scale")
        if (
            isinstance(self.scale, NumericScale)
            and isinstance(self.value, NumericValue)
            and (
                (self.scale.minimum is not None and self.value.score < self.scale.minimum)
                or (self.scale.maximum is not None and self.value.score > self.scale.maximum)
            )
        ):
            raise ValueError("score is outside the metric scale")
        if isinstance(self.scale, CategoricalScale) and isinstance(self.value, CategoricalValue):
            if self.value.label not in self.scale.labels:
                raise ValueError("label is outside the metric scale")
        return self


class Evaluation(Record):
    evaluation_id: EvolutionID
    scope_id: ScopeID
    run_id: EvolutionID
    evaluator_name: ShortText
    evaluator_version: ShortText | None = None
    evaluator_snapshot: EvaluatorConfigSnapshot
    judge_model: ModelRef | None = None
    metric_details: tuple[MetricResult, ...] = ()
    overall_score: Score | None = None
    passed: StrictBool | None = None
    status: EvaluationStatus
    reasoning: SafeText | None = None
    error_type: ShortText | None = None
    error_message: SafeText | None = None
    evidence_refs: tuple[EvidenceRef, ...] = ()
    result_ref: ArtifactRef | None = None
    request_key: EvolutionID
    created_at: Timestamp
    started_at: Timestamp | None = None
    finished_at: Timestamp | None = None

    @model_validator(mode="after")
    def check_evaluation(self) -> Self:
        if self.status != EvaluationStatus.SUCCEEDED and (self.overall_score is not None or self.passed is not None):
            raise ValueError("only a successful evaluation can have an overall result")
        if self.status == EvaluationStatus.FAILED and self.error_type is None:
            raise ValueError("a failed evaluation requires an error type")
        if len({metric.name for metric in self.metric_details}) != len(self.metric_details):
            raise ValueError("metric names must be unique within an evaluation")
        check_lifecycle(
            self.created_at,
            self.started_at,
            self.finished_at,
            pending=self.status == EvaluationStatus.PENDING,
            needs_start=self.status in (EvaluationStatus.RUNNING, EvaluationStatus.SUCCEEDED),
            terminal=self.status not in (EvaluationStatus.PENDING, EvaluationStatus.RUNNING),
        )
        return self
