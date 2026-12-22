# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evolution wire enums, independent of persistence and runtime adapters."""

from enum import StrEnum


class DatasetStatus(StrEnum):
    ACTIVE = "ACTIVE"
    RETIRED = "RETIRED"


class ExperimentStatus(StrEnum):
    DRAFT = "DRAFT"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


class RunStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


class EvaluationStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


class DispatchStatus(StrEnum):
    PENDING = "PENDING"
    ENQUEUED = "ENQUEUED"
    NOT_APPLIED = "NOT_APPLIED"


class RootLinkStatus(StrEnum):
    UNKNOWN = "UNKNOWN"
    LINKED = "LINKED"
    CONFLICT = "CONFLICT"


class EventCompleteness(StrEnum):
    UNKNOWN = "UNKNOWN"
    PARTIAL = "PARTIAL"
    COMPLETE = "COMPLETE"


class AtofExportStatus(StrEnum):
    NOT_CONFIGURED = "NOT_CONFIGURED"
    UNKNOWN = "UNKNOWN"
    PENDING = "PENDING"
    EXPORTED = "EXPORTED"
    FAILED = "FAILED"


class SourceType(StrEnum):
    PDF = "PDF"
    JSONL = "JSONL"
    CSV = "CSV"
    JSON = "JSON"
    FACTORY = "FACTORY"


class TaskType(StrEnum):
    PDF_QA = "PDF_QA"
    QA = "QA"
    INTERACTIVE = "INTERACTIVE"
    OTHER = "OTHER"


class ExecutionMode(StrEnum):
    SYNC = "SYNC"
    ASYNC_JOB = "ASYNC_JOB"


class TraceFormat(StrEnum):
    ATOF_JSONL = "ATOF_JSONL"
    OTLP = "OTLP"


class MetricKind(StrEnum):
    NUMERIC = "NUMERIC"
    BOOLEAN = "BOOLEAN"
    CATEGORICAL = "CATEGORICAL"


class MetricStatus(StrEnum):
    SCORED = "SCORED"
    SKIPPED = "SKIPPED"
    ERROR = "ERROR"


class SelectionMode(StrEnum):
    ALL = "ALL"
    FILTER = "FILTER"
    SAMPLE = "SAMPLE"
    EXPLICIT = "EXPLICIT"


class Difficulty(StrEnum):
    BEGINNER = "BEGINNER"
    INTERMEDIATE = "INTERMEDIATE"
    ADVANCED = "ADVANCED"
    EXPERT = "EXPERT"


class DatasetSplit(StrEnum):
    TRAIN = "TRAIN"
    VALIDATION = "VALIDATION"
    TEST = "TEST"
    HOLDOUT = "HOLDOUT"


class ComparisonType(StrEnum):
    DIFFERENT = "DIFFERENT"
    PLANNED_UNKNOWN = "PLANNED_UNKNOWN"
    EFFECTIVE_UNKNOWN = "EFFECTIVE_UNKNOWN"


class SnapshotSource(StrEnum):
    EXPERIMENT_PLAN = "EXPERIMENT_PLAN"
    REQUEST_OVERRIDE = "REQUEST_OVERRIDE"
    ENVIRONMENT = "ENVIRONMENT"
    PROVIDER_RESOLUTION = "PROVIDER_RESOLUTION"
    FALLBACK = "FALLBACK"
    RUNTIME_DEFAULT = "RUNTIME_DEFAULT"
    UNKNOWN = "UNKNOWN"
