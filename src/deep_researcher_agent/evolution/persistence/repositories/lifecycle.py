# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Database-only CAS commands. All external evidence must already be verified."""

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from sqlalchemy import update

from ...domain.enums import DispatchStatus
from ...domain.enums import EvaluationStatus
from ...domain.enums import ExecutionMode
from ...domain.enums import ExperimentStatus
from ...domain.enums import RootLinkStatus
from ...domain.enums import RunStatus
from ...schemas.common import ArtifactRef
from ...schemas.evaluation import Evaluation
from ...schemas.experiment import Experiment
from ...schemas.run import Run
from ...schemas.trajectory import Trajectory
from ..database import TransactionSession
from ..schema import evaluations
from ..schema import experiments
from ..schema import runs
from .base import InvalidTransition
from .base import NotFound
from .base import PlanMismatch
from .base import ScopeMismatch
from .base import VerifiedReferences
from .base import VersionConflict
from .base import equal_json
from .base import require_verified
from .coordination import lock_experiment
from .coordination import recompute_statistics
from .coordination import scoped
from .coordination import validate_version
from .evaluations import EvaluationRepository
from .evaluations import _references
from .experiments import ExperimentRepository
from .mapping import evaluation_to_columns
from .mapping import run_to_columns
from .plans import VerifiedPlan
from .plans import compare_registered_runs
from .plans import validate_plan_binding
from .runs import RunRepository

_RUN_TERMINAL = frozenset((RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED, RunStatus.TIMED_OUT))
_EVAL_TERMINAL = frozenset(
    (EvaluationStatus.SUCCEEDED, EvaluationStatus.FAILED, EvaluationStatus.CANCELLED, EvaluationStatus.TIMED_OUT)
)
_EXP_TERMINAL = frozenset(
    (ExperimentStatus.COMPLETED, ExperimentStatus.FAILED, ExperimentStatus.CANCELLED, ExperimentStatus.TIMED_OUT)
)
_RUN_FIELDS = (
    "status",
    "started_at",
    "finished_at",
    "output_ref",
    "artifact_refs",
    "effective_snapshot",
    "error_type",
    "error_message",
)
_EVAL_FIELDS = (
    "status",
    "started_at",
    "finished_at",
    "metric_details",
    "overall_score",
    "passed",
    "reasoning",
    "error_type",
    "error_message",
    "evidence_refs",
    "result_ref",
)


@dataclass(frozen=True)
class VerifiedRunEvent:
    """Trusted executor confirms a start, terminal result, or that no execution started.

    For async success the caller additionally checked JobStore's committed success for
    the exact job and output below, not a Graph return, HTTP response or Relay event.
    """

    scope_id: UUID
    run_id: UUID
    status: RunStatus
    job_system: str | None = None
    job_id: str | None = None
    committed_job_output: ArtifactRef | None = None
    output_verification: VerifiedReferences | None = None


@dataclass(frozen=True)
class VerifiedRootLink:
    """Trusted out-of-transaction verification that this root belongs to this Run."""

    scope_id: UUID
    run_id: UUID
    root_uuid: str


def _same(current, proposed, fields):
    left, right = current.model_dump(mode="json"), proposed.model_dump(mode="json")
    return all(equal_json(left[field], right[field]) for field in fields)


def _require_row(result):
    if result.scalar_one_or_none() is None:
        raise VersionConflict("concurrent write changed the expected state or version")


def _required(record):
    if record is None:
        raise NotFound("record does not exist in scope")
    return record


def _check_scope(scope_id, evidence_scope):
    if scope_id != evidence_scope:
        raise ScopeMismatch("trusted input scope differs from authorized scope")


def _validate_run_evidence(current, proposed, evidence):
    _check_scope(current.scope_id, evidence.scope_id)
    if evidence.run_id != current.run_id or evidence.status != proposed.status:
        raise InvalidTransition("run event does not attest this identity and status")
    if (current.job_system, current.job_id) != (evidence.job_system, evidence.job_id):
        raise InvalidTransition("run event does not attest the registered job binding")
    if proposed.status == RunStatus.RUNNING and current.execution_mode == ExecutionMode.ASYNC_JOB:
        if current.dispatch_status != DispatchStatus.ENQUEUED or current.job_id is None:
            raise InvalidTransition("async run must have a confirmed dispatch before starting")
    if proposed.status == RunStatus.SUCCEEDED and current.execution_mode == ExecutionMode.ASYNC_JOB:
        if (
            evidence.committed_job_output is None
            or evidence.committed_job_output != proposed.output_ref
            or current.job_id is None
        ):
            raise InvalidTransition("async success requires committed JobStore success evidence")
    refs = tuple(proposed.artifact_refs)
    if proposed.output_ref is not None:
        refs += (proposed.output_ref,)
    if proposed.effective_snapshot is not None and proposed.effective_snapshot.prompt_snapshot is not None:
        refs += tuple(
            entry.artifact_ref for entry in proposed.effective_snapshot.prompt_snapshot.entries if entry.artifact_ref
        )
    require_verified(current.scope_id, refs, evidence.output_verification)


class LifecycleRepository:
    """CAS APIs taking an authorized scope, explicit transaction, and expected state/token."""

    def transition_run(
        self,
        tx: TransactionSession,
        scope_id: UUID,
        proposed: Run,
        *,
        expected_status: RunStatus,
        expected_version: int,
        evidence: VerifiedRunEvent,
        expected_experiment_version: int | None = None,
    ) -> Run:
        proposed = Run.model_validate(proposed.model_dump(mode="python", warnings=False))
        _check_scope(scope_id, proposed.scope_id)
        validate_version(expected_version)
        repo = RunRepository()
        current = _required(repo.get(tx, scope_id, proposed.run_id))
        if not _same(
            current,
            proposed,
            (
                "run_id",
                "scope_id",
                "task_id",
                "experiment_id",
                "series_id",
                "retry_of_run_id",
                "attempt",
                "request_key",
                "execution_mode",
                "input_ref",
                "created_at",
            ),
        ):
            raise InvalidTransition("run immutable identity or creation fields differ")
        changes = {key: getattr(proposed, key) for key in _RUN_FIELDS}
        record = Run.model_validate(current.model_dump(mode="python") | changes)
        _validate_run_evidence(current, record, evidence)
        if current.status == record.status and _same(current, record, _RUN_FIELDS):
            return current
        if current.version_counter != expected_version:
            raise VersionConflict("run version is stale")
        if current.status != expected_status or not (
            (
                current.status == RunStatus.PENDING
                and record.status in (_RUN_TERMINAL - {RunStatus.SUCCEEDED}) | {RunStatus.RUNNING}
            )
            or (current.status == RunStatus.RUNNING and record.status in _RUN_TERMINAL)
        ):
            raise InvalidTransition("run state transition is not allowed")
        if record.status != RunStatus.RUNNING and record.started_at != current.started_at:
            raise InvalidTransition("run finish must preserve the original start time")
        if record.status == RunStatus.RUNNING and (record.error_type is not None or record.error_message is not None):
            raise InvalidTransition("run start cannot publish an error")
        if record.status != RunStatus.SUCCEEDED and (record.output_ref is not None or record.artifact_refs):
            raise InvalidTransition("only successful run transitions may publish a final output")
        with tx.write_group():
            if current.experiment_id is not None:
                locked = lock_experiment(tx, scope_id, current.experiment_id, expected_experiment_version)
                if record.status == RunStatus.RUNNING and locked.status != ExperimentStatus.RUNNING.value:
                    raise InvalidTransition("experiment must be running before its run can start")
            columns = run_to_columns(record)
            _require_row(
                tx.execute(
                    update(runs)
                    .where(
                        *scoped(runs, scope_id, runs.c.run_id, current.run_id),
                        runs.c.version_counter == expected_version,
                        runs.c.status == expected_status.value,
                    )
                    .values(
                        **{field: columns[field] for field in _RUN_FIELDS}, version_counter=runs.c.version_counter + 1
                    )
                    .returning(runs.c.run_id)
                )
            )
            if current.experiment_id is not None:
                recompute_statistics(tx, scope_id, current.experiment_id)
            return _required(repo.get(tx, scope_id, current.run_id))

    def transition_evaluation(
        self,
        tx: TransactionSession,
        scope_id: UUID,
        proposed: Evaluation,
        *,
        expected_status: EvaluationStatus,
        verification: VerifiedReferences | None = None,
        expected_experiment_version: int | None = None,
    ) -> Evaluation:
        proposed = Evaluation.model_validate(proposed.model_dump(mode="python", warnings=False))
        _check_scope(scope_id, proposed.scope_id)
        repo = EvaluationRepository()
        current = _required(repo.get(tx, scope_id, proposed.evaluation_id))
        if not _same(
            current,
            proposed,
            (
                "evaluation_id",
                "scope_id",
                "run_id",
                "request_key",
                "evaluator_name",
                "evaluator_version",
                "evaluator_snapshot",
                "judge_model",
                "created_at",
            ),
        ):
            raise InvalidTransition("evaluation immutable identity or creation fields differ")
        changes = {key: getattr(proposed, key) for key in _EVAL_FIELDS}
        record = Evaluation.model_validate(current.model_dump(mode="python") | changes)
        require_verified(scope_id, _references(record), verification)
        if current.status == record.status and _same(current, record, _EVAL_FIELDS):
            return current
        if current.status != expected_status or not (
            (
                current.status == EvaluationStatus.PENDING
                and record.status in (_EVAL_TERMINAL - {EvaluationStatus.SUCCEEDED}) | {EvaluationStatus.RUNNING}
            )
            or (current.status == EvaluationStatus.RUNNING and record.status in _EVAL_TERMINAL)
        ):
            raise InvalidTransition("evaluation state transition is not allowed")
        if record.status != EvaluationStatus.RUNNING and record.started_at != current.started_at:
            raise InvalidTransition("evaluation finish must preserve the original start time")
        if record.status == EvaluationStatus.RUNNING and (
            record.metric_details
            or _references(record)
            or record.evidence_refs
            or record.reasoning is not None
            or record.error_type is not None
            or record.error_message is not None
        ):
            raise InvalidTransition("evaluation start cannot publish a result")
        run = _required(RunRepository().get(tx, scope_id, current.run_id))
        with tx.write_group():
            if run.experiment_id is not None:
                lock_experiment(tx, scope_id, run.experiment_id, expected_experiment_version)
            columns = evaluation_to_columns(record)
            result = tx.execute(
                update(evaluations)
                .where(
                    *scoped(evaluations, scope_id, evaluations.c.evaluation_id, current.evaluation_id),
                    evaluations.c.status == expected_status.value,
                )
                .values(**{field: columns[field] for field in _EVAL_FIELDS})
                .returning(evaluations.c.evaluation_id)
            )
            if result.scalar_one_or_none() is None:
                winner = _required(repo.get(tx, scope_id, current.evaluation_id))
                if run.experiment_id is None and _same(winner, record, _EVAL_FIELDS):
                    return winner
                raise InvalidTransition("concurrent evaluation transition changed the expected state")
            if run.experiment_id is not None:
                recompute_statistics(tx, scope_id, run.experiment_id)
            return _required(repo.get(tx, scope_id, current.evaluation_id))

    def finish_experiment(
        self,
        tx: TransactionSession,
        scope_id: UUID,
        experiment_id: UUID,
        *,
        expected_version: int,
        expected_status: ExperimentStatus,
        status: ExperimentStatus,
        finished_at: datetime,
        verified_plan: VerifiedPlan | None = None,
    ) -> Experiment:
        validate_version(expected_version)
        repo = ExperimentRepository()
        current = _required(repo.get(tx, scope_id, experiment_id))
        if current.status == status and status in _EXP_TERMINAL and current.finished_at == finished_at:
            return current
        if current.stats_version != expected_version:
            raise VersionConflict("experiment statistics version is stale")
        if current.status != expected_status or not (
            (current.status == ExperimentStatus.RUNNING and status in _EXP_TERMINAL)
            or (current.status == ExperimentStatus.DRAFT and status == ExperimentStatus.CANCELLED)
        ):
            raise InvalidTransition("experiment state transition is not allowed")
        with tx.write_group():
            lock_experiment(tx, scope_id, experiment_id, expected_version)
            if status == ExperimentStatus.COMPLETED:
                if verified_plan is None or verified_plan.reference != current.plan_manifest_ref:
                    raise PlanMismatch("completion requires the verified sealed manifest")
                manifest = validate_plan_binding(verified_plan, scope_id, experiment_id, current.dataset_id)
                compare_registered_runs(tx, manifest)
            total, terminal = recompute_statistics(tx, scope_id, experiment_id)
            if status == ExperimentStatus.COMPLETED and not total == terminal == current.planned_run_count:
                raise InvalidTransition("completion requires every planned run in a terminal state")
            recomputed = _required(repo.get(tx, scope_id, experiment_id))
            record = Experiment.model_validate(
                recomputed.model_dump(mode="python") | {"status": status, "finished_at": finished_at}
            )
            tx.execute(
                update(experiments)
                .where(*scoped(experiments, scope_id, experiments.c.experiment_id, experiment_id))
                .values(status=record.status.value, finished_at=record.finished_at)
            )
            return record

    def recompute_experiment(
        self, tx: TransactionSession, scope_id: UUID, experiment_id: UUID, *, expected_version: int
    ) -> Experiment:
        with tx.write_group():
            lock_experiment(tx, scope_id, experiment_id, expected_version)
            recompute_statistics(tx, scope_id, experiment_id)
            return _required(ExperimentRepository().get(tx, scope_id, experiment_id))

    def bind_trace_root(self, tx: TransactionSession, scope_id: UUID, evidence: VerifiedRootLink) -> Run:
        _check_scope(scope_id, evidence.scope_id)
        criteria = scoped(runs, scope_id, runs.c.run_id, evidence.run_id)
        repo = RunRepository()
        current = _required(repo.get(tx, scope_id, evidence.run_id))
        candidate = Trajectory(
            run_id=current.run_id, root_link_status=RootLinkStatus.LINKED, relay_root_uuid=evidence.root_uuid
        )
        with tx.write_group():
            attached = tx.execute(
                update(runs)
                .where(*criteria, runs.c.relay_root_uuid.is_(None))
                .values(
                    relay_root_uuid=candidate.relay_root_uuid,
                    root_link_status=RootLinkStatus.LINKED.value,
                )
                .returning(runs.c.run_id)
            ).scalar_one_or_none()
            if attached is None:
                tx.execute(
                    update(runs)
                    .where(
                        *criteria,
                        runs.c.relay_root_uuid != candidate.relay_root_uuid,
                        runs.c.root_link_status != RootLinkStatus.CONFLICT.value,
                    )
                    .values(root_link_status=RootLinkStatus.CONFLICT.value)
                )
            return _required(repo.get(tx, scope_id, evidence.run_id))

    def record_dispatch(
        self,
        tx: TransactionSession,
        scope_id: UUID,
        run_id: UUID,
        *,
        expected_version: int,
        status: DispatchStatus,
        observed_at: datetime,
        job_system: str | None = None,
        job_id: str | None = None,
    ) -> Run:
        """Trusted caller attests confirmed dispatch; never changes business status."""
        validate_version(expected_version)
        repo = RunRepository()
        current = _required(repo.get(tx, scope_id, run_id))
        if current.dispatch_status == status and (current.job_system, current.job_id) == (job_system, job_id):
            return current
        if current.version_counter != expected_version:
            raise VersionConflict("run version is stale")
        if (
            current.status != RunStatus.PENDING
            or current.dispatch_status != DispatchStatus.PENDING
            or status not in (DispatchStatus.ENQUEUED, DispatchStatus.NOT_APPLIED)
            or (status == DispatchStatus.ENQUEUED and (job_system is None or job_id is None))
            or (status == DispatchStatus.NOT_APPLIED and (job_system is not None or job_id is not None))
        ):
            raise InvalidTransition("dispatch transition is not allowed")
        record = Run.model_validate(
            current.model_dump(mode="python")
            | {
                "dispatch_status": status,
                "dispatch_updated_at": observed_at,
                "job_id": job_id,
                "job_system": job_system,
            }
        )
        if record.dispatch_updated_at < current.dispatch_updated_at:
            raise InvalidTransition("dispatch evidence predates the recorded state")
        with tx.write_group():
            _require_row(
                tx.execute(
                    update(runs)
                    .where(
                        *scoped(runs, scope_id, runs.c.run_id, run_id),
                        runs.c.version_counter == expected_version,
                        runs.c.dispatch_status == DispatchStatus.PENDING.value,
                    )
                    .values(
                        dispatch_status=status.value,
                        dispatch_updated_at=record.dispatch_updated_at,
                        job_id=job_id,
                        job_system=job_system,
                        version_counter=runs.c.version_counter + 1,
                    )
                    .returning(runs.c.run_id)
                )
            )
            return _required(repo.get(tx, scope_id, run_id))
