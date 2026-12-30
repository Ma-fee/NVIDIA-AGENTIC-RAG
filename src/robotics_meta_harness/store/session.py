# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layer 3: Unified SessionStore managing immutable snapshots, lineage records, and /history/ views."""

import json
import math
import re
from pathlib import Path
from typing import Any

from robotics_meta_harness.common.fs import BoundaryError
from robotics_meta_harness.common.fs import Journal
from robotics_meta_harness.common.fs import digest
from robotics_meta_harness.common.fs import exclusive_lock
from robotics_meta_harness.common.fs import private_directory
from robotics_meta_harness.common.fs import read_regular_bytes
from robotics_meta_harness.common.fs import read_regular_json
from robotics_meta_harness.common.fs import require_sha256
from robotics_meta_harness.common.fs import write_atomic_json
from robotics_meta_harness.common.fs import write_immutable_json
from robotics_meta_harness.common.fs import write_new
from robotics_meta_harness.common.snapshot import directory_snapshot
from robotics_meta_harness.common.snapshot import extract_snapshot
from robotics_meta_harness.common.snapshot import git_snapshot
from robotics_meta_harness.dataset.benchmark import FrozenBenchmark

from .frontier import build_frontier
from .frontier import materialize_candidate_view
from .frontier import sanitize_report_cases
from .readonly import ReadOnlyFilesystemBackend

_SESSION_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
_EXPERIMENT_ID = re.compile(r"^development-[0-9a-f]{32}$")
_HEX32 = re.compile(r"^[0-9a-f]{32}$")
_SHORT_HEX = re.compile(r"^[0-9a-f]{4,64}$")


class SessionStore:
    """Single source of truth for one coding optimization session's disk layout and invariants."""

    def __init__(
        self,
        sessions_root: str | Path,
        session_id: str,
        *,
        primary_metric: str = "judge_accept_rate",
        direction: str = "maximize",
        max_snapshot_bytes: int = 512 * 1024 * 1024,
        secrets: list[str] | tuple[str, ...] = (),
    ):
        if not isinstance(session_id, str) or not _SESSION_ID.fullmatch(session_id):
            raise BoundaryError("invalid session ID")
        self.session_id = session_id
        self.primary_metric = primary_metric
        self.direction = direction
        self.max_snapshot_bytes = max_snapshot_bytes
        self.sessions_root = private_directory(Path(sessions_root))
        self.root = private_directory(self.sessions_root / session_id)
        self.benchmark_dir = private_directory(self.root / "benchmark")
        self.snapshots_dir = private_directory(self.root / "snapshots")
        self.records_dir = private_directory(self.root / "records")
        self.evaluations = private_directory(self.records_dir / "evaluations")
        self.replications = private_directory(self.records_dir / "replications")
        self.deliveries = private_directory(self.records_dir / "deliveries")
        self.index_dir = private_directory(self.root / "index")
        self.journal = Journal(self.root / "journal.jsonl", secrets)
        self.global_ledger = Journal(self.sessions_root / "experiments.jsonl", secrets)
        self._ensure_index_initialized()

    def lock(self, message: str = "session is already running"):
        return exclusive_lock(self.root / "session.lock", message)

    @property
    def is_sealed(self) -> bool:
        sealed = self.root / "sealed.json"
        if sealed.is_symlink():
            raise BoundaryError("sealed marker cannot be a symlink")
        return sealed.exists()

    def ensure_unsealed(self) -> None:
        if self.is_sealed:
            raise BoundaryError("holdout has been opened; this optimization session is permanently sealed")

    def seal(self, snapshot_ids: list[str] | tuple[str, ...]) -> None:
        ids = [require_sha256(item, "snapshot ID") for item in snapshot_ids]
        sealed = self.root / "sealed.json"
        if sealed.is_symlink():
            raise BoundaryError("sealed marker cannot be a symlink")
        if not sealed.exists():
            write_immutable_json(sealed, {"snapshot_ids": ids})

    def history_backend(self) -> ReadOnlyFilesystemBackend:
        self._sync_cross_session_index()
        return ReadOnlyFilesystemBackend(self.index_dir)

    def _ensure_index_initialized(self) -> None:
        if not (self.index_dir / "history.json").exists():
            write_atomic_json(self.index_dir / "history.json", [])
        if not (self.index_dir / "frontier.json").exists():
            write_atomic_json(
                self.index_dir / "frontier.json",
                {
                    "primary_metric": self.primary_metric,
                    "direction": self.direction,
                    "candidate_count": 0,
                    "baseline": None,
                    "global_best_single": None,
                    "global_best_replicated": None,
                    "calibration": None,
                    "per_group_leaders": {},
                    "per_case_leaders": {},
                },
            )

    def _sync_cross_session_index(self) -> None:
        """Expose sanitized cross-session development summaries inside /history/cross_session.json."""
        entries: list[dict[str, Any]] = []
        if self.global_ledger.path.is_symlink():
            raise BoundaryError("global experiment ledger cannot be a symlink")
        if self.global_ledger.path.exists():
            for line in self.global_ledger.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                entries.append(
                    {
                        "event": row.get("event"),
                        "session_id": row.get("session_id"),
                        "snapshot_digest": row.get("snapshot_digest"),
                        "verdict": row.get("verdict"),
                        "candidate": row.get("candidate"),
                        "mean": row.get("mean"),
                        "standard_deviation": row.get("standard_deviation"),
                        "note": row.get("note"),
                    }
                )
        write_atomic_json(self.index_dir / "cross_session.json", {"records": entries})

    def freeze_benchmark(
        self,
        *,
        corpus_snapshot: str | Path | None,
        benchmark_manifest: str | Path | None,
        development_dataset: str | Path,
        holdout_dataset: str | Path,
        gate_dataset: str | Path | None = None,
        task: Any = None,
    ) -> FrozenBenchmark:
        source = FrozenBenchmark.load(
            corpus_snapshot=corpus_snapshot,
            benchmark_manifest=benchmark_manifest,
            development_dataset=development_dataset,
            holdout_dataset=holdout_dataset,
            gate_dataset=gate_dataset,
            task=task,
        )
        return source.freeze_into(
            self.benchmark_dir,
            development_source=development_dataset,
            holdout_source=holdout_dataset,
            gate_source=gate_dataset,
            task=task,
        )

    def freeze_baseline(
        self,
        *,
        seed_path: Path | None = None,
        repository: Path | None = None,
        baseline_ref: str = "HEAD",
        configuration_digest: str,
        benchmark_manifest_digest: str,
    ) -> bytes:
        require_sha256(configuration_digest, "configuration digest")
        require_sha256(benchmark_manifest_digest, "benchmark manifest digest")
        meta_file = self.root / "meta.json"
        baseline_file = self.root / "baseline.tar"
        if meta_file.exists():
            stored = read_regular_json(meta_file, "session metadata")
            data = read_regular_bytes(baseline_file, "baseline snapshot")
            if (
                stored.get("configuration_digest") != configuration_digest
                or stored.get("baseline_digest") != digest(data)
                or stored.get("benchmark_manifest_digest") != benchmark_manifest_digest
            ):
                raise BoundaryError("session configuration or baseline changed; create a new session")
            return data
        if seed_path is not None:
            revision, data = directory_snapshot(seed_path, self.max_snapshot_bytes)
        elif repository is not None:
            revision, data = git_snapshot(repository.expanduser(), baseline_ref)
        else:
            raise BoundaryError("either seed_path or repository must be configured for Target initialization")
        baseline_id = digest(data)
        write_new(baseline_file, data)
        self.save_snapshot(data)
        baseline_repo = private_directory(self.index_dir / "baseline") / "repo"
        if not baseline_repo.exists():
            baseline_repo.mkdir(mode=0o700, exist_ok=True)
            extract_snapshot(data, baseline_repo, self.max_snapshot_bytes)
        write_immutable_json(
            meta_file,
            {
                "session_id": self.session_id,
                "revision": revision,
                "baseline_digest": baseline_id,
                "configuration_digest": configuration_digest,
                "benchmark_manifest_digest": benchmark_manifest_digest,
            },
        )
        return data

    def record_baseline_report(self, report: dict[str, Any]) -> None:
        """Publish sanitized baseline metrics and failure-stage overview under /history/baseline/ and frontier.json."""
        baseline_dir = private_directory(self.index_dir / "baseline")
        cases = sanitize_report_cases(report, {})
        stages: dict[str, int] = {}
        passed_ids: list[str] = []
        failed_ids: list[str] = []
        for item in cases:
            cid = str(item.get("case_id") or "")
            stage = str(item.get("failure_stage") or (item.get("trusted") or {}).get("failure_stage") or "unknown")
            stages[stage] = stages.get(stage, 0) + 1
            if item.get("accepted") and not item.get("fault"):
                passed_ids.append(cid)
            elif cid:
                failed_ids.append(cid)
        overview = {
            "snapshot_digest": report.get("snapshot_digest"),
            "metrics": report.get("metrics"),
            "failure_stages": dict(sorted(stages.items())),
            "passed_case_ids": sorted(passed_ids),
            "failed_case_ids": sorted(failed_ids),
            "paths": {
                "summary": "/history/baseline/summary.json",
                "diagnostics": "/history/baseline/diagnostics.json",
                "repo": "/history/baseline/repo",
            },
        }
        write_atomic_json(baseline_dir / "summary.json", overview)
        write_atomic_json(
            baseline_dir / "diagnostics.json",
            {
                "snapshot_digest": report.get("snapshot_digest"),
                "cases": cases,
            },
        )
        self.refresh_index()

    def save_snapshot(self, snapshot: bytes) -> str:
        if len(snapshot) > self.max_snapshot_bytes:
            raise BoundaryError("candidate snapshot exceeds the client resource ceiling")
        identity = digest(snapshot)
        path = self.snapshots_dir / f"{identity}.tar"
        if path.is_symlink():
            raise BoundaryError("candidate snapshot cannot be a symlink")
        if path.exists():
            if digest(read_regular_bytes(path, "candidate snapshot")) != identity:
                raise BoundaryError("saved candidate snapshot identity mismatch")
        else:
            write_new(path, snapshot)
        return identity

    def load_snapshot(self, snapshot_id: str) -> bytes:
        require_sha256(snapshot_id, "snapshot ID")
        path = self.snapshots_dir / f"{snapshot_id}.tar"
        if not path.exists():
            raise BoundaryError("selected snapshot is unavailable")
        data = read_regular_bytes(path, "candidate snapshot")
        if digest(data) != snapshot_id:
            raise BoundaryError("selected snapshot hash mismatch")
        return data

    def resolve_snapshot(self, identifier: str) -> tuple[str, bytes]:
        """Resolve 'baseline', full 64-char SHA-256, or unique short hex prefix (>=4 chars)."""
        cleaned = identifier.strip() if isinstance(identifier, str) else ""
        if cleaned == "baseline":
            baseline_file = self.root / "baseline.tar"
            if not baseline_file.exists():
                raise BoundaryError("baseline snapshot is unavailable")
            data = read_regular_bytes(baseline_file, "baseline snapshot")
            return digest(data), data
        if not _SHORT_HEX.fullmatch(cleaned):
            raise BoundaryError("snapshot ID must be 'baseline' or a lowercase hex SHA-256 / short prefix")
        if len(cleaned) == 64:
            return cleaned, self.load_snapshot(cleaned)
        matches = sorted(path.stem for path in self.snapshots_dir.glob(f"{cleaned}*.tar") if not path.is_symlink())
        if not matches:
            raise BoundaryError("selected snapshot is unavailable")
        if len(matches) > 1:
            raise BoundaryError("short snapshot prefix is ambiguous; supply more hex characters")
        return matches[0], self.load_snapshot(matches[0])

    @staticmethod
    def _context(payload: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(
            payload.get(name) for name in ("baseline_digest", "dataset_digest", "corpus_digest", "evaluation_context")
        )

    def _load_records(self, directory: Path, label: str) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for path in sorted(directory.glob("*.json")):
            record = read_regular_json(path, label)
            require_sha256(record.get("snapshot_digest"), "candidate snapshot identity")
            records.append(record)
        return records

    def _verify_context_consistency(self, candidate_context: tuple[Any, ...], error_msg: str) -> None:
        for directory, label in (
            (self.evaluations, "development lineage"),
            (self.replications, "replication records"),
        ):
            for record in self._load_records(directory, label):
                if self._context(record) != candidate_context:
                    raise BoundaryError(error_msg)

    def latest_calibration(self) -> tuple[float, frozenset[str]]:
        """Return latest calibrated (noise_band, stable_pass_ids) from completed replications."""
        replications = [
            rep
            for rep in self._load_records(self.replications, "replication records")
            if rep.get("complete") is True and rep.get("failed_count") == 0
        ]
        if not replications:
            return 0.0, frozenset()
        latest = max(
            replications,
            key=lambda item: (str(item.get("created_at") or ""), str(item.get("replication_id") or "")),
        )
        noise_band = float(latest.get("noise_band") or 0.0)
        stable_ids = frozenset(latest.get("stable_pass_ids") or ())
        return noise_band, stable_ids

    def record_evaluation(
        self,
        experiment_id: str,
        comparison: dict[str, Any],
        *,
        report: dict[str, Any] | None = None,
        snapshot_bytes: bytes | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        if not isinstance(experiment_id, str) or not _EXPERIMENT_ID.fullmatch(experiment_id):
            raise BoundaryError("invalid development experiment identity")
        snapshot_id = require_sha256(comparison.get("snapshot_digest"), "candidate snapshot identity")
        context = self._context(comparison)
        self._verify_context_consistency(context, "development lineage evaluation context changed; start a new session")
        record = {"experiment_id": experiment_id, "note": note, **comparison}
        write_immutable_json(self.evaluations / f"{experiment_id}.json", record)

        if snapshot_bytes is None and (self.snapshots_dir / f"{snapshot_id}.tar").is_file():
            snapshot_bytes = self.load_snapshot(snapshot_id)
        paths = materialize_candidate_view(
            self.index_dir,
            snapshot_digest=snapshot_id,
            snapshot_bytes=snapshot_bytes,
            max_snapshot_bytes=self.max_snapshot_bytes,
            summary={
                "snapshot_digest": snapshot_id,
                "short_id": snapshot_id[:12],
                "experiment_id": experiment_id,
                "note": note,
                "verdict": comparison.get("verdict"),
                "baseline": comparison.get("baseline"),
                "candidate": comparison.get("candidate"),
                "case_outcomes": comparison.get("case_outcomes"),
                "noise_band": comparison.get("noise_band", 0.0),
            },
            diagnostics_cases=sanitize_report_cases(report, comparison),
        )
        self.refresh_index()
        self.journal.append("development.evaluated", experiment_id=experiment_id, snapshot_digest=snapshot_id)
        self.global_ledger.append(
            "development.evaluated",
            session_id=self.session_id,
            experiment_id=experiment_id,
            note=note,
            snapshot_digest=snapshot_id,
            verdict=comparison.get("verdict"),
            candidate=comparison.get("candidate"),
        )
        self._sync_cross_session_index()
        return paths

    def record_replication(
        self,
        replication: dict[str, Any],
        *,
        snapshot_bytes: bytes | None = None,
    ) -> None:
        snapshot_id = require_sha256(replication.get("snapshot_digest"), "candidate snapshot identity")
        require_sha256(replication.get("baseline_digest"), "baseline snapshot identity")
        require_sha256(replication.get("corpus_digest"), "corpus identity")
        if not isinstance(replication.get("dataset_digest"), str) or not replication["dataset_digest"]:
            raise BoundaryError("invalid replication dataset identity")
        if not isinstance(replication.get("evaluation_context"), dict) or not replication["evaluation_context"]:
            raise BoundaryError("invalid replication evaluation context")
        if type(replication.get("replication_count")) is not int or replication["replication_count"] < 1:
            raise BoundaryError("invalid replication count")
        rep_id = replication.get("replication_id")
        if not isinstance(rep_id, str) or not _HEX32.fullmatch(rep_id):
            raise BoundaryError("invalid replication identity")
        context = self._context(replication)
        self._verify_context_consistency(context, "replication evaluation context changed; start a new session")
        write_immutable_json(self.replications / f"{snapshot_id}-{rep_id}.json", replication)
        if snapshot_bytes is not None and not (self.snapshots_dir / f"{snapshot_id}.tar").exists():
            self.save_snapshot(snapshot_bytes)
        self.refresh_index()
        self.journal.append(
            "development.replicated",
            replication_id=rep_id,
            snapshot_digest=snapshot_id,
            complete=replication.get("complete"),
        )
        self.global_ledger.append(
            "development.replicated",
            session_id=self.session_id,
            replication_id=rep_id,
            snapshot_digest=snapshot_id,
            complete=replication.get("complete"),
            mean=replication.get("mean"),
            standard_deviation=replication.get("standard_deviation"),
            verdict=replication.get("verdict"),
        )
        self._sync_cross_session_index()

    def refresh_index(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        evals = self._load_records(self.evaluations, "development lineage")
        reps = self._load_records(self.replications, "replication records")
        baseline_summary_path = self.index_dir / "baseline/summary.json"
        baseline_overview = (
            read_regular_json(baseline_summary_path, "baseline summary") if baseline_summary_path.is_file() else None
        )
        history_entries, frontier = build_frontier(
            evals,
            reps,
            primary_metric=self.primary_metric,
            direction=self.direction,
            baseline_overview=baseline_overview,
        )
        write_atomic_json(self.index_dir / "history.json", history_entries)
        write_atomic_json(self.index_dir / "frontier.json", frontier)
        return history_entries, frontier

    def checkpoint_delivered(self, checkpoint_id: str) -> bool:
        for path in self.deliveries.glob("*.json"):
            manifest = read_regular_json(path, "delivery manifests")
            if manifest.get("checkpoint_id") == checkpoint_id:
                return True
        return False

    def delivery(
        self,
        run_id: str,
        snapshot_digest: str,
        *,
        baseline_digest: str,
        checkpoint_id: str | None = None,
    ) -> dict[str, Any]:
        require_sha256(snapshot_digest, "candidate snapshot identity")
        require_sha256(baseline_digest, "baseline snapshot identity")
        if not isinstance(run_id, str) or not _HEX32.fullmatch(run_id):
            raise BoundaryError("invalid delivery identity")
        records = self._load_records(self.evaluations, "development lineage")
        matched = [item for item in records if item["snapshot_digest"] == snapshot_digest]
        eligible = []
        for item in records:
            value = (item.get("candidate") or {}).get(self.primary_metric)
            if (
                item.get("verdict") == "eligible_for_host_review"
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ):
                eligible.append(item)
        best = None
        if eligible:
            select = max if self.direction == "maximize" else min
            winner = select(eligible, key=lambda item: item["candidate"][self.primary_metric])
            best = {
                "snapshot_digest": winner["snapshot_digest"],
                "experiment_id": winner["experiment_id"],
                "primary_metric": self.primary_metric,
                "value": winner["candidate"][self.primary_metric],
                "scope": "session_development_only",
                "selection_policy": "eligible_for_host_review_only",
                "replication_required": True,
            }
        expected_dataset = next((item.get("dataset_digest") for item in matched), None)
        expected_context = self._context(matched[0]) if matched else None
        replication_summaries = []
        matching_replications = []
        for path in sorted(self.replications.glob(f"{snapshot_digest}-*.json")):
            rep = read_regular_json(path, "replication records")
            replication_summaries.append(
                {
                    "replication_id": rep.get("replication_id"),
                    "complete": rep.get("complete") is True,
                    "replication_count": rep.get("replication_count"),
                    "failed_count": rep.get("failed_count"),
                    "mean": rep.get("mean"),
                    "standard_deviation": rep.get("standard_deviation"),
                    "verdict": rep.get("verdict"),
                }
            )
            context_matches = expected_context is None or self._context(rep) == expected_context
            if (
                rep.get("baseline_digest") == baseline_digest
                and (expected_dataset is None or rep.get("dataset_digest") == expected_dataset)
                and context_matches
                and rep.get("complete") is True
                and rep.get("failed_count") == 0
            ):
                matching_replications.append(rep)
        validated = None
        if matching_replications:
            chosen = max(
                matching_replications,
                key=lambda item: (str(item.get("created_at") or ""), str(item.get("replication_id") or "")),
            )
            validated = {
                "snapshot_digest": snapshot_digest,
                "mean": chosen.get("mean"),
                "standard_deviation": chosen.get("standard_deviation"),
                "replication_count": chosen.get("replication_count"),
                "replication_id": chosen.get("replication_id"),
                "scores": chosen.get("scores"),
                "verdict": chosen.get("verdict"),
                "noise_band": chosen.get("noise_band"),
                "stable_pass_regressions": chosen.get("stable_pass_regressions"),
                "classification_counts": chosen.get("classification_counts"),
                "fluctuation_count": chosen.get("fluctuation_count"),
                "baseline_aa": chosen.get("baseline_aa"),
            }
        manifest = {
            "run_id": run_id,
            "checkpoint_id": checkpoint_id,
            "baseline_digest": baseline_digest,
            "final_snapshot_digest": snapshot_digest,
            "evaluation_status": "evaluated" if matched else "not_evaluated",
            "development_evaluations": [
                {"experiment_id": item["experiment_id"], "verdict": item["verdict"]} for item in matched
            ],
            "historical_best_candidate": best,
            "historical_best_policy": "best_observed_search_score; independent replication required",
            "final_validation_basis": (
                "independent_development_replication"
                if validated is not None
                else "development_single_run_observations_only"
                if matched
                else "not_evaluated"
            ),
            "replication_history": replication_summaries,
            "validated_replication": validated,
            "release_status": "not_released",
        }
        write_immutable_json(self.deliveries / f"{run_id}.json", manifest)
        return manifest
