# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-owned immutable development lineage; final code never inherits another version's score."""

import json
import math
import re
from pathlib import Path
from typing import Any

from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.common.storage import private_directory
from robotics_meta_harness.common.storage import write_new


class CandidateLineage:
    def __init__(self, root: Path, *, primary_metric: str, direction: str):
        self.root = private_directory(root / "lineage")
        self.evaluations = private_directory(self.root / "development")
        self.replications = private_directory(self.root / "replications")
        self.deliveries = private_directory(self.root / "deliveries")
        self.primary_metric = primary_metric
        self.direction = direction

    def record(self, experiment_id: str, comparison: dict[str, Any]) -> None:
        if not re.fullmatch(r"development-[0-9a-f]{32}", experiment_id):
            raise BoundaryError("invalid development experiment identity")
        self._validate_digest(comparison["snapshot_digest"])
        context = self._context(comparison)
        for path in self.evaluations.glob("*.json"):
            if path.is_symlink() or not path.is_file():
                raise BoundaryError("development lineage must be regular files")
            if self._context(json.loads(path.read_bytes())) != context:
                raise BoundaryError("development lineage evaluation context changed; start a new session")
        write_new(
            self.evaluations / f"{experiment_id}.json",
            json.dumps({"experiment_id": experiment_id, **comparison}, indent=2).encode(),
        )

    @staticmethod
    def _context(comparison: dict[str, Any]) -> tuple:
        return tuple(
            comparison.get(name)
            for name in ("baseline_digest", "dataset_digest", "corpus_digest", "evaluation_context")
        )

    @staticmethod
    def _validate_digest(value: str) -> None:
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise BoundaryError("invalid candidate snapshot identity")

    def checkpoint_delivered(self, checkpoint_id: str) -> bool:
        for path in self.deliveries.glob("*.json"):
            if path.is_symlink() or not path.is_file():
                raise BoundaryError("delivery manifests must be regular files")
            if json.loads(path.read_bytes()).get("checkpoint_id") == checkpoint_id:
                return True
        return False

    @staticmethod
    def _replication_context(replication: dict[str, Any]) -> tuple:
        return tuple(
            replication.get(name)
            for name in ("baseline_digest", "dataset_digest", "corpus_digest", "evaluation_context")
        )

    def record_replication(self, replication: dict[str, Any]) -> None:
        self._validate_digest(replication.get("snapshot_digest"))
        self._validate_digest(replication.get("baseline_digest"))
        self._validate_digest(replication.get("corpus_digest"))
        if not isinstance(replication.get("dataset_digest"), str) or not replication["dataset_digest"]:
            raise BoundaryError("invalid replication dataset identity")
        if not isinstance(replication.get("evaluation_context"), dict) or not replication["evaluation_context"]:
            raise BoundaryError("invalid replication evaluation context")
        if type(replication.get("replication_count")) is not int or replication["replication_count"] < 1:
            raise BoundaryError("invalid replication count")
        context = self._replication_context(replication)
        for path in sorted(self.evaluations.glob("*.json")):
            if path.is_symlink() or not path.is_file():
                raise BoundaryError("development lineage must be regular files")
            if self._context(json.loads(path.read_bytes())) != context:
                raise BoundaryError("replication context changed; start a new session")
        for path in sorted(self.replications.glob("*.json")):
            if path.is_symlink() or not path.is_file():
                raise BoundaryError("replication records must be regular files")
            if self._replication_context(json.loads(path.read_bytes())) != context:
                raise BoundaryError("replication evaluation context changed; start a new session")
        identity = replication.get("replication_id")
        if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{32}", identity):
            raise BoundaryError("invalid replication identity")
        path = self.replications / f"{replication['snapshot_digest']}-{identity}.json"
        write_new(path, json.dumps(replication, indent=2).encode())

    def delivery(
        self, run_id: str, snapshot_digest: str, *, baseline_digest: str, checkpoint_id: str | None = None
    ) -> dict[str, Any]:
        self._validate_digest(snapshot_digest)
        self._validate_digest(baseline_digest)
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise BoundaryError("invalid delivery identity")
        records = []
        for path in sorted(self.evaluations.glob("*.json")):
            if path.is_symlink() or not path.is_file():
                raise BoundaryError("development lineage must be regular files")
            record = json.loads(path.read_bytes())
            self._validate_digest(record["snapshot_digest"])
            records.append(record)
        matched = [item for item in records if item["snapshot_digest"] == snapshot_digest]
        eligible = []
        for item in records:
            value = item["candidate"].get(self.primary_metric)
            if (
                item["verdict"] == "eligible_for_host_review"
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
        for path in sorted(self.replications.glob(f"{snapshot_digest}-*.json")):
            if path.is_symlink() or not path.is_file():
                raise BoundaryError("replication records must be regular files")
            candidate_replication = json.loads(path.read_bytes())
            replication_summaries.append(
                {
                    "replication_id": candidate_replication.get("replication_id"),
                    "complete": candidate_replication.get("complete") is True,
                    "replication_count": candidate_replication.get("replication_count"),
                    "failed_count": candidate_replication.get("failed_count"),
                    "mean": candidate_replication.get("mean"),
                    "standard_deviation": candidate_replication.get("standard_deviation"),
                }
            )
        matching_replications = []
        for path in sorted(self.replications.glob(f"{snapshot_digest}-*.json")):
            if path.is_symlink() or not path.is_file():
                raise BoundaryError("replication records must be regular files")
            candidate_replication = json.loads(path.read_bytes())
            context_matches = (
                expected_context is None or self._replication_context(candidate_replication) == expected_context
            )
            if (
                candidate_replication.get("baseline_digest") == baseline_digest
                and (expected_dataset is None or candidate_replication.get("dataset_digest") == expected_dataset)
                and context_matches
                and candidate_replication.get("complete") is True
                and candidate_replication.get("failed_count") == 0
            ):
                matching_replications.append(candidate_replication)
        validated = None
        if matching_replications:
            candidate_replication = max(
                matching_replications,
                key=lambda item: (str(item.get("created_at") or ""), str(item.get("replication_id") or "")),
            )
            validated = {
                "snapshot_digest": snapshot_digest,
                "mean": candidate_replication.get("mean"),
                "standard_deviation": candidate_replication.get("standard_deviation"),
                "replication_count": candidate_replication.get("replication_count"),
                "replication_id": candidate_replication.get("replication_id"),
                "scores": candidate_replication.get("scores"),
                "classification_counts": candidate_replication.get("classification_counts"),
                "fluctuation_count": candidate_replication.get("fluctuation_count"),
                "baseline_aa": candidate_replication.get("baseline_aa"),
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
        write_new(self.deliveries / f"{run_id}.json", json.dumps(manifest, indent=2).encode())
        return manifest
