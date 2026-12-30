# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layer 2: Single-pass frozen benchmark and corpus loader with 2-split and optional 3-split support."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from robotics_meta_harness.common.corpus import corpus_identity
from robotics_meta_harness.common.corpus import corpus_path
from robotics_meta_harness.common.fs import BoundaryError
from robotics_meta_harness.common.fs import digest
from robotics_meta_harness.common.fs import read_regular_bytes
from robotics_meta_harness.common.fs import write_or_verify_immutable

from .cases import Case
from .cases import check_disjoint
from .cases import load_cases
from .manifest import validate_published_benchmark


@dataclass(frozen=True)
class FrozenBenchmark:
    """Immutable, verified view of the corpus and dataset splits for one optimization session."""

    corpus: Path
    corpus_digest: str
    manifest_path: Path
    manifest_digest: str
    development: tuple[Case, ...]
    development_digest: str
    holdout: tuple[Case, ...]
    holdout_digest: str
    gate: tuple[Case, ...] | None = None
    gate_digest: str | None = None
    approved_records: dict[str, str] | None = None

    @classmethod
    def load(
        cls,
        *,
        corpus_snapshot: str | Path | None,
        benchmark_manifest: str | Path | None,
        development_dataset: str | Path,
        holdout_dataset: str | Path,
        gate_dataset: str | Path | None = None,
        task: Any = None,
    ) -> "FrozenBenchmark":
        if not corpus_snapshot:
            raise BoundaryError("formal evaluation requires an immutable corpus snapshot")
        if not benchmark_manifest:
            raise BoundaryError("formal evaluation requires a published benchmark manifest")
        corpus = corpus_path(str(corpus_snapshot))
        actual_corpus_digest = corpus_identity(corpus)
        manifest_file = Path(benchmark_manifest).expanduser().absolute()
        manifest_raw = read_regular_bytes(manifest_file, "benchmark manifest")
        published = validate_published_benchmark(manifest_file, corpus=corpus)
        if digest(manifest_raw) != published["manifest_digest"]:
            raise BoundaryError("benchmark manifest changed during validation")

        loader = task.load_cases if task is not None else load_cases
        disjoint_checker = task.check_disjoint if task is not None else check_disjoint

        dev_cases, dev_hash = loader(str(development_dataset))
        holdout_cases, holdout_hash = loader(str(holdout_dataset))
        split_digests = published["split_digests"]
        if split_digests["development"] != dev_hash:
            raise BoundaryError("development dataset does not match published benchmark")
        if split_digests["holdout"] != holdout_hash:
            raise BoundaryError("holdout dataset does not match published benchmark")

        gate_cases: list[Case] | None = None
        gate_hash: str | None = None
        if gate_dataset is not None or "gate" in split_digests:
            if gate_dataset is None or "gate" not in split_digests:
                raise BoundaryError("gate dataset must be declared in both configuration and benchmark manifest")
            gate_cases, gate_hash = loader(str(gate_dataset))
            if split_digests["gate"] != gate_hash:
                raise BoundaryError("gate dataset does not match published benchmark")
            disjoint_checker(dev_cases, gate_cases)
            disjoint_checker(gate_cases, holdout_cases)
        disjoint_checker(dev_cases, holdout_cases)

        return cls(
            corpus=corpus,
            corpus_digest=actual_corpus_digest,
            manifest_path=manifest_file,
            manifest_digest=published["manifest_digest"],
            development=tuple(dev_cases),
            development_digest=dev_hash,
            holdout=tuple(holdout_cases),
            holdout_digest=holdout_hash,
            gate=tuple(gate_cases) if gate_cases is not None else None,
            gate_digest=gate_hash,
            approved_records=dict(published["approved_records"]),
        )

    def freeze_into(
        self,
        directory: Path,
        *,
        development_source: str | Path,
        holdout_source: str | Path,
        gate_source: str | Path | None = None,
        task: Any = None,
    ) -> "FrozenBenchmark":
        """Persist immutable copies into a private session store and re-verify from disk."""
        manifest_dest = directory / "manifest.json"
        write_or_verify_immutable(
            manifest_dest, read_regular_bytes(self.manifest_path, "benchmark manifest"), "benchmark manifest"
        )
        dev_dest = directory / "development.json"
        write_or_verify_immutable(
            dev_dest,
            read_regular_bytes(Path(development_source).expanduser(), "evaluation dataset"),
            "evaluation dataset",
        )
        holdout_dest = directory / "holdout.json"
        write_or_verify_immutable(
            holdout_dest,
            read_regular_bytes(Path(holdout_source).expanduser(), "evaluation dataset"),
            "evaluation dataset",
        )
        gate_dest: Path | None = None
        if gate_source is not None:
            gate_dest = directory / "gate.json"
            write_or_verify_immutable(
                gate_dest,
                read_regular_bytes(Path(gate_source).expanduser(), "evaluation dataset"),
                "evaluation dataset",
            )
        return self.load(
            corpus_snapshot=self.corpus,
            benchmark_manifest=manifest_dest,
            development_dataset=dev_dest,
            holdout_dataset=holdout_dest,
            gate_dataset=gate_dest,
            task=task,
        )

    def cases_for(self, split: str) -> tuple[tuple[Case, ...], str]:
        if split == "development":
            return self.development, self.development_digest
        if split == "holdout":
            return self.holdout, self.holdout_digest
        if split == "gate" and self.gate is not None and self.gate_digest is not None:
            return self.gate, self.gate_digest
        raise BoundaryError(f"benchmark split {split!r} is not configured")
