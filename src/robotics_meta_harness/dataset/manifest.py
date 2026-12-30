# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-owned publication metadata and validation for immutable benchmarks."""

import json
import re
from pathlib import Path
from typing import Any

from robotics_meta_harness.common.corpus import corpus_identity
from robotics_meta_harness.common.corpus import corpus_path
from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.common.storage import digest

MANIFEST_FILENAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = 1
REQUIRED_SPLITS = ("development", "holdout")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def encode_manifest(manifest: dict[str, Any]) -> bytes:
    """Canonical bytes used by the publisher and by manifest digest verification."""
    return (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def split_digest(data: bytes) -> str:
    """Digest of the exact bytes published for one split."""
    return digest(data)


def _regular(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise BoundaryError(f"published benchmark is missing {label}")
    return path


def _valid_digest(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _split_case_ids(data: bytes) -> set[str]:
    try:
        payload = json.loads(data)
    except ValueError as exc:
        raise BoundaryError("published benchmark split is invalid") from exc
    rows = payload.get("cases") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise BoundaryError("published benchmark split is invalid")
    case_ids = set()
    for row in rows:
        case_id = row.get("case_id") if isinstance(row, dict) else None
        if not isinstance(case_id, str) or not case_id.strip() or case_id in case_ids:
            raise BoundaryError("published benchmark split is invalid")
        case_ids.add(case_id)
    return case_ids


def validate_published_benchmark(manifest_path: str | Path, *, corpus: Path) -> dict[str, Any]:
    """Validate manifest, split hashes, approval coverage, and the actual frozen corpus.

    ``approved_records`` is host publication provenance: every published case must map to a
    approved record digest. SHA-256 digests check content integrity only; they are not digital
    signatures and do not authenticate who approved or published a benchmark.
    """
    manifest_file = _regular(Path(manifest_path).expanduser().absolute(), MANIFEST_FILENAME)
    raw = manifest_file.read_bytes()
    try:
        manifest = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise BoundaryError("published benchmark manifest is invalid") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise BoundaryError("unsupported published benchmark manifest")
    digests = manifest.get("split_digests")
    if not isinstance(digests, dict) or set(digests) != set(REQUIRED_SPLITS):
        raise BoundaryError("published benchmark manifest must declare both splits")
    if not all(_valid_digest(value) for value in digests.values()):
        raise BoundaryError("published benchmark split digest is invalid")
    if not _valid_digest(manifest.get("corpus_digest")):
        raise BoundaryError("published benchmark manifest has an invalid corpus digest")
    approved = manifest.get("approved_records")
    if not isinstance(approved, dict) or not approved:
        raise BoundaryError("published benchmark manifest is missing approved records")
    if not all(
        isinstance(case_id, str) and case_id.strip() and _valid_digest(record_digest)
        for case_id, record_digest in approved.items()
    ):
        raise BoundaryError("published benchmark approval metadata is invalid")
    root = manifest_file.parent
    case_ids: set[str] = set()
    for split in REQUIRED_SPLITS:
        data = _regular(root / f"{split}.json", f"{split}.json").read_bytes()
        if split_digest(data) != digests[split]:
            raise BoundaryError(f"published benchmark {split} digest mismatch")
        case_ids.update(_split_case_ids(data))
    if set(approved) != case_ids:
        raise BoundaryError("published benchmark approval metadata does not match cases")
    actual_corpus = corpus_identity(corpus_path(str(corpus)))
    if actual_corpus != manifest["corpus_digest"]:
        raise BoundaryError("published benchmark corpus digest mismatch")
    return {**manifest, "manifest_digest": digest(raw)}
