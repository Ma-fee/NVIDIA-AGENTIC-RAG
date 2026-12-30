# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-approved, immutable benchmark publication."""

import argparse
import json
from pathlib import Path

from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.common.storage import digest
from robotics_meta_harness.common.storage import write_new
from robotics_meta_harness.evaluation.cases import Case
from robotics_meta_harness.evaluation.cases import check_disjoint
from robotics_meta_harness.evaluation.cases import normalize_question

from .corpus import Corpus
from .corpus import Draft
from .corpus import Review
from .corpus import encode
from .manifest import MANIFEST_FILENAME
from .manifest import MANIFEST_SCHEMA_VERSION
from .manifest import encode_manifest
from .manifest import split_digest


def publish(corpus: Corpus, bank: Path, plan: dict, output: Path) -> None:
    """Only the host selects record digests and their permanent split.

    The manifest records content digests and approval provenance; hashes are not signatures.
    """
    for path in (bank, output):
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise BoundaryError("symlink in publication path")
    if set(plan) != {"development", "holdout"}:
        raise BoundaryError("provide both splits")
    splits = {}
    membership = {}
    provenance = {}
    for split, selected in plan.items():
        if not isinstance(selected, list) or not selected:
            raise BoundaryError("each split requires an approved list of record hashes")
        cases = []
        groups = set()
        for entry in selected:
            if not isinstance(entry, str) or len(entry) != 64 or any(c not in "0123456789abcdef" for c in entry):
                raise BoundaryError("invalid record hash")
            path = bank / f"{entry}.json"
            if path.is_symlink() or not path.is_file():
                raise BoundaryError("missing regular reviewed record")
            raw = path.read_bytes()
            if digest(raw) != entry:
                raise BoundaryError("reviewed record changed")
            row = json.loads(raw)
            case = Case.model_validate(row["case"])
            draft = Draft(
                question=case.question,
                reference_answer=case.reference_answer,
                capability=case.group,
                family=row["family"],
                quotes=row["quotes"],
            )
            if corpus.record(draft, Review.model_validate(row["review"])) != row or case.case_id in provenance:
                raise BoundaryError("record mismatch or duplicate question")
            provenance[case.case_id] = entry
            cases.append(case)
            groups.add(("family", normalize_question(draft.family)))
            for source in row["evidence"].values():
                groups.update({("document", source["document_id"]), ("text", source["text_digest"])})
        membership[split] = groups
        splits[split] = sorted(cases, key=lambda case: case.case_id)
    check_disjoint(splits["development"], splits["holdout"])
    if membership["development"] & membership["holdout"]:
        raise BoundaryError("split leakage: shared family, document or evidence text")
    output.mkdir(mode=0o700, exist_ok=False)
    hashes = {}
    for split, cases in splits.items():
        data = encode([case.model_dump() for case in cases])
        write_new(output / f"{split}.json", data)
        hashes[split] = split_digest(data)
    write_new(
        output / MANIFEST_FILENAME,
        encode_manifest(
            {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "corpus_digest": corpus.identity,
                "split_digests": hashes,
                "approved_records": provenance,
            }
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Publish a host-reviewed, document-disjoint benchmark")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish(Corpus(args.corpus), args.bank, json.loads(args.approval.read_bytes()), args.output)
