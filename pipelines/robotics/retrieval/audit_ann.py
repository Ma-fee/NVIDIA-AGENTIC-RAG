# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay stored vectors against an offline copy of the robotics Chroma index."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

ZERO_DISTANCE = 1e-6
COLLECTIONS = ("robotics_text", "robotics_image")


def probe_collection(collection: Any, *, sample_size: int, seed: int, top_k: int, probes: list[str]) -> dict:
    ids = sorted(collection.get(include=[])["ids"])
    sample = random.Random(seed).sample(ids, min(sample_size, len(ids)))
    sample_set = set(sample)
    explicit = sorted(set(probes).intersection(ids) - sample_set)
    explicit_set = set(explicit)
    result: dict[str, Any] = {
        "total_vectors": len(ids),
        "sample_count": len(sample),
        "extra_probes": len(explicit),
        "self_hits": 0,
        "other_near_zero_hits": 0,
        "misses": [],
    }
    selected = sample + explicit
    for start in range(0, len(selected), 32):
        batch = selected[start : start + 32]
        reference = collection.get(ids=batch, include=["embeddings"])
        if set(reference["ids"]) != set(batch) or reference["embeddings"] is None:
            raise RuntimeError("A selected vector could not be read")
        hits = collection.query(
            query_embeddings=reference["embeddings"].tolist(), n_results=min(top_k, len(ids)), include=["distances"]
        )
        for item, neighbors, distances in zip(reference["ids"], hits["ids"], hits["distances"], strict=True):
            nearest = min(distances, default=None)
            if item in neighbors:
                result["self_hits"] += 1
            elif nearest is not None and nearest <= ZERO_DISTANCE:
                result["other_near_zero_hits"] += 1
            else:
                result["misses"].append(
                    {"item_id": item, "nearest_distance": nearest, "explicit_probe": item in explicit_set}
                )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index_dir", type=Path, help="Retrieval index root containing chroma/; stop writers first")
    parser.add_argument("--sample-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=874)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--probe-id", action="append", default=[], help="Also check this known item ID; repeatable")
    args = parser.parse_args()
    if args.sample_size < 1 or args.top_k < 1:
        parser.error("sample size and top-k must be positive")
    source = args.index_dir / "chroma"
    if not (source / "chroma.sqlite3").is_file():
        parser.error("missing chroma/chroma.sqlite3 in index directory")

    import chromadb
    from chromadb.config import Settings

    with tempfile.TemporaryDirectory(prefix="robotics-ann-") as directory:
        copy = shutil.copytree(source, Path(directory) / "chroma")
        client = chromadb.PersistentClient(path=str(copy), settings=Settings(anonymized_telemetry=False))
        collections = {name: client.get_collection(name) for name in COLLECTIONS}
        not_found = set(args.probe_id)
        for collection in collections.values():
            if not_found:
                not_found.difference_update(collection.get(ids=sorted(not_found), include=[])["ids"])
        if not_found:
            parser.error("at least one --probe-id was not found in either collection")
        report = {
            "seed": args.seed,
            "top_k": args.top_k,
            "collections": {
                name: probe_collection(
                    collection, sample_size=args.sample_size, seed=args.seed, top_k=args.top_k, probes=args.probe_id
                )
                for name, collection in collections.items()
            },
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
