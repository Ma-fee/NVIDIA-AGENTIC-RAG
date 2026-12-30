# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage a dedicated offline retrieval corpus. Stop all index writers before invoking this tool."""

import argparse
import json
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

from robotics_meta_harness.common.corpus import corpus_identity
from robotics_meta_harness.common.corpus import corpus_path


def stage(
    source: Path,
    destination: Path,
    *,
    include_vectors: bool = False,
    wheels: Path | None = None,
    objects: Path | None = None,
    documents: Path | None = None,
) -> str:
    source = source.expanduser().absolute()
    destination = destination.expanduser().absolute()
    if any(path.is_symlink() for path in (source, destination, *source.parents, *destination.parents)) or any(
        ".." in path.parts for path in (source, destination)
    ):
        raise ValueError("source and destination paths must not contain symlinks or parent traversals")
    catalog = source / "catalog.sqlite3"
    if catalog.is_symlink() or not catalog.is_file():
        raise ValueError("source index is missing a regular catalog.sqlite3")
    if destination == source or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("source and destination must not overlap")
    # Exclusive creation: failed stages remain available for operator inspection, never overwritten.
    destination.mkdir(mode=0o700, parents=False, exist_ok=False)
    with closing(sqlite3.connect(catalog.as_uri() + "?mode=ro", uri=True)) as origin:
        with closing(sqlite3.connect(destination / "catalog.sqlite3")) as copy, copy:
            origin.backup(copy)
    with closing(sqlite3.connect(destination / "catalog.sqlite3")) as copy, copy:
        copy.execute("PRAGMA journal_mode=DELETE")
    if documents is not None:
        metadata_path = documents.expanduser().absolute()
        if any(item.is_symlink() for item in (metadata_path, *metadata_path.parents)) or not metadata_path.is_file():
            raise ValueError("document metadata must be a regular file without symlink paths")
        if metadata_path.stat().st_size > 10 * 1024 * 1024:
            raise ValueError("document metadata is too large")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if isinstance(metadata, list):
            # The library's document_index.json uses the PDF hash, not the publisher's document code.
            # Never copy download URLs, local paths or other unreviewed fields into the sandbox.
            projected = {}
            for row in metadata:
                if not isinstance(row, dict) or not isinstance(row.get("sha256"), str) or row["sha256"] in projected:
                    raise ValueError("document index requires unique PDF hashes")
                projected[row["sha256"]] = {
                    key: row[key] for key in ("title", "category", "language", "pages") if key in row
                }
            metadata = projected
        if not isinstance(metadata, dict):
            raise ValueError("document metadata must map document IDs to metadata objects")
        with closing(sqlite3.connect((destination / "catalog.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
            ready = {row[0] for row in db.execute("SELECT document_id FROM index_status WHERE status='ready'")}
        fields = {"title", "category", "language", "pages", "source_filename"}
        for document_id, values in metadata.items():
            if document_id not in ready or not isinstance(values, dict) or not values.keys() <= fields:
                raise ValueError("document metadata contains an unknown document or field")
            for key, value in values.items():
                if key == "pages":
                    valid = value is None or type(value) is int and value > 0
                else:
                    valid = value is None and key == "language" or isinstance(value, str) and 0 < len(value) <= 4096
                if not valid:
                    raise ValueError("document metadata contains an invalid value")
        (destination / "documents.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    if include_vectors:
        vectors = source / "chroma"
        if not vectors.is_dir() or vectors.is_symlink() or not (vectors / "chroma.sqlite3").is_file():
            raise ValueError("source Chroma directory must contain a Chroma database without symlinks")
        for item in vectors.rglob("*"):
            if item.is_symlink() or item.is_mount() or not (item.is_file() or item.is_dir()):
                raise ValueError("source Chroma contains an unsupported file")
        shutil.copytree(vectors, destination / "chroma", symlinks=False)
    if wheels is not None:
        wheel_root = wheels.expanduser().absolute()
        if any(item.is_symlink() for item in (wheel_root, *wheel_root.parents)) or not wheel_root.is_dir():
            raise ValueError("wheel input directory is missing or contains symlinks")
        package = destination / "wheels"
        package.mkdir()
        for wheel in sorted(wheel_root.iterdir()):
            if wheel.is_symlink() or not wheel.is_file() or wheel.suffix != ".whl":
                raise ValueError("wheel input must contain only regular .whl files")
            shutil.copyfile(wheel, package / wheel.name)
    if objects is not None:
        object_root = objects.expanduser().absolute()
        if any(item.is_symlink() for item in (object_root, *object_root.parents)) or not object_root.is_dir():
            raise ValueError("image object input directory is missing or contains symlinks")
        if destination.is_relative_to(object_root.resolve()):
            raise ValueError("image object input and destination must not overlap")
        package = destination / "objects"
        for item in object_root.rglob("*"):
            if item.is_symlink() or item.is_mount() or not (item.is_file() or item.is_dir()):
                raise ValueError("image object input contains an unsupported file")
            if item.is_file() and item.suffix.casefold() not in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}:
                raise ValueError("only reviewed raster image files can enter the corpus snapshot")
        shutil.copytree(object_root, package, symlinks=False)
    # Worker UIDs differ from the host. Only the dedicated, non-secret corpus is readable.
    for item in destination.rglob("*"):
        os.chmod(item, 0o555 if item.is_dir() else 0o444)
    identity = corpus_identity(corpus_path(str(destination)))
    os.chmod(destination, 0o555)
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-vectors", action="store_true")
    parser.add_argument("--wheels", type=Path)
    parser.add_argument("--objects", type=Path)
    parser.add_argument("--documents", type=Path, help="Reviewed metadata mapping or library document_index.json")
    args = parser.parse_args()
    print(
        stage(
            args.index,
            args.output,
            include_vectors=args.include_vectors,
            wheels=args.wheels,
            objects=args.objects,
            documents=args.documents,
        )
    )


if __name__ == "__main__":
    main()
