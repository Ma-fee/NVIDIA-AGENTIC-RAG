# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Namespace-local source imports for editable workspace packages.

Run with python -I BEFORE candidate code. Installed editable finders reference host
checkout paths which are intentionally absent in the sandbox. Build package aliases
from candidate setuptools metadata instead of falling back to the original checkout.
No package build hooks are executed, and no host filesystem access is added.
"""

import tomllib
from pathlib import Path


def prepare_imports(repository: Path, destination: Path) -> None:
    # The worker exposes /workspace/repo as a symlink to /data/repo.
    # Resolve both the root and targets before enforcing containment.
    repository = repository.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    for group in ("sources", "frontends"):
        for project in (repository / group).glob("*/pyproject.toml"):
            data = tomllib.loads(project.read_text())
            mappings = data.get("tool", {}).get("setuptools", {}).get("package-dir", {})
            for package, relative in mappings.items():
                if not package:
                    continue  # Root src/ already has its own explicit PYTHONPATH entry.
                target = (project.parent / relative).resolve()
                # The namespace already protects the host; also avoid accidental aliasing to system code.
                if not target.is_relative_to(repository) or not target.is_dir():
                    continue
                alias = destination.joinpath(*package.split("."))
                alias.parent.mkdir(parents=True, exist_ok=True)
                if not alias.exists():
                    alias.symlink_to(target, target_is_directory=True)


if __name__ == "__main__":
    prepare_imports(Path("/workspace/repo"), Path("/tmp/candidate-imports"))
