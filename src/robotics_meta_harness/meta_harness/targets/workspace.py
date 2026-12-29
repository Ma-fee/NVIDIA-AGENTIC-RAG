# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only allowlisted source context for candidate planning."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

from pydantic import ConfigDict

from ..contracts import TargetAnchor
from ..contracts import WorkbenchError

REPO_ROOT = Path(__file__).resolve().parents[4]

# Operator-reviewed input allowlist, not a list of allowed solution mechanisms.
TARGET_SYMBOLS = {
    "src/robotics_meta_harness/target_agent/retrieval_qa/runner.py": ("RetrievalQARunner.run",),
    "src/robotics_meta_harness/target_agent/retrieval_qa/register.py": ("retrieval_qa_agent",),
    "src/robotics_meta_harness/harness/contracts.py": ("HarnessComponents",),
    "src/robotics_meta_harness/harness/assembly.py": ("build_agent_loop",),
    "src/robotics_meta_harness/target_agent/retrieval_qa/runtime.py": ("LangGraphRuntime", "DeepAgentsRuntime"),
    "src/robotics_meta_harness/target_agent/retrieval_qa/skills.py": ("load_builtin_skills",),
    "sources/robotics_knowledge_search/src/agent_tools.py": ("RoboticsChunkToolsClient.search",),
    "services/robotics_knowledge/application/retrieval/service.py": (
        "RetrievalService.search",
        "RetrievalService.chunk_search",
    ),
    "services/robotics_knowledge/infrastructure/local_index.py": ("SqliteIndexCatalog.lexical_search",),
    "services/robotics_knowledge/domain/text.py": ("tokenize",),
    "pipelines/robotics/retrieval/evaluate_retrieval.py": ("evaluate_case",),
}


class TargetExcerpt(TargetAnchor):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    code: str


def target_context() -> list[TargetExcerpt]:
    """Extract allowlisted Python symbols without importing or executing the target."""
    excerpts = []
    for relative, symbols in TARGET_SYMBOLS.items():
        path = REPO_ROOT / relative
        if path.resolve() != path or not path.is_file():
            raise WorkbenchError("an allowlisted target file is missing or is a symlink")
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for symbol in symbols:
            node = tree
            for segment in symbol.split("."):
                match = next(
                    (child for child in ast.iter_child_nodes(node) if getattr(child, "name", None) == segment), None
                )
                if match is None:
                    raise WorkbenchError("an allowlisted target symbol was not found")
                node = match
            code = ast.get_source_segment(source, node)
            if not code or len(code) > 14000:
                raise WorkbenchError("an allowlisted target excerpt is missing or too large")
            excerpts.append(
                TargetExcerpt(path=relative, symbol=symbol, sha256=hashlib.sha256(code.encode()).hexdigest(), code=code)
            )
    return excerpts
