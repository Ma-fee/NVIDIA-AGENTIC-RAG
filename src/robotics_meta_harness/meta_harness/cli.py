# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operator CLI for the NAT Meta Harness components."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from pydantic import ValidationError

from . import providers
from .agents.builder import build_plan
from .agents.researcher import run_research
from .contracts import Artifact
from .contracts import CandidateReview
from .contracts import EvolutionAgenda
from .contracts import FailureCase
from .contracts import ResearchBrief
from .contracts import ResearchTicket
from .contracts import WorkbenchError
from .runtime.experiment import run_diagnostic_experiment
from .runtime.observer import draft_ticket
from .runtime.observer import inspect_chunk_result
from .runtime.observer import inspect_trace
from .strategy import create_agenda
from .targets.workspace import target_context

FAILURE = "failure_case.json"
DRAFT = "research_ticket.draft.json"
TICKET = "research_ticket.json"
BRIEF = "research_brief.json"
PLAN = "candidate_plan.json"
AGENDA = "evolution_agenda.json"


def _read(path: Path, limit: int = 32 * 1024 * 1024) -> bytes:
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise WorkbenchError("input artifact path cannot be resolved") from exc
    if path.is_symlink() or not resolved.is_file():
        raise WorkbenchError("input artifact must be a regular file")
    with resolved.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise WorkbenchError("input is larger than the workbench limit")
    return data


def _write(path: Path, artifact: Artifact) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(artifact.model_dump_json(indent=2) + "\n")
    print(path)


def _check_available(*paths: Path) -> None:
    if any(path.exists() or path.is_symlink() for path in paths):
        raise WorkbenchError("stage artifacts already exist; use a new case directory rather than overwrite them")


def _load(path: Path, model):
    return model.model_validate_json(_read(path))


def _inspect(args: argparse.Namespace) -> None:
    inspector = inspect_trace if args.trace is not None else inspect_chunk_result
    case = inspector(
        _read(args.trace or args.chunk_result),
        case_id=args.case_id,
        origin=args.origin,
        expected_ids={item.strip() for item in args.expected_chunk_id if item.strip()},
    )
    _check_available(args.case_dir)
    args.case_dir.mkdir(mode=0o700, parents=True)
    _write(args.case_dir / FAILURE, case)
    _write(args.case_dir / DRAFT, draft_ticket(case))


async def _research(args: argparse.Namespace) -> None:
    if not args.approve_public_ticket:
        raise WorkbenchError("--approve-public-ticket is required before research")
    if args.ticket is None:
        raise WorkbenchError("--ticket is required after public ticket approval")
    ticket = _load(args.ticket, ResearchTicket)
    _check_available(args.case_dir / TICKET, args.case_dir / BRIEF)
    model = providers.create_model()
    async with getattr(providers, f"{args.provider}_web")() as (search, read):
        brief = await run_research(ticket, model, search, read, web_provider=args.provider)
    _write(args.case_dir / TICKET, ticket)
    _write(args.case_dir / BRIEF, brief)


async def _plan(args: argparse.Namespace) -> None:
    if not args.approve_share_code:
        raise WorkbenchError("--approve-share-code is required before sharing the allowlisted code snapshot")
    ticket = _load(args.case_dir / TICKET, ResearchTicket)
    brief = _load(args.case_dir / BRIEF, ResearchBrief)
    _check_available(args.case_dir / PLAN)
    if not brief.findings:
        plan = await build_plan(ticket, brief, [], None)
    else:
        plan = await build_plan(ticket, brief, target_context(), providers.create_model())
    _write(args.case_dir / PLAN, plan)


def _strategize(args: argparse.Namespace) -> None:
    case = _load(args.case_dir / FAILURE, FailureCase)
    review = _load(args.review, CandidateReview)
    _check_available(args.case_dir / AGENDA)
    _write(args.case_dir / AGENDA, create_agenda(case, review))


async def _experiment(args: argparse.Namespace) -> None:
    case = _load(args.case_dir / FAILURE, FailureCase)
    agenda = _load(args.agenda, EvolutionAgenda)
    _check_available(args.case_dir / "experiment_report.json")
    report = await run_diagnostic_experiment(case, agenda, retrieval_url=args.retrieval_url)
    _write(args.case_dir / "experiment_report.json", report)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)

    inspect = commands.add_parser("inspect")
    inspect.add_argument("--case-dir", type=Path, required=True)
    source = inspect.add_mutually_exclusive_group(required=True)
    source.add_argument("--trace", type=Path)
    source.add_argument("--chunk-result", type=Path)
    inspect.add_argument("--case-id", required=True)
    inspect.add_argument("--origin", choices=("observed", "synthetic"), required=True)
    inspect.add_argument("--expected-chunk-id", action="append", default=[])

    research = commands.add_parser("research")
    research.add_argument("--case-dir", type=Path, required=True)
    research.add_argument("--ticket", type=Path)
    research.add_argument("--provider", choices=("you", "tavily"), default="you")
    research.add_argument("--approve-public-ticket", action="store_true")

    plan = commands.add_parser("plan")
    plan.add_argument("--case-dir", type=Path, required=True)
    plan.add_argument("--approve-share-code", action="store_true")

    strategize = commands.add_parser("strategize")
    strategize.add_argument("--case-dir", type=Path, required=True)
    strategize.add_argument("--review", type=Path, required=True)

    experiment = commands.add_parser("experiment")
    experiment.add_argument("--case-dir", type=Path, required=True)
    experiment.add_argument("--agenda", type=Path, required=True)
    experiment.add_argument(
        "--retrieval-url", default=os.environ.get("ROBOTICS_RETRIEVAL_URL", "http://127.0.0.1:8765")
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
        if args.command == "inspect":
            _inspect(args)
        elif args.command == "strategize":
            _strategize(args)
        elif args.command == "research":
            asyncio.run(_research(args))
        elif args.command == "plan":
            asyncio.run(_plan(args))
        elif args.command == "experiment":
            asyncio.run(_experiment(args))
        else:
            _strategize(args)
    except WorkbenchError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (ValidationError, OSError, UnicodeError, SyntaxError, ImportError) as exc:
        print(f"Error: could not process stage files ({type(exc).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
