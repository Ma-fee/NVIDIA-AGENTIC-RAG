#!/usr/bin/env python3
"""Invoke the chunk retrieval tools against the local robotics retrieval API."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from typing import Any

from robotics_knowledge_search.agent_tools import RoboticsChunkToolsClient


def _print_result(label: str, value: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        print(f"[{label}] {value}")
        return None
    print(f"[{label}]")
    print(json.dumps(parsed, ensure_ascii=False, indent=2))
    return parsed if isinstance(parsed, dict) else None


def _document_ids(payload: dict[str, Any] | None) -> list[str]:
    if not payload:
        return []
    values = payload.get("candidate_documents")
    return [value for value in values if isinstance(value, str)] if isinstance(values, list) else []


def _first_section_id(payload: dict[str, Any] | None) -> str | None:
    if not payload:
        return None
    sections = payload.get("sections")
    if not isinstance(sections, list):
        return None
    for section in sections:
        if isinstance(section, dict):
            section_id = section.get("id") or section.get("section_id")
            if isinstance(section_id, str) and section_id:
                return section_id
    return None


async def run(args: argparse.Namespace) -> None:
    client = RoboticsChunkToolsClient(
        args.base_url,
        timeout_seconds=args.timeout,
        max_content_chars=args.max_content_chars,
    )
    top_k = args.top_k

    if args.action in {"bm25", "dense", "hybrid"}:
        _print_result(args.action, await client.search(args.query, top_k, args.action))
        return

    if args.action == "rankers":
        for ranking in ("bm25", "dense", "hybrid"):
            _print_result(ranking, await client.search(args.query, top_k, ranking))
        return

    if args.action == "fetch":
        _print_result("search_chunks_fetch", await client.search_fetch(args.query, top_k, "hybrid"))
        return

    if args.action == "deduplicated":
        _print_result(
            "search_chunks_deduplicated",
            await client.search(args.query, top_k, "hybrid", seen_chunk_ids=args.seen_chunk_ids),
        )
        return

    if args.action == "list-sections":
        _print_result("list_sections", await client.list_sections(args.document_id))
        return

    if args.action == "read-section":
        _print_result(
            "read_section_chunks",
            await client.read_section(
                args.document_id,
                args.section_id,
                offset=args.offset,
                limit=args.limit,
                include_descendants=args.include_descendants,
            ),
        )
        return

    # Smoke-test the intended Search-Fetch flow: search candidates, inspect the
    # first candidate TOC, then read its first section in page order.
    fetched = _print_result("search_chunks_fetch", await client.search_fetch(args.query, top_k, "hybrid"))
    document_id = args.document_id or (_document_ids(fetched)[0] if fetched else None)
    if not document_id:
        print("[journey] No candidate document was returned; section reading was skipped.")
        return
    sections = _print_result("list_sections", await client.list_sections(document_id))
    section_id = args.section_id or _first_section_id(sections)
    if not section_id:
        print(f"[journey] No section was returned for document {document_id}; section reading was skipped.")
        return
    print(f"[journey] selected document_id={document_id} section_id={section_id}")
    _print_result(
        "read_section_chunks",
        await client.read_section(
            document_id,
            section_id,
            offset=args.offset,
            limit=args.limit,
            include_descendants=args.include_descendants,
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "bm25",
            "dense",
            "hybrid",
            "rankers",
            "fetch",
            "deduplicated",
            "list-sections",
            "read-section",
            "journey",
        ),
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("ROBOTICS_RETRIEVAL_URL", "http://127.0.0.1:8765"),
    )
    parser.add_argument("--query", default="robot safety", help="Search query for ranking tools")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-content-chars", type=int, default=12000)
    parser.add_argument("--seen-chunk-id", dest="seen_chunk_ids", action="append", default=[])
    parser.add_argument("--document-id")
    parser.add_argument("--section-id")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument(
        "--include-descendants",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.top_k < 1 or args.top_k > 50:
        raise SystemExit("--top-k must be between 1 and 50")
    if args.action == "list-sections" and not args.document_id:
        raise SystemExit("list-sections requires --document-id")
    if args.action == "read-section" and (not args.document_id or not args.section_id):
        raise SystemExit("read-section requires --document-id and --section-id")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
