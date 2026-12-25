# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only diagnostic comparison against the existing robotics chunk-search API."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlsplit

import httpx

from .contracts import EvolutionAgenda
from .contracts import ExperimentCaseResult
from .contracts import ExperimentReport
from .contracts import FailureCase
from .contracts import WorkbenchError

DOCUMENT_ID = "98a198c6e83046bada75d4eb2bdf69e97911510ed7787fdfb2f7be57253b8928"
CANONICAL_QUERY = "xx0900000812"
REFERENCE_SECTION = "sec:1.2.2"
TOP_K = 5


def _loopback_url(value: str) -> str:
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        if parsed.scheme != "http" or not host or parsed.username or parsed.password or parsed.path not in ("", "/"):
            raise ValueError
        addresses = {ipaddress.ip_address(item[4][0]) for item in socket.getaddrinfo(host, parsed.port or 80)}
        if not addresses or not all(address.is_loopback for address in addresses):
            raise ValueError
    except (OSError, ValueError) as exc:
        raise WorkbenchError("diagnostic experiment is restricted to a loopback HTTP retrieval service") from exc
    return value.rstrip("/")


def _rank(chunks: list[dict], references: set[str]) -> int | None:
    return next((index for index, chunk in enumerate(chunks, 1) if chunk.get("id") in references), None)


async def run_diagnostic_experiment(
    case: FailureCase,
    agenda: EvolutionAgenda,
    *,
    retrieval_url: str = "http://127.0.0.1:8765",
    timeout_seconds: float = 45,
) -> ExperimentReport:
    """Run canonical and spaced query controls for BM25 and hybrid, without writes."""
    if case.case_id != agenda.case_id:
        raise WorkbenchError("failure case and evolution agenda refer to different cases")
    if agenda.decision != "run_diagnostic_experiment":
        raise WorkbenchError("agenda does not authorize a diagnostic experiment")
    if agenda.hybrid_embedding_budget < 2 or agenda.search_api_call_budget < 4:
        raise WorkbenchError("agenda budget does not cover the four planned searches")
    base_url = _loopback_url(retrieval_url)
    timeout = httpx.Timeout(timeout_seconds)
    results: list[ExperimentCaseResult] = []
    embeddings = 0
    reference_ids: set[str] = set()
    canonical_control_ok = False
    variant_bm25_missed = False
    variant_hybrid_rank = None
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=timeout, follow_redirects=False) as client:
            health = await client.get("/health")
            health.raise_for_status()
            health_payload = health.json()
            if health_payload.get("active_ingestion"):
                raise WorkbenchError("diagnostic experiment refused while local retrieval ingestion is active")
            if not health_payload.get("embedding_configured"):
                raise WorkbenchError("hybrid diagnostic is unavailable because embeddings are not configured")
            for label, query in (
                ("canonical", CANONICAL_QUERY),
                ("insert_one_space_after_two_characters", CANONICAL_QUERY[:2] + " " + CANONICAL_QUERY[2:]),
            ):
                for ranking in ("bm25", "hybrid"):
                    response = await client.post(
                        "/chunk-search",
                        json={"query": query, "top_k": TOP_K, "document_id": DOCUMENT_ID, "ranking": ranking},
                    )
                    response.raise_for_status()
                    payload = response.json()
                    chunks = payload.get("chunks")
                    if not isinstance(chunks, list) or len(chunks) > TOP_K:
                        raise WorkbenchError("retrieval API returned an invalid chunk result")
                    if payload.get("ranking") != ranking or any(
                        not isinstance(chunk, dict) or chunk.get("document_id") != DOCUMENT_ID for chunk in chunks
                    ):
                        raise WorkbenchError("retrieval API result did not match the experiment scope")
                    if label == "canonical" and ranking == "bm25":
                        reference_ids = {
                            chunk["id"] for chunk in chunks if REFERENCE_SECTION in chunk.get("section_ids", [])
                        }
                        canonical_control_ok = bool(reference_ids)
                    rank = _rank(chunks, reference_ids) if reference_ids else None
                    if ranking == "hybrid":
                        embeddings += 1
                    if label == "insert_one_space_after_two_characters" and ranking == "bm25":
                        variant_bm25_missed = rank is None
                    if label == "insert_one_space_after_two_characters" and ranking == "hybrid":
                        variant_hybrid_rank = rank
                    results.append(
                        ExperimentCaseResult(
                            query_label=label,
                            ranking=ranking,
                            result_count=len(chunks),
                            first_reference_rank=rank,
                        )
                    )
    except WorkbenchError:
        raise
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise WorkbenchError(f"read-only retrieval experiment failed ({type(exc).__name__})") from None

    if not canonical_control_ok or not variant_bm25_missed:
        outcome = "inconclusive"
        next_step = "expand_reviewed_cases"
        interpretation = "The canonical reference control or the spaced BM25 miss did not reproduce."
    elif variant_hybrid_rank is not None:
        outcome = "hybrid_recovers_miss"
        next_step = "source_negative_pairs"
        interpretation = "Hybrid retrieval returned a canonical BM25 reference for the spaced identifier query."
    else:
        outcome = "hybrid_still_misses"
        next_step = "expand_reviewed_cases"
        interpretation = "Hybrid retrieval also omitted every canonical BM25 reference for the spaced query."
    return ExperimentReport(
        case_id=case.case_id,
        experiment_id=agenda.experiment_id,
        document_id=DOCUMENT_ID,
        reference_selection="Chunks in the canonical BM25 top 5 whose section_ids include sec:1.2.2.",
        top_k=TOP_K,
        embedding_requests=embeddings,
        results=results,
        outcome=outcome,
        interpretation=interpretation,
        next_step=next_step,
        scope_limits=[
            "One reviewed IRB 360 document and one identifier with one inserted space.",
            "The reference set is selected from the canonical BM25 control, not human-reviewed chunk qrels.",
            "No separator-collision negatives, other documents, index changes, or end-to-end QA were tested.",
            "The service is used only through GET /health and POST /chunk-search; no write endpoint is called.",
        ],
    )
