# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only diagnostic execution for registered, parameterized probes."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlsplit

import httpx

from ..contracts import EvolutionAgenda
from ..contracts import ExperimentCaseResult
from ..contracts import ExperimentReport
from ..contracts import FailureCase
from ..contracts import WorkbenchError
from ..experiments.registry import get_experiment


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
    """Run one approved registered probe using only case supplied parameters and reviewed references."""
    if case.case_id != agenda.case_id:
        raise WorkbenchError("failure case and evolution agenda refer to different cases")
    if agenda.decision != "run_diagnostic_experiment":
        raise WorkbenchError("agenda does not authorize a diagnostic experiment")
    spec = get_experiment(agenda.experiment_id)
    if spec.kind != "diagnostic" or not spec.read_only:
        raise WorkbenchError("agenda does not authorize a read-only diagnostic experiment")
    if agenda.experiment_id != "identifier-spacing-v1":
        raise WorkbenchError("the selected diagnostic has no execution adapter")
    if agenda.hybrid_embedding_budget < 2 or agenda.search_api_call_budget < 4:
        raise WorkbenchError("agenda budget does not cover the four planned searches")
    document_id = case.document_id
    canonical_query = case.query
    reference_ids = set(case.reference_chunk_ids)
    if not document_id or not canonical_query or not reference_ids:
        raise WorkbenchError("diagnostic experiment requires reviewed document, query, and reference chunk IDs")
    top_k = int(agenda.experiment_parameters.get("top_k", spec.parameters.get("top_k", 5)))
    if top_k < 1 or top_k > 10:
        raise WorkbenchError("diagnostic experiment top_k is outside the allowed range")
    variant_name = str(agenda.experiment_parameters.get("query_variant", spec.parameters.get("query_variant", "")))
    if variant_name != "insert_one_space_after_two_characters" or len(canonical_query) < 3:
        raise WorkbenchError("the registered diagnostic requires the supported identifier spacing variant")
    variant_query = canonical_query[:2] + " " + canonical_query[2:]
    base_url = _loopback_url(retrieval_url)
    timeout = httpx.Timeout(timeout_seconds)
    results: list[ExperimentCaseResult] = []
    embeddings = 0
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
            for label, query in (("canonical", canonical_query), (variant_name, variant_query)):
                for ranking in ("bm25", "hybrid"):
                    response = await client.post(
                        "/chunk-search",
                        json={"query": query, "top_k": top_k, "document_id": document_id, "ranking": ranking},
                    )
                    response.raise_for_status()
                    payload = response.json()
                    chunks = payload.get("chunks")
                    if not isinstance(chunks, list) or len(chunks) > top_k:
                        raise WorkbenchError("retrieval API returned an invalid chunk result")
                    if payload.get("ranking") != ranking or any(
                        not isinstance(chunk, dict) or chunk.get("document_id") != document_id for chunk in chunks
                    ):
                        raise WorkbenchError("retrieval API result did not match the experiment scope")
                    if label == "canonical" and ranking == "bm25":
                        canonical_control_ok = _rank(chunks, reference_ids) is not None
                    rank = _rank(chunks, reference_ids)
                    if ranking == "hybrid":
                        embeddings += 1
                    if label == variant_name and ranking == "bm25":
                        variant_bm25_missed = rank is None
                    if label == variant_name and ranking == "hybrid":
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
        interpretation = "The reviewed canonical control or the spaced BM25 miss did not reproduce."
    elif variant_hybrid_rank is not None:
        outcome = "hybrid_recovers_miss"
        next_step = "source_negative_pairs"
        interpretation = "Hybrid retrieval returned a reviewed reference for the spaced identifier query."
    else:
        outcome = "hybrid_still_misses"
        next_step = "expand_reviewed_cases"
        interpretation = "Hybrid retrieval also omitted every reviewed reference for the spaced query."
    return ExperimentReport(
        case_id=case.case_id,
        experiment_id=agenda.experiment_id,
        document_id=document_id,
        reference_selection=(
            "Operator-reviewed reference chunk IDs supplied by the case"
            + (f" for {case.reference_section}." if case.reference_section else ".")
        ),
        top_k=top_k,
        embedding_requests=embeddings,
        results=results,
        outcome=outcome,
        interpretation=interpretation,
        next_step=next_step,
        scope_limits=[
            "One operator-reviewed document and one query variant with one inserted space.",
            "The reference set is supplied by the reviewed case; the runner never derives qrels from result text.",
            "No separator-collision negatives, other documents, index changes, or end-to-end QA were tested.",
            "The service is used only through GET /health and POST /chunk-search; no write endpoint is called.",
        ],
    )
