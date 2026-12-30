# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import json
import sqlite3
import subprocess
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import AIMessage

from robotics_meta_harness.common.corpus import corpus_identity
from robotics_meta_harness.common.fs import Journal
from robotics_meta_harness.common.snapshot import extract_snapshot
from robotics_meta_harness.common.snapshot import git_snapshot
from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.common.storage import digest
from robotics_meta_harness.common.storage import write_new
from robotics_meta_harness.dataset.cases import Case
from robotics_meta_harness.dataset.cases import load_cases
from robotics_meta_harness.evaluation.diagnostics import parse_candidate_diagnostics
from robotics_meta_harness.evaluation.evaluator import QUALITY
from robotics_meta_harness.evaluation.evaluator import CandidateTaskError
from robotics_meta_harness.evaluation.evaluator import Evaluator
from robotics_meta_harness.evaluation.evaluator import RetrievalQATask
from robotics_meta_harness.evaluation.evaluator import acceptance
from robotics_meta_harness.meta.agent import CodingSession
from robotics_meta_harness.meta.config import MetaHarnessConfig
from robotics_meta_harness.meta.config import SandboxConfig
from robotics_meta_harness.meta.config import SessionRequest
from robotics_meta_harness.runtime.gateway import Gateway
from robotics_meta_harness.runtime.sandbox import CandidateSandbox

SEED_SRC = Path(__file__).resolve().parents[3] / "seeds/robotics_rag/src"


def archive(name="hello.py", content=b"print('baseline')\n", *, type_=tarfile.REGTYPE):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as stream:
        member = tarfile.TarInfo(name)
        member.type = type_
        member.size = len(content) if type_ == tarfile.REGTYPE else 0
        member.linkname = "/etc/passwd" if type_ != tarfile.REGTYPE else ""
        stream.addfile(member, io.BytesIO(content) if member.size else None)
    return output.getvalue()


def linked_archive(links, files=()):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as stream:
        for name, target in links:
            member = tarfile.TarInfo(name)
            member.type, member.linkname = tarfile.SYMTYPE, target
            stream.addfile(member)
        for name, content in files:
            member = tarfile.TarInfo(name)
            member.size = len(content)
            stream.addfile(member, io.BytesIO(content))
    return output.getvalue()


def fixture_corpus(tmp_path):
    directory = tmp_path / "settings-corpus"
    directory.mkdir(exist_ok=True)
    with sqlite3.connect(directory / "catalog.sqlite3") as database:
        database.execute("CREATE TABLE IF NOT EXISTS index_status(document_id, status)")
        database.execute("CREATE TABLE IF NOT EXISTS items(id, document_id, kind, text)")
        database.execute("INSERT OR IGNORE INTO index_status VALUES (?, 'ready')", ("d" * 64,))
        database.execute(
            "INSERT OR IGNORE INTO items VALUES ('ref-1', ?, 'text', 'supported reference passage')", ("d" * 64,)
        )
    return directory


def write_manifest(path, corpus, development, holdout):
    approved_records = {}
    for split_path in (development, holdout):
        for case in json.loads(Path(split_path).read_text()):
            approved_records[case["case_id"]] = digest(json.dumps(case, sort_keys=True).encode())
    manifest = {
        "schema_version": 1,
        "corpus_digest": corpus_identity(corpus),
        "split_digests": {
            "development": digest(Path(development).read_bytes()),
            "holdout": digest(Path(holdout).read_bytes()),
        },
        "approved_records": approved_records,
    }
    Path(path).write_text(json.dumps(manifest))
    return Path(path)


def settings(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir(exist_ok=True)
    (seed_dir / "run_candidate.sh").write_text("#!/usr/bin/env bash\npython main.py\n")
    (seed_dir / "main.py").write_text("print('{}')\n")
    for name, split in (("development", "development"), ("holdout", "holdout")):
        (tmp_path / f"{name}.json").write_text(
            json.dumps(
                [
                    {
                        "case_id": split,
                        "question": f"{split} question",
                        "reference_answer": "supported",
                        "reference_chunk_ids": ["ref-1"],
                    }
                ]
            )
        )
    corpus = fixture_corpus(tmp_path)
    manifest_path = write_manifest(
        tmp_path / "manifest.json",
        corpus,
        tmp_path / "development.json",
        tmp_path / "holdout.json",
    )
    return MetaHarnessConfig(
        llm="meta",
        seed_path=str(seed_dir),
        prewarm_baseline=False,
        sessions_root=str(tmp_path / "sessions"),
        target={
            "model": "pinned-target-revision",
            "base_url": "http://provider.invalid/v1",
            "api_key": "not-a-real-test-value",  # pragma: allowlist secret
        },
        evaluation={
            "development_dataset": str(tmp_path / "development.json"),
            "holdout_dataset": str(tmp_path / "holdout.json"),
            "benchmark_manifest": str(manifest_path),
            "corpus_snapshot": str(corpus),
            "judge_llm": "judge",
        },
    )


@pytest.mark.parametrize(
    "name,type_",
    [
        ("../escape", tarfile.REGTYPE),
        ("/absolute", tarfile.REGTYPE),
        ("link", tarfile.SYMTYPE),
        ("hard", tarfile.LNKTYPE),
        ("fifo", tarfile.FIFOTYPE),
        (".git/config", tarfile.REGTYPE),
    ],
)
def test_candidate_archives_never_escape_or_create_special_files(tmp_path, name, type_):
    with pytest.raises(BoundaryError, match="unsafe"):
        extract_snapshot(archive(name, type_=type_), tmp_path, 1024 * 1024)


def test_snapshot_preserves_internal_relative_and_forward_link_chains(tmp_path):
    data = linked_archive(
        [(".claude/skills/tool", "../../.agents/skills/tool"), (".agents/skills/tool", "../../skills/tool")],
        [("skills/tool/SKILL.md", b"candidate guidance")],
    )
    extract_snapshot(data, tmp_path, 1024 * 1024)
    assert (tmp_path / ".claude/skills/tool/SKILL.md").read_bytes() == b"candidate guidance"
    assert (tmp_path / ".agents/skills/tool").is_symlink()


@pytest.mark.parametrize(
    "links,files",
    [
        ([("escape", "../outside")], []),
        ([("a", "b/private"), ("b", "../outside")], []),
        ([("root", "."), ("escape", "root/../outside")], []),
        ([("a", "b"), ("b", "a")], []),
        ([("alias", "safe")], [("alias/child", b"must not write through a link")]),
    ],
)
def test_snapshot_rejects_link_escapes_cycles_and_child_entries_before_writing(tmp_path, links, files):
    with pytest.raises(BoundaryError):
        extract_snapshot(linked_archive(links, files), tmp_path, 1024 * 1024)
    assert not list(tmp_path.iterdir())


def test_real_committed_repository_with_skill_links_is_a_valid_baseline(tmp_path):
    repository = Path(__file__).resolve().parents[3]
    _, data = git_snapshot(repository, "HEAD")
    extract_snapshot(data, tmp_path, 256 * 1024 * 1024)
    assert (tmp_path / "CLAUDE.md").is_symlink()
    assert (tmp_path / "CLAUDE.md").read_bytes() == (tmp_path / "AGENTS.md").read_bytes()
    assert (tmp_path / ".agents/skills/deep-researcher-deploy/SKILL.md").is_file()
    assert not (tmp_path / ".git").exists()


def test_snapshot_destination_must_not_contain_existing_links(tmp_path):
    (tmp_path / "hello.py").symlink_to(tmp_path.parent / "outside")
    with pytest.raises(BoundaryError, match="fresh directory"):
        extract_snapshot(archive(), tmp_path, 1024 * 1024)


def test_private_immutable_artifacts_and_redaction(tmp_path):
    path = tmp_path / "record.json"
    write_new(path, b"original")
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        write_new(path, b"replacement")
    journal = Journal(tmp_path / "events.jsonl", ["not-a-real-test-value"])
    journal.append("tool", arguments={"query": "full query", "credential": "not-a-real-test-value"})
    journal.append("tool", output="complete tool result")
    text = journal.path.read_text()
    assert "not-a-real-test-value" not in text and "full query" in text and "complete tool result" in text
    assert len(text.splitlines()) == 2
    escaped_secret = 'key-with-"quote-and-\\slash'
    nested = Journal(tmp_path / "nested.jsonl", [escaped_secret])
    nested.append("response", body=json.dumps({"credential": escaped_secret}), value=escaped_secret)
    record = json.loads(nested.path.read_text())
    assert record["value"] == "[REDACTED]"
    assert json.loads(record["body"])["credential"] == "[REDACTED]"


def test_baseline_exports_committed_code_not_secrets_or_host_git(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "source.py").write_text("original")
    subprocess.run(["git", "-C", str(tmp_path), "add", "source.py"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@invalid",
            "commit",
            "-qm",
            "baseline",
        ],
        check=True,
    )
    (tmp_path / "source.py").write_text("uncommitted work remains untouched")
    (tmp_path / ".env").write_text("fixture-sentinel-value")
    _, data = git_snapshot(tmp_path, "HEAD")
    assert b"fixture-sentinel-value" not in data and b"uncommitted work" not in data
    output = tmp_path / "checkout"
    output.mkdir()
    extract_snapshot(data, output, 1024 * 1024)
    assert (output / "source.py").read_text() == "original"
    assert not (output / ".git").exists()
    assert (tmp_path / "source.py").read_text() == "uncommitted work remains untouched"


def test_gateway_pins_model_and_preserves_native_parameters(tmp_path):
    config = settings(tmp_path)
    gateway = Gateway(config.target, Journal(tmp_path / "events"))
    try:
        route, body, headers = gateway.route(
            "POST",
            "/model/v1/chat/completions",
            json.dumps(
                {
                    "model": "host-pinned",
                    "messages": [],
                    "thinking": {"type": "enabled"},
                    "tools": [{"type": "function", "function": {"name": "read"}}],
                }
            ).encode(),
        )
        assert route == "http://provider.invalid/v1/chat/completions"
        assert json.loads(body)["model"] == "pinned-target-revision"
        assert json.loads(body)["thinking"] == {"type": "enabled"}
        assert headers["Authorization"] == "Bearer not-a-real-test-value"
        for path in ("http://host/private", "/retrieval/ingestions", "/model/v1/models", "/retrieval/../secret"):
            with pytest.raises(ValueError):
                gateway.route("POST", path, b"{}")
        with pytest.raises(ValueError, match="model version"):
            gateway.route("POST", "/model/v1/responses", b'{"model":"stronger-model"}')
        with pytest.raises(ValueError, match="local native"):
            gateway.route("POST", "/model/v1/responses", b'{"model":"host-pinned","tools":[{"type":"web_search"}]}')
        assert gateway.violations == 6
    finally:
        gateway.close()


def test_gateway_close_drains_inflight_provider_requests_and_redacts_results(tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    real_client = httpx.Client

    def provider(request):
        started.set()
        assert release.wait(timeout=5)
        assert request.headers["Authorization"] == "Bearer not-a-real-test-value"
        return httpx.Response(503, json={"error": "not-a-real-test-value"})

    monkeypatch.setattr(
        "robotics_meta_harness.runtime.gateway.httpx.Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(provider), **kwargs),
    )
    gateway = Gateway(settings(tmp_path).target, Journal(tmp_path / "events", ["not-a-real-test-value"]))

    def request():
        with real_client(transport=httpx.HTTPTransport(uds=str(gateway.root / "http.sock"))) as client:
            return client.post("http://gateway/model/v1/responses", json={"model": "host-pinned"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        response = pool.submit(request)
        try:
            assert started.wait(timeout=5)
            closing = pool.submit(gateway.close)
            assert not closing.done()
        finally:
            release.set()
        closing.result(timeout=5)
        assert response.result(timeout=5).json()["error"] == {
            "code": "upstream_request_failed",
            "message": "upstream_request_failed",
            "retryable": True,
        }
    assert gateway.faults == 1
    assert "not-a-real-test-value" not in (tmp_path / "events").read_text()


def test_host_file_transfers_ignore_candidate_python_startup_and_use_binary_stdin(tmp_path):
    sandbox = object.__new__(CandidateSandbox)
    sandbox.config = SandboxConfig()
    payload = b"\x00binary content\xff" * 10000
    invocations = []

    def invoke(command, seconds, input_data=None, *, file_transfer=False):
        invocations.append((command, input_data))
        return (payload if input_data is None else b""), 0, False

    sandbox._invoke = invoke
    uploaded = sandbox.upload_files([("/scratch/large.dat", payload)])
    downloaded = sandbox.download_files(["/scratch/large.dat"])
    assert uploaded[0].error is None and downloaded[0].content == payload
    assert invocations[0][1] == payload and invocations[1][1] is None
    assert all(command.startswith("python -I -c ") for command, _ in invocations)
    assert all(len(command) < 1000 for command, _ in invocations)


def test_unavailable_service_fails_closed_without_local_execution(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("a service client must never execute host commands")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    config = SandboxConfig(service_socket=str(tmp_path / "missing.sock"))
    with pytest.raises(BoundaryError, match="service is unavailable"):
        CandidateSandbox(tmp_path / "sandbox", archive(), config)


def test_session_freezes_evaluation_data_and_rejects_new_business_fields(tmp_path):
    config = settings(tmp_path)
    session = CodingSession(config, "test", None, None)
    frozen = session.freeze_benchmark()
    metadata = json.loads((session.store.benchmark_dir / "manifest.json").read_bytes())
    assert set(metadata["approved_records"]) == {"development", "holdout"}
    assert len(frozen.holdout) == 1 and frozen.holdout[0].case_id == "holdout"
    (tmp_path / "holdout.json").write_text("[]")
    with pytest.raises(BoundaryError, match="digest mismatch"):
        session.freeze_benchmark()
    with pytest.raises(ValueError):
        config.model_validate({**config.model_dump(), "max_rounds": 2})
    with pytest.raises(ValueError):
        SessionRequest(session_id="../escape", task="improve")


@pytest.mark.parametrize("invalid", ["duplicate_id", "duplicate_question", "blank_question", "blank_reference"])
def test_evaluation_dataset_rejects_duplicate_or_blank_labels(tmp_path, invalid):
    config = settings(tmp_path)
    path = Path(config.evaluation.development_dataset)
    rows = json.loads(path.read_text())
    if invalid.startswith("duplicate"):
        rows.append({**rows[0], "case_id": "another-id", "question": "another question"})
        if invalid == "duplicate_id":
            rows[-1]["case_id"] = rows[0]["case_id"]
        else:
            rows[-1]["question"] = " DEVELOPMENT   QUESTION "
    elif invalid == "blank_question":
        rows[0]["question"] = "   "
    else:
        rows[0]["reference_chunk_ids"] = ["   "]
    path.write_text(json.dumps(rows))
    with pytest.raises((BoundaryError, ValueError)):
        load_cases(str(path))


@pytest.mark.parametrize(
    "mutation",
    [
        "development_question",
        "development_answer",
        "development_evidence",
        "holdout_answer",
        "corpus",
        "manifest",
        "missing_manifest",
        "missing_corpus",
        "missing_approval",
        "approval_mismatch",
        "approval_invalid",
    ],
)
def test_published_manifest_integrity_fails_closed_before_evaluation(tmp_path, mutation):
    config = settings(tmp_path)
    manifest_path = Path(config.evaluation.benchmark_manifest)
    if mutation.startswith("development"):
        path = tmp_path / "development.json"
        rows = json.loads(path.read_text())
        if mutation == "development_question":
            rows[0]["question"] = "changed question"
        elif mutation == "development_answer":
            rows[0]["reference_answer"] = "changed answer"
        else:
            rows[0]["reference_chunk_ids"] = ["changed-ref"]
        path.write_text(json.dumps(rows))
    elif mutation == "holdout_answer":
        path = tmp_path / "holdout.json"
        rows = json.loads(path.read_text())
        rows[0]["reference_answer"] = "changed holdout answer"
        path.write_text(json.dumps(rows))
    elif mutation == "corpus":
        with sqlite3.connect(Path(config.evaluation.corpus_snapshot) / "catalog.sqlite3") as database:
            database.execute("UPDATE items SET text='changed corpus' WHERE id='ref-1'")
    elif mutation == "manifest":
        manifest = json.loads(manifest_path.read_bytes())
        manifest["split_digests"]["development"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest))
    elif mutation == "missing_manifest":
        manifest_path.unlink()
    elif mutation == "missing_corpus":
        config.evaluation.corpus_snapshot = None
    elif mutation in {"missing_approval", "approval_mismatch", "approval_invalid"}:
        manifest = json.loads(manifest_path.read_bytes())
        if mutation == "missing_approval":
            manifest.pop("approved_records")
        elif mutation == "approval_mismatch":
            manifest["approved_records"].pop(next(iter(manifest["approved_records"])))
        else:
            key = next(iter(manifest["approved_records"]))
            manifest["approved_records"][key] = "not-a-hash"
        manifest_path.write_text(json.dumps(manifest))
    session = CodingSession(config, "integrity", None, None)
    with pytest.raises(BoundaryError):
        session.freeze_benchmark()


def test_resume_revalidates_frozen_datasets_and_manifest(tmp_path):
    config = settings(tmp_path)
    session = CodingSession(config, "resume-integrity", None, None)
    session.freeze_benchmark()
    assert json.loads((session.store.benchmark_dir / "manifest.json").read_bytes())["approved_records"]
    copied = session.store.benchmark_dir / "development.json"
    original = copied.read_bytes()
    rows = json.loads(original)
    rows[0]["reference_answer"] = "changed after freeze"
    copied.write_text(json.dumps(rows))
    with pytest.raises(BoundaryError, match="(dataset changed|digest mismatch)"):
        session.freeze_benchmark()
    copied.write_bytes(original)
    manifest_copy = session.store.benchmark_dir / "manifest.json"
    manifest_raw = manifest_copy.read_bytes()
    manifest_copy.write_bytes(manifest_raw + b" ")
    with pytest.raises(BoundaryError, match="manifest changed"):
        session.freeze_benchmark()


def test_baseline_metadata_persists_verified_manifest_digest(tmp_path):
    config = settings(tmp_path)
    session = CodingSession(config, "manifest-identity", None, None)
    frozen = session.freeze_benchmark()
    session.baseline(frozen)
    stored = json.loads((session.root / "meta.json").read_bytes())
    assert stored["benchmark_manifest_digest"] == digest((session.store.benchmark_dir / "manifest.json").read_bytes())
    assert stored["revision"].startswith("seed:")


def test_candidate_diagnostics_are_bounded_and_marked_untrusted():
    payload = {
        "termination_reason": "timeout" * 100,
        "observed_chunk_ids": ["private-id"] * 400,
        "trace": [{"name": "search", "status": "error"}] * 400,
        "retrieval_calls": 3,
        "model_calls": 4,
        "tool_calls": 5,
    }
    diagnostics = parse_candidate_diagnostics(json.dumps(payload), ("private-id",))
    assert "trusted" not in diagnostics
    assert len(diagnostics["trace"]) <= 64
    assert len(diagnostics["observed_chunk_ids"]) <= 64
    assert len(diagnostics["termination_reason"]) == 128
    assert diagnostics["observed_reference_recall"] == 1.0
    assert parse_candidate_diagnostics("not json", ())["protocol"] == "invalid_json"
    assert parse_candidate_diagnostics("[1]", ())["protocol"] == "invalid_object"


def test_acceptance_uses_host_configured_objective_and_non_regression():
    from robotics_meta_harness.meta.config import EvaluationConfig

    config = EvaluationConfig(
        development_dataset="dev",
        holdout_dataset="holdout",
        judge_llm="judge",
        primary_metric="citation_recall",
        non_regression_metrics={"judge_accept_rate": "maximize"},
    )
    base = {
        "faults": 0,
        "boundary_violations": 0,
        "task_success_rate": 1.0,
        "reliability": 1.0,
        "citation_recall": 0.5,
        "contract_rate": 1.0,
        "judge_accept_rate": 1.0,
    }
    assert acceptance(base, {**base, "citation_recall": 1.0}, config) == "eligible_for_host_review"
    assert acceptance(base, {**base, "boundary_violations": 1, "faults": 1}, config) == "invalidate"
    assert acceptance(base, {**base, "judge_accept_rate": 0.5}, config) == "reject"
    assert acceptance(base, base, config) == "no_improvement"
    with pytest.raises(ValueError, match="host-measured metric"):
        EvaluationConfig(
            development_dataset="dev",
            holdout_dataset="holdout",
            judge_llm="judge",
            primary_metric="reported_tool_calls",
        )


@pytest.mark.parametrize("target_fault", [None, "invalid_contract", "late_access_fault", "truncated", "recovered"])
async def test_evaluator_runs_frozen_code_without_reference_labels_and_preserves_denominator(
    tmp_path, monkeypatch, target_fault
):
    config = settings(tmp_path)
    commands, snapshots, inputs = [], [], []
    judge_responses = []
    expected_corpus = corpus_identity(Path(config.evaluation.corpus_snapshot))

    class FakeSandbox:
        def __init__(self, root, snapshot, config, *, target, journal, role):
            assert role == "evaluation"
            snapshots.append(snapshot)
            self.runtime_identity = {"corpus_digest": expected_corpus}
            self.gateway = CaseGateway()

        async def aexecute(self, command, **kwargs):
            from deepagents.backends.protocol import ExecuteResponse

            commands.append(command)
            inputs.append(json.loads(kwargs["input_data"]))
            answer = {
                "status": "answered",
                "answer": "supported",
                "citations": ["ref-1"],
                "termination_reason": "submitted",
                "trace": [{"type": "tool", "name": "search", "status": "ok"}],
                "retrieval_calls": 1,
                "model_calls": 2,
                "observed_chunk_ids": ["ref-1"],
            }
            if target_fault == "invalid_contract":
                answer["citations"] = "not a list"
            return ExecuteResponse(output=json.dumps(answer), exit_code=0, truncated=target_fault == "truncated")

        def close(self):
            self.gateway.close()

    class CaseGateway:
        violations, faults = 0, 0

        def __init__(self, *args):
            self.root = tmp_path

        def close(self):
            if target_fault == "late_access_fault":
                self.violations += 1
            if target_fault == "recovered":
                self.faults += 1

    class Judge:
        async def ainvoke(self, messages):
            assert "reference" in messages[-1].content
            judge_responses.append(True)
            return AIMessage(
                content=json.dumps(
                    {key: True for key in ("answer_correctness", "groundedness", "completeness", "citation_quality")}
                )
            )

    monkeypatch.setattr("robotics_meta_harness.evaluation.evaluator.CandidateSandbox", FakeSandbox)
    evaluator = Evaluator(config, tmp_path / "session", archive(), Judge(), ["not-a-real-test-value"])
    report, directory = await evaluator.run(archive(content=b"candidate"))
    assert report["benchmark_manifest_digest"] == evaluator.manifest_digest
    assert report["metrics"]["faults"] == int(target_fault == "late_access_fault")
    expected_accept = target_fault not in {"invalid_contract", "truncated", "late_access_fault"}
    assert report["metrics"]["judge_accept_rate"] == float(expected_accept)
    assert report["metrics"]["recovered_provider_errors"] == int(target_fault == "recovered")
    diagnostics = report["cases"][0]["diagnostics"]
    assert diagnostics["trusted"]["evaluation_error"] == report["cases"][0]["error_category"]
    assert diagnostics["candidate_reported"]["termination_reason"] == "submitted"
    assert diagnostics["candidate_reported"]["tool_sequence"] == [{"name": "search", "status": "ok"}]
    if target_fault == "invalid_contract":
        assert diagnostics["candidate_reported"]["protocol"] == "invalid_answer"
    expected_execution = "truncated" if target_fault == "truncated" else "completed"
    assert diagnostics["runtime_observed"]["execution"] == expected_execution
    if target_fault in {"invalid_contract", "truncated"}:
        assert diagnostics["trusted"]["judge_dimensions"]["groundedness"] is None
    else:
        assert diagnostics["trusted"]["judge_dimensions"]["groundedness"] is True
    assert bool(judge_responses) == (target_fault not in {"invalid_contract", "truncated"})
    assert inputs == [{"question": "development question"}]
    assert "development question" not in commands[0]
    assert snapshots == [archive(content=b"candidate")]
    trace = (directory / "case-000000/trace.jsonl").read_text()
    assert "development question" not in trace and "supported" not in trace

    if target_fault is None:

        class BrokenJudge:
            async def ainvoke(self, messages):
                return AIMessage(content="invalid protocol")

        evaluator.task.judge = BrokenJudge()
        report, _ = await evaluator.run(archive())
        assert report["metrics"]["faults"] == report["metrics"]["case_count"] == 1
        assert report["cases"][0]["error_category"] == "evaluation_error"
        assert report["cases"][0]["diagnostics"]["trusted"]["judge_dimensions"]["groundedness"] is None


async def _run_single_case(tmp_path, monkeypatch, output, *, exit_code=0, truncated=False, judge_response=True):
    config = settings(tmp_path)
    judge_calls = []
    expected_corpus = corpus_identity(Path(config.evaluation.corpus_snapshot))

    class FakeSandbox:
        class Gateway:
            violations = faults = 0
            model_calls = 3
            usage_reports = 2
            tokens = {"input_tokens": 10}
            token_usage_reports = {"input_tokens": 2}
            estimated_cost_usd = 0.01
            priced_reports = 2

        def __init__(self, *args, **kwargs):
            self.runtime_identity = {
                "corpus_digest": expected_corpus,
                "image_id": "image",
                "configuration_digest": "cfg",
            }
            self.gateway = self.Gateway()

        async def aexecute(self, command, **kwargs):
            from deepagents.backends.protocol import ExecuteResponse

            return ExecuteResponse(output=output, exit_code=exit_code, truncated=truncated)

        def close(self):
            pass

    class Judge:
        async def ainvoke(self, messages):
            judge_calls.append(messages[-1].content)
            return AIMessage(content=json.dumps(dict.fromkeys(QUALITY, judge_response)))

    monkeypatch.setattr("robotics_meta_harness.evaluation.evaluator.CandidateSandbox", FakeSandbox)
    evaluator = Evaluator(config, tmp_path / "session", archive(), Judge(), [])
    report, directory = await evaluator.run(archive(content=b"candidate"))
    return report, directory, evaluator, judge_calls


async def test_diagnostics_distinguish_retrieval_failure_from_citation_failure_and_ignore_forged_scores(
    tmp_path, monkeypatch
):
    retrieval_failure = {
        "status": "error",
        "termination_reason": "runtime_error",
        "trace": [{"type": "tool", "name": "search", "status": "error"}],
        "retrieval_calls": 1,
        "model_calls": 2,
        "observed_chunk_ids": [],
    }
    report, _, _, calls = await _run_single_case(tmp_path, monkeypatch, json.dumps(retrieval_failure))
    case = report["cases"][0]["diagnostics"]
    assert case["trusted"]["contract"] is False
    assert case["trusted"]["citation_recall"] is None
    assert case["trusted"]["evaluation_error"] == "task_failure"
    assert case["candidate_reported"]["termination_reason"] == "runtime_error"
    assert case["candidate_reported"]["tool_sequence"] == [{"name": "search", "status": "error"}]
    assert case["candidate_reported"]["observed_reference_recall"] == 0.0
    assert case["runtime_observed"]["model_calls"] == 3
    assert not calls

    citation_failure = {
        "status": "answered",
        "answer": "unverified answer",
        "citations": ["forged-ref"],
        "termination_reason": "submitted",
        "trace": [{"type": "tool", "name": "search", "status": "ok"}],
        "retrieval_calls": 1,
        "model_calls": 99,
        "observed_chunk_ids": ["ref-1"],
        "citation_recall": 1.0,
        "judge_accept_rate": 1.0,
        "accepted": True,
        "verdict": "eligible_for_host_review",
    }
    report, _, _, calls = await _run_single_case(tmp_path / "citation", monkeypatch, json.dumps(citation_failure))
    case = report["cases"][0]["diagnostics"]
    assert case["trusted"]["contract"] is True
    assert case["trusted"]["citation_validity"] == 0.0
    assert case["trusted"]["citation_recall"] == 0.0
    assert case["trusted"]["judge_dimensions"]["groundedness"] is False
    assert case["trusted"]["accepted"] is False
    assert case["candidate_reported"]["observed_reference_recall"] == 1.0
    assert case["runtime_observed"]["model_calls"] == 3
    assert "citation_recall" not in case["candidate_reported"]
    assert "accepted" not in case["candidate_reported"]
    assert report["metrics"]["citation_recall"] == 0.0
    assert report["metrics"]["judge_accept_rate"] == 0.0
    assert len(calls) == 1


async def test_diagnostics_distinguish_timeout_parse_failure_and_legacy_missing_data(tmp_path, monkeypatch):
    timeout_payload = {
        "status": "error",
        "termination_reason": "timeout",
        "trace": [],
        "retrieval_calls": 0,
        "model_calls": 1,
        "observed_chunk_ids": [],
    }
    report, _, _, _ = await _run_single_case(tmp_path / "timeout", monkeypatch, json.dumps(timeout_payload))
    timeout_case = report["cases"][0]["diagnostics"]
    assert timeout_case["candidate_reported"]["termination_reason"] == "timeout"
    assert timeout_case["runtime_observed"]["execution"] == "completed"
    assert timeout_case["trusted"]["evaluation_error"] == "task_failure"

    report, _, _, _ = await _run_single_case(tmp_path / "parse", monkeypatch, "not json")
    parse_case = report["cases"][0]["diagnostics"]
    assert parse_case["candidate_reported"]["protocol"] == "invalid_json"
    assert parse_case["runtime_observed"]["execution"] == "completed"
    assert parse_case["trusted"]["evaluation_error"] == "task_failure"

    report, _, _, _ = await _run_single_case(tmp_path / "host-timeout", monkeypatch, "", exit_code=124)
    host_timeout = report["cases"][0]["diagnostics"]
    assert host_timeout["runtime_observed"]["execution"] == "timeout"
    assert host_timeout["runtime_observed"]["exit_code"] == 124
    assert host_timeout["trusted"]["evaluation_error"] == "task_failure"

    evaluator = Evaluator(settings(tmp_path / "legacy"), tmp_path / "legacy/session", archive(), object(), [])
    legacy_report = {
        "snapshot_digest": "a" * 64,
        "dataset_digest": "b" * 64,
        "metrics": {"faults": 0, "boundary_violations": 0},
        "cases": [{"case_id": "legacy", "accepted": False, "fault": False}],
    }
    comparison = evaluator.compare(legacy_report, legacy_report)
    assert comparison["diagnostics"]["candidate"][0]["trusted"]["evaluation_error"] is None
    assert comparison["diagnostics"]["candidate"][0]["candidate_reported"]["trace_available_in_report"] is False


async def test_development_feedback_never_contains_holdout_content(tmp_path, monkeypatch):
    config = settings(tmp_path)
    holdout = Path(config.evaluation.holdout_dataset)
    rows = json.loads(holdout.read_text())
    rows[0]["question"] = "HOLDOUT_PRIVATE_MARKER question"
    rows[0]["reference_answer"] = "HOLDOUT_PRIVATE_MARKER answer"
    holdout.write_text(json.dumps(rows))
    write_manifest(
        config.evaluation.benchmark_manifest,
        Path(config.evaluation.corpus_snapshot),
        config.evaluation.development_dataset,
        holdout,
    )
    output = {
        "status": "answered",
        "answer": "supported",
        "citations": ["ref-1"],
        "termination_reason": "submitted",
        "trace": [{"name": "search", "status": "ok"}],
        "observed_chunk_ids": ["ref-1"],
    }
    expected_corpus = corpus_identity(Path(config.evaluation.corpus_snapshot))

    class FakeSandbox:
        def __init__(self, *args, **kwargs):
            self.runtime_identity = {
                "corpus_digest": expected_corpus,
                "image_id": "image",
                "configuration_digest": "cfg",
            }
            self.gateway = type("Gateway", (), {"violations": 0, "faults": 0})()

        async def aexecute(self, command, **kwargs):
            from deepagents.backends.protocol import ExecuteResponse

            return ExecuteResponse(output=json.dumps(output), exit_code=0, truncated=False)

        def close(self):
            pass

    class Judge:
        async def ainvoke(self, messages):
            return AIMessage(content=json.dumps(dict.fromkeys(QUALITY, True)))

    monkeypatch.setattr("robotics_meta_harness.evaluation.evaluator.CandidateSandbox", FakeSandbox)
    evaluator = Evaluator(config, tmp_path / "session", archive(), Judge(), [])
    comparison, directory = await evaluator.development_evaluation(archive(content=b"candidate"))
    exported = json.dumps(comparison) + (directory / "report.json").read_text()
    assert "HOLDOUT_PRIVATE_MARKER" not in exported
    assert comparison["diagnostics"]["candidate"][0]["case_id"] == "development"
    assert all(
        "HOLDOUT_PRIVATE_MARKER" not in path.read_text(errors="ignore")
        for path in directory.rglob("*")
        if path.is_file()
    )


async def test_response_protocol_limits_and_citation_membership_are_shared(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SEED_SRC))
    from robotics_rag.agent import parse_answer

    corpus = fixture_corpus(tmp_path)
    with sqlite3.connect(corpus / "catalog.sqlite3") as database:
        database.execute("INSERT OR IGNORE INTO index_status VALUES ('unready-doc', 'indexing')")
        database.execute("INSERT OR IGNORE INTO items VALUES ('unready-id', 'unready-doc', 'text', 'not ready')")

    class Judge:
        async def ainvoke(self, messages):
            return AIMessage(content=json.dumps(dict.fromkeys(QUALITY, True)))

    task = RetrievalQATask(corpus, Judge())
    case = Case(
        case_id="case",
        question="question",
        reference_answer="supported",
        reference_chunk_ids=["ref-1"],
    )
    assert task.resolve_evidence({"citations": ["ref-1", "unready-id"]}).keys() == {"ref-1"}

    citations = [f"ref-{index}" for index in range(20)]
    payload = json.dumps({"status": "answered", "answer": "answer", "citations": citations})
    parsed = parse_answer(payload)
    result = {
        "case_id": "case",
        "group": "default",
        "contract": False,
        "accepted": False,
        "task_success": False,
        "fault": False,
        "error_category": None,
    }
    await task.measure(case, payload, result)
    assert parsed.citations == citations and result["contract"] is True

    too_many = json.dumps({"status": "answered", "answer": "answer", "citations": citations + ["ref-20"]})
    with pytest.raises(ValueError):
        parse_answer(too_many)
    with pytest.raises(CandidateTaskError):
        await task.measure(case, too_many, result)
    for bad in (
        {"status": "mystery", "answer": "answer", "citations": ["ref-1"]},
        {"status": "answered", "answer": "answer", "citations": ["ref-1", "ref-1"]},
        {"status": "answered", "answer": "answer", "citations": ["   "]},
        {"status": "answered", "answer": "answer", "citations": ["x" * 257]},
    ):
        encoded = json.dumps(bad)
        with pytest.raises(ValueError):
            parse_answer(encoded)
        with pytest.raises(CandidateTaskError):
            await task.measure(case, encoded, result)

    forged = json.dumps({"status": "answered", "answer": "answer", "citations": ["ref-1", "forged"]})
    forged_result = {
        "case_id": "case",
        "group": "default",
        "contract": False,
        "accepted": False,
        "task_success": False,
        "fault": False,
        "error_category": None,
    }
    await task.measure(case, forged, forged_result)
    assert forged_result["contract"] is True
    assert forged_result["citation_validity"] == 0.5
    assert forged_result["citation_quality"] is False
    assert forged_result["accepted"] is False

    valid = json.dumps({"status": "answered", "answer": "answer", "citations": ["ref-1"]})
    valid_result = {
        "case_id": "case",
        "group": "default",
        "contract": False,
        "accepted": False,
        "task_success": False,
        "fault": False,
        "error_category": None,
    }
    await task.measure(case, valid, valid_result)
    assert valid_result["contract"] and valid_result["citation_validity"] == 1.0
    assert valid_result["citation_recall"] == 1.0 and valid_result["accepted"] is True


def test_gate_supports_rrsi_noise_cost_regularization_and_darwinx_stable_pass_protection():
    from robotics_meta_harness.evaluation.config import EvaluationConfig

    default_cfg = EvaluationConfig(development_dataset="dev", holdout_dataset="holdout", judge_llm="judge")
    assert default_cfg.noise_band_sigma == 1.0
    assert default_cfg.max_relative_cost_growth == 0.25
    assert default_cfg.cost_gain_slope == 2.0
    assert default_cfg.max_stable_pass_regressions == 0

    config = EvaluationConfig(
        development_dataset="dev",
        holdout_dataset="holdout",
        judge_llm="judge",
        primary_metric="judge_accept_rate",
        max_relative_cost_growth=0.20,
        cost_gain_slope=1.0,
        max_stable_pass_regressions=0,
    )
    base = {
        "faults": 0,
        "task_success_rate": 1.0,
        "reliability": 1.0,
        "judge_accept_rate": 0.5,
        "input_tokens": 100,
        "output_tokens": 100,
    }
    # Within noise band (delta 0.05 <= noise_band 0.08): not eligible.
    assert (
        acceptance(base, {**base, "judge_accept_rate": 0.55}, config, noise_band=0.08, stable_pass_regressions=0)
        == "no_improvement"
    )
    # Above noise band with controlled cost (+25% tokens <= 0.20 + 1.0 * 0.10): eligible!
    assert (
        acceptance(
            base,
            {**base, "judge_accept_rate": 0.60, "input_tokens": 125, "output_tokens": 125},
            config,
            noise_band=0.08,
            stable_pass_regressions=0,
        )
        == "eligible_for_host_review"
    )
    # Excessive token explosion (+200% tokens > 0.30): rejected!
    assert (
        acceptance(
            base,
            {**base, "judge_accept_rate": 0.60, "input_tokens": 300, "output_tokens": 300},
            config,
            noise_band=0.08,
            stable_pass_regressions=0,
        )
        == "reject"
    )
    # Protected stable_pass regression (> 0): rejected!
    assert (
        acceptance(base, {**base, "judge_accept_rate": 0.70}, config, noise_band=0.0, stable_pass_regressions=1)
        == "reject"
    )
