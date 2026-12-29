# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import json
import subprocess
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import AIMessage

from robotics_meta_harness.meta_harness.artifacts import BoundaryError
from robotics_meta_harness.meta_harness.artifacts import Journal
from robotics_meta_harness.meta_harness.artifacts import extract_snapshot
from robotics_meta_harness.meta_harness.artifacts import git_snapshot
from robotics_meta_harness.meta_harness.artifacts import write_new
from robotics_meta_harness.meta_harness.bootstrap import prepare_imports
from robotics_meta_harness.meta_harness.config import MetaHarnessConfig
from robotics_meta_harness.meta_harness.config import SandboxConfig
from robotics_meta_harness.meta_harness.config import SessionRequest
from robotics_meta_harness.meta_harness.evaluation import Evaluator
from robotics_meta_harness.meta_harness.evaluation import acceptance
from robotics_meta_harness.meta_harness.evaluation import load_cases
from robotics_meta_harness.meta_harness.gateway import Gateway
from robotics_meta_harness.meta_harness.runtime import CodingSession
from robotics_meta_harness.meta_harness.sandbox import CandidateSandbox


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


def settings(tmp_path):
    for name in ("dev", "holdout"):
        (tmp_path / f"{name}.json").write_text(
            json.dumps(
                [
                    {
                        "case_id": name,
                        "question": f"{name} question",
                        "reference_answer": "supported",
                        "reference_chunk_ids": ["ref-1"],
                    }
                ]
            )
        )
    return MetaHarnessConfig(
        llm="meta",
        repository=str(tmp_path),
        sessions_root=str(tmp_path / "sessions"),
        target={
            "model": "pinned-target-revision",
            "base_url": "http://provider.invalid/v1",
            "api_key": "not-a-real-test-value",  # pragma: allowlist secret
        },
        evaluation={
            "development_dataset": str(tmp_path / "dev.json"),
            "holdout_dataset": str(tmp_path / "holdout.json"),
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
        "robotics_meta_harness.meta_harness.gateway.httpx.Client",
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
    frozen = session.freeze_evaluation()
    assert Path(frozen.evaluation.holdout_dataset).read_bytes() == (tmp_path / "holdout.json").read_bytes()
    (tmp_path / "holdout.json").write_text("[]")
    with pytest.raises(BoundaryError, match="dataset changed"):
        session.freeze_evaluation()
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
            rows[-1]["question"] = " DEV   QUESTION "
    elif invalid == "blank_question":
        rows[0]["question"] = "   "
    else:
        rows[0]["reference_chunk_ids"] = ["   "]
    path.write_text(json.dumps(rows))
    with pytest.raises((BoundaryError, ValueError)):
        load_cases(str(path))


def test_candidate_workspace_packages_resolve_to_candidate_sources(tmp_path):
    project = tmp_path / "repo/sources/example"
    (project / "src").mkdir(parents=True)
    (project / "src/__init__.py").write_text("VALUE = 'candidate'\n")
    (project / "pyproject.toml").write_text('[tool.setuptools.package-dir]\nexample_package = "src"\n')
    prepare_imports(tmp_path / "repo", tmp_path / "imports")
    assert (tmp_path / "imports/example_package").resolve() == project / "src"
    assert "candidate" in (tmp_path / "imports/example_package/__init__.py").read_text()


def test_candidate_workspace_packages_resolve_with_symlinked_root_and_reject_escape(tmp_path):
    repository = tmp_path / "data/repo"
    project = repository / "sources/example"
    (project / "src").mkdir(parents=True)
    (project / "pyproject.toml").write_text('[tool.setuptools.package-dir]\nexample_package = "src"\n')
    external = tmp_path / "outside"
    external.mkdir()
    (project / "external").symlink_to(external, target_is_directory=True)
    (project / "pyproject.toml").write_text(
        '[tool.setuptools.package-dir]\nexample_package = "src"\nexternal_package = "external"\n'
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "repo").symlink_to(repository, target_is_directory=True)
    prepare_imports(workspace / "repo", tmp_path / "imports")
    assert (tmp_path / "imports/example_package").resolve() == project / "src"
    assert not (tmp_path / "imports/external_package").exists()


def test_acceptance_uses_host_configured_objective_and_non_regression():
    from robotics_meta_harness.meta_harness.config import EvaluationConfig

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

    class FakeSandbox:
        def __init__(self, root, snapshot, config, *, target, journal, role):
            assert role == "evaluation"
            snapshots.append(snapshot)
            self.gateway = CaseGateway()

        async def aexecute(self, command, **kwargs):
            from deepagents.backends.protocol import ExecuteResponse

            commands.append(command)
            inputs.append(json.loads(kwargs["input_data"]))
            answer = {"answer": "supported", "citations": ["ref-1"]}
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

    monkeypatch.setattr("robotics_meta_harness.meta_harness.evaluation.CandidateSandbox", FakeSandbox)
    evaluator = Evaluator(config, tmp_path / "session", archive(), Judge(), ["not-a-real-test-value"])
    report, directory = await evaluator.run(archive(content=b"candidate"))
    assert report["metrics"]["faults"] == int(target_fault == "late_access_fault")
    assert report["metrics"]["judge_accept_rate"] == 0.0  # No verified evidence in this unit fixture.
    assert report["metrics"]["recovered_provider_errors"] == int(target_fault == "recovered")
    assert bool(judge_responses) == (target_fault not in {"invalid_contract", "truncated"})
    assert inputs == [{"question": "dev question"}]
    assert "dev question" not in commands[0]
    assert snapshots == [archive(content=b"candidate")]
    trace = (directory / "case-000000/trace.jsonl").read_text()
    assert "dev question" not in trace and "supported" not in trace

    if target_fault is None:

        class BrokenJudge:
            async def ainvoke(self, messages):
                return AIMessage(content="invalid protocol")

        evaluator.task.judge = BrokenJudge()
        report, _ = await evaluator.run(archive())
        assert report["metrics"]["faults"] == report["metrics"]["case_count"] == 1
        assert report["cases"][0]["error_category"] == "evaluation_error"
