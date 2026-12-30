# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real offline retrieval subprocess + trusted evaluation; process fixture is not Docker isolation evidence."""

import asyncio
import io
import json
import os
import shutil
import sqlite3
import sys
import tarfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from deepagents.backends.protocol import ExecuteResponse
from langchain_core.messages import AIMessage

from robotics_meta_harness.common.corpus import corpus_identity
from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.common.storage import digest
from robotics_meta_harness.evaluation.evaluator import QUALITY
from robotics_meta_harness.evaluation.evaluator import Evaluator
from robotics_meta_harness.evaluation.evaluator import RetrievalQATask
from robotics_meta_harness.meta.artifacts import extract_snapshot

from .test_boundaries import settings
from .test_boundaries import write_manifest

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "services"))
    from robotics_knowledge.infrastructure.local_index import SqliteIndexCatalog

    directory = tmp_path / "corpus"
    index = SqliteIndexCatalog(directory / "catalog.sqlite3")
    for item_id, text in (
        ("ref-1", "Calibration requires setting the encoder to zero."),
        ("ref-2", "Storage mode is unrelated."),
    ):
        index.put_item(
            {
                "id": item_id,
                "document_id": "d" * 64,
                "kind": "text",
                "text": text,
                "fingerprint": item_id,
                "occurrences": [
                    {
                        "chunk_id": item_id,
                        "section_id": "sec:1",
                        "subheading": "Calibration",
                        "sources": [{"pdf_page": 2}, {"pdf_page": 3}],
                    }
                ],
            },
            "fixture",
        )
    index.set_index_status("d" * 64, "ready")
    destination = tmp_path / "frozen"
    destination.mkdir()
    with sqlite3.connect(directory / "catalog.sqlite3") as source:
        with sqlite3.connect(destination / "catalog.sqlite3") as target:
            source.backup(target)
    with sqlite3.connect(destination / "catalog.sqlite3") as db:
        db.execute("PRAGMA journal_mode=DELETE")
    return destination


def test_catalog_connections_close_and_transactions_commit_or_roll_back(tmp_path, corpus, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "services"))
    from robotics_knowledge.infrastructure.local_catalog import LocalCatalog
    from robotics_knowledge.infrastructure.local_index import SqliteIndexCatalog

    opened = []
    original = sqlite3.connect

    def tracked(*args, **kwargs):
        connection = original(*args, **kwargs)
        opened.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", tracked)
    readonly = SqliteIndexCatalog(corpus / "catalog.sqlite3", read_only=True)
    assert readonly.one("SELECT status FROM index_status WHERE document_id=?", ("d" * 64,))["status"] == "ready"
    assert LocalCatalog(corpus / "catalog.sqlite3").ready_document_ids() == ["d" * 64]
    writable = SqliteIndexCatalog(tmp_path / "transactions.sqlite3")
    writable.execute("INSERT INTO index_status VALUES (?,?,?,?)", ("committed", "ready", None, 1))
    with pytest.raises(RuntimeError, match="rollback"):
        with writable.connect() as connection:
            connection.execute("INSERT INTO index_status VALUES (?,?,?,?)", ("rolled-back", "ready", None, 1))
            raise RuntimeError("rollback")
    assert writable.one("SELECT status FROM index_status WHERE document_id=?", ("committed",)) is not None
    assert writable.one("SELECT status FROM index_status WHERE document_id=?", ("rolled-back",)) is None
    assert opened
    for connection in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


def test_staging_and_evidence_close_sqlite_connections(tmp_path, corpus, monkeypatch):
    import importlib.util

    from robotics_meta_harness.evaluation.evaluator import RetrievalQATask

    spec = importlib.util.spec_from_file_location("stage_corpus", REPO / "scripts/robotics/stage_corpus.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    opened = []
    original = sqlite3.connect

    def tracked(*args, **kwargs):
        connection = original(*args, **kwargs)
        opened.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", tracked)
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"d" * 64: {"title": "Reviewed"}}))
    destination = tmp_path / "staged"
    module.stage(corpus, destination, documents=metadata)
    evidence = RetrievalQATask(destination, judge=None).resolve_evidence({"citations": ["ref-1"]})
    assert evidence["ref-1"]
    assert opened
    for connection in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


def test_host_stage_is_exclusive_and_independent(tmp_path, corpus):
    import importlib.util

    spec = importlib.util.spec_from_file_location("stage_corpus", REPO / "scripts/robotics/stage_corpus.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    destination = tmp_path / "staged"
    identity = module.stage(corpus, destination)
    assert identity == corpus_identity(destination)
    assert (destination / "catalog.sqlite3").stat().st_mode & 0o777 == 0o444
    with pytest.raises(FileExistsError):
        module.stage(corpus, destination)
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    (wheels / "reviewed.whl").write_bytes(b"fixture wheel")
    object_root = tmp_path / "objects"
    object_root.mkdir()
    (object_root / "diagram.png").write_bytes(b"reviewed image")
    packaged = tmp_path / "packaged"
    module.stage(corpus, packaged, wheels=wheels, objects=object_root)
    assert (packaged / "wheels/reviewed.whl").read_bytes() == b"fixture wheel"
    assert (packaged / "objects/diagram.png").read_bytes() == b"reviewed image"
    with pytest.raises(ValueError, match="must not overlap"):
        module.stage(corpus, object_root / "nested", objects=object_root)
    with sqlite3.connect(corpus / "catalog.sqlite3") as database:
        database.execute("UPDATE items SET text='mutated' WHERE id='ref-1'")
    assert identity == corpus_identity(destination)


def test_stage_reviewed_document_metadata_and_reject_symlinked_source(tmp_path, corpus, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("stage_corpus", REPO / "scripts/robotics/stage_corpus.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.syspath_prepend(str(REPO / "services"))
    from robotics_knowledge.infrastructure.local_catalog import LocalCatalog

    metadata = tmp_path / "reviewed.json"
    metadata.write_text(json.dumps({"d" * 64: {"title": "Reviewed title", "pages": 42}}))
    destination = tmp_path / "with-metadata"
    module.stage(corpus, destination, documents=metadata)
    document = LocalCatalog(destination / "catalog.sqlite3").document("d" * 64)
    assert document.title == "Reviewed title" and document.page_count == 42
    assert (destination / "documents.json").stat().st_mode & 0o777 == 0o444

    metadata.write_text(json.dumps([{"sha256": "d" * 64, "category": "repair", "pdf_path": "private.pdf"}]))
    indexed = tmp_path / "with-document-index"
    module.stage(corpus, indexed, documents=metadata)
    assert json.loads((indexed / "documents.json").read_bytes()) == {"d" * 64: {"category": "repair"}}

    metadata.write_text(json.dumps({"unknown": {"title": "Unrecognized"}}))
    with pytest.raises(ValueError, match="unknown document"):
        module.stage(corpus, tmp_path / "bad-metadata", documents=metadata)
    symlink_source = tmp_path / "symlink-source"
    symlink_source.mkdir()
    (symlink_source / "catalog.sqlite3").symlink_to(corpus / "catalog.sqlite3")
    with pytest.raises(ValueError, match="regular catalog"):
        module.stage(symlink_source, tmp_path / "bad-source")


def test_local_catalog_reads_real_occurrence_shape(corpus, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "services"))
    from robotics_knowledge.infrastructure.local_catalog import LocalCatalog

    catalog = LocalCatalog(corpus / "catalog.sqlite3")
    assert catalog.ready_document_ids() == ["d" * 64]
    sections = catalog.sections("d" * 64)
    assert len(sections) == 1 and sections[0].pages == [2, 3]
    assert sections[0].title == "Calibration"
    assert [chunk.content_id for chunk in catalog.chunks("d" * 64)] == ["ref-1", "ref-2"]


def test_corpus_identity_excludes_host_files_and_sqlite_sidecars(corpus):
    initial = corpus_identity(corpus)
    path = corpus / "catalog.sqlite3"
    assert len(initial) == 64
    (corpus / "catalog.sqlite3-wal").touch()
    with pytest.raises(BoundaryError, match="unsupported entry"):
        corpus_identity(corpus)
    (corpus / "catalog.sqlite3-wal").unlink()
    (corpus / "documents.json").symlink_to(path)
    with pytest.raises(BoundaryError, match="unsupported entry"):
        corpus_identity(corpus)


def test_dense_offline_retrieval_uses_existing_chroma_and_embedding(tmp_path, corpus, monkeypatch):
    import httpx
    from fastapi.testclient import TestClient

    monkeypatch.syspath_prepend(str(REPO / "services"))
    from robotics_knowledge.infrastructure.config import Settings
    from robotics_knowledge.infrastructure.local_index import ChromaVectorIndex
    from robotics_knowledge.interfaces.retrieval_api import create_app

    model = "fixture-embedding"
    vectors = ChromaVectorIndex(corpus / "chroma", model)
    vectors.upsert(
        "text",
        "ref-1",
        "Calibration requires setting the encoder to zero.",
        [1.0, 0.0],
        {"source_document_id": "d" * 64, "item_id": "ref-1"},
    )
    requests = []

    def embedding(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"data": [{"embedding": [1.0, 0.0]}]})

    for key, value in {
        "ROBOTICS_LOCAL_CATALOG": "true",
        "ROBOTICS_INDEX_DIR": str(corpus),
        "ROBOTICS_DATA_ROOT": str(corpus),
        "ROBOTICS_VECTOR_DIR": str(corpus / "chroma"),
        "ROBOTICS_EMBED_MODEL": model,
        "SILICONFLOW_API_KEY": "fixture",  # pragma: allowlist secret
        "SILICONFLOW_BASE_URL": "http://127.0.0.1:9/v1",
    }.items():
        monkeypatch.setenv(key, value)
    with TestClient(create_app(Settings.from_env(), transport=httpx.MockTransport(embedding))) as client:
        for ranking in ("dense", "hybrid"):
            response = client.post("/chunk-search", json={"query": "calibration", "ranking": ranking})
            assert response.status_code == 200
            assert response.json()["chunks"][0]["id"] == "ref-1"
    assert len(requests) == 2 and all(request["model"] == model for request in requests)


def test_dense_candidate_subprocess_copies_vectors_and_calls_embedding_gateway(tmp_path, corpus, monkeypatch):
    import httpx

    monkeypatch.syspath_prepend(str(REPO / "services"))
    from robotics_knowledge.infrastructure.local_index import ChromaVectorIndex

    from robotics_meta_harness.target.cli import start_local_retrieval
    from robotics_meta_harness.target.cli import stop

    model = "fixture-embedding"
    vectors = ChromaVectorIndex(corpus / "chroma", model)
    vectors.upsert(
        "text",
        "ref-1",
        "Calibration requires setting the encoder to zero.",
        [1.0, 0.0],
        {"source_document_id": "d" * 64, "item_id": "ref-1"},
    )
    for path in (corpus / "chroma").rglob("*"):
        path.chmod(0o555 if path.is_dir() else 0o444)
    (corpus / "chroma").chmod(0o555)
    observed = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            observed.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"data": [{"embedding": [1.0, 0.0]}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    provider = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=provider.serve_forever, daemon=True)
    thread.start()
    process = None
    try:
        monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{provider.server_port}/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "fixture")
        monkeypatch.setenv("META_EMBEDDING_MODEL", model)
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (REPO / "src", REPO / "services"))))
        scratch = tmp_path / "scratch"
        process, url = start_local_retrieval(corpus, scratch)
        with httpx.Client(trust_env=False) as client:
            response = client.post(url + "/chunk-search", json={"query": "calibration", "ranking": "dense"})
        assert response.status_code == 200 and response.json()["chunks"][0]["id"] == "ref-1"
        assert (scratch / "chroma").stat().st_mode & 0o777 == 0o700
        assert (scratch / "chroma/chroma.sqlite3").stat().st_mode & 0o777 == 0o600
        assert (corpus / "chroma/chroma.sqlite3").stat().st_mode & 0o777 == 0o444
        assert len(observed) == 1 and observed[0]["model"] == model
    finally:
        if process is not None:
            stop(process)
        provider.shutdown()
        provider.server_close()
        thread.join()
        for path in (corpus / "chroma", *(corpus / "chroma").rglob("*")):
            path.chmod(0o700 if path.is_dir() else 0o600)


def test_offline_image_endpoint_serves_only_staged_image_objects(corpus, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.syspath_prepend(str(REPO / "services"))
    from robotics_knowledge.infrastructure.config import Settings
    from robotics_knowledge.interfaces.retrieval_api import create_app

    # The frozen fixture uses DELETE journaling; immutable readers never see WAL writes.
    with sqlite3.connect(corpus / "catalog.sqlite3") as db:
        db.executemany(
            "INSERT INTO items (id,document_id,kind,text,occurrences,image_key,fingerprint,generation) "
            "VALUES (?,?,'image','diagram','[]',?,?,'fixture')",
            [
                (f"image-{name}", "d" * 64, f"diagrams/{key}.png", name)
                for name, key in (("1", "example"), ("missing", "missing"))
            ],
        )
    image = corpus / "objects/diagrams/example.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"fixture image")
    for key, value in {
        "ROBOTICS_LOCAL_CATALOG": "true",
        "ROBOTICS_INDEX_DIR": str(corpus),
        "ROBOTICS_DATA_ROOT": str(corpus),
        "SILICONFLOW_API_KEY": "",
    }.items():
        monkeypatch.setenv(key, value)
    with TestClient(create_app(Settings.from_env())) as client:
        response = client.get("/images/image-1")
        assert response.status_code == 200 and response.content == b"fixture image"
        assert response.headers["content-type"] == "image/png"
        assert client.get("/images/image-missing").status_code == 404


def test_dense_offline_index_fails_closed_for_missing_or_mismatched_collection(tmp_path, monkeypatch):
    import chromadb.errors

    monkeypatch.syspath_prepend(str(REPO / "services"))
    from robotics_knowledge.infrastructure.local_index import ChromaVectorIndex

    with pytest.raises(RuntimeError, match="unavailable"):
        ChromaVectorIndex(tmp_path / "missing", "model", existing=True)
    path = tmp_path / "chroma"
    vectors = ChromaVectorIndex(path, "model")
    with pytest.raises(RuntimeError, match="different embedding model"):
        ChromaVectorIndex(path, "other-model", existing=True)
    vectors.chroma.delete_collection("robotics_image")
    with pytest.raises(chromadb.errors.NotFoundError):
        ChromaVectorIndex(path, "model", existing=True)
    assert "robotics_image" not in {collection.name for collection in vectors.chroma.list_collections()}


def test_citations_can_change_id_but_not_source_text(corpus):
    task = RetrievalQATask(corpus, judge=None)
    answer = {
        "citations": ["new-id", "bogus", "ref-2"],
        "citation_evidence": {
            "new-id": {"source_id": "ref-1", "excerpt": "encoder to zero"},
            "bogus": {"source_id": "ref-1", "excerpt": "encoder to 100"},
        },
    }
    evidence = task.resolve_evidence(answer)
    assert evidence["new-id"] == ("ref-1", "encoder to zero")
    assert "bogus" not in evidence and evidence["ref-2"][0] == "ref-2"


def archived_target(tmp_path, label, changed):
    candidate = tmp_path / label
    (candidate / "services/retrieval").mkdir(parents=True)
    shutil.copy2(REPO / "services/retrieval/app.py", candidate / "services/retrieval/app.py")
    shutil.copytree(
        REPO / "services/robotics_knowledge",
        candidate / "services/robotics_knowledge",
        ignore=shutil.ignore_patterns("__pycache__", ".venv"),
    )
    ranking = candidate / "services/robotics_knowledge/infrastructure/local_index.py"
    # Introduce a concrete BM25 ranking/query change in the frozen retrieval implementation.
    if not changed:
        source = ranking.read_text()
        assert "terms = list(dict.fromkeys(tokenize(query)))[:64]" in source
        ranking.write_text(source.replace("terms = list(dict.fromkeys(tokenize(query)))[:64]", "terms = ['storage']"))
    (candidate / "task.py").write_text("""
import contextlib
import json
import os
import sys
from pathlib import Path
import httpx
from robotics_meta_harness.target.cli import start_local_retrieval, stop
payload = json.load(sys.stdin)
process, base_url = start_local_retrieval(
    Path(os.environ['META_CORPUS_ROOT']), Path(os.environ['META_RETRIEVAL_SCRATCH'])
)
try:
    result = httpx.post(base_url + '/chunk-search', json={'query': payload['question'], 'top_k': 1}).json()
    chunk = result['chunks'][0]
    print(json.dumps({'status': 'answered', 'answer': chunk['text'], 'citations': [chunk['id']], 'tool_calls': 1}))
finally:
    stop(process)
""")
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as archive:
        for item in sorted(candidate.rglob("*")):
            archive.add(item, arcname=item.relative_to(candidate), recursive=False)
    return output.getvalue()


async def test_candidate_retrieval_change_is_visible_to_frozen_evaluation(tmp_path, corpus, monkeypatch):
    config = settings(tmp_path)
    config.evaluation.corpus_snapshot = str(corpus)
    config.evaluation.command = "python task.py"
    config.evaluation.non_regression_metrics = {}
    dev = Path(config.evaluation.development_dataset)
    dev.write_text(
        json.dumps(
            [
                {
                    "case_id": "dev",
                    "question": "What does calibration require?",
                    "reference_answer": "Setting encoder to zero",
                    "reference_chunk_ids": ["ref-1"],
                }
            ]
        )
    )
    write_manifest(
        config.evaluation.benchmark_manifest,
        corpus,
        dev,
        config.evaluation.holdout_dataset,
    )
    expected_corpus = corpus_identity(corpus)
    copies = []

    class ProcessSandbox:
        def __init__(self, root, snapshot, config, *, target, journal, role):
            assert target.retrieval_url is None and role == "evaluation"
            self.root = root
            root.mkdir()
            extract_snapshot(snapshot, root, 50_000_000)
            copies.append(root)
            self.runtime_identity = {
                "image_id": "fixture",
                "configuration_digest": "fixture",
                "corpus_digest": expected_corpus,
            }
            self.gateway = SimpleNamespace(violations=0, faults=0)

        async def aexecute(self, command, *, timeout, input_data):
            assert command.startswith("python task.py ")
            assert set(json.loads(input_data)) == {"question"}
            env = {
                "PATH": os.environ["PATH"],
                "HOME": str(self.root),
                "PYTHONDONTWRITEBYTECODE": "1",
                "META_CORPUS_ROOT": str(corpus),
                "META_RETRIEVAL_SCRATCH": str(self.root / "scratch"),
                "PYTHONPATH": os.pathsep.join(map(str, (self.root / "services", REPO / "src"))),
            }
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "task.py",
                cwd=self.root,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, _ = await asyncio.wait_for(process.communicate(input_data), timeout=30)
            assert process.returncode == 0
            return ExecuteResponse(output=out.decode(), exit_code=process.returncode)

        def close(self):
            pass

    class Judge:
        async def ainvoke(self, messages):
            item = json.loads(messages[-1].content)
            assert item["evidence"]
            expected = "encoder to zero" in item["answer"] and "encoder to zero" in item["evidence"][0]["text"]
            return AIMessage(content=json.dumps(dict.fromkeys(QUALITY, expected)))

    monkeypatch.setattr("robotics_meta_harness.evaluation.evaluator.CandidateSandbox", ProcessSandbox)
    baseline = archived_target(tmp_path, "baseline-source", changed=False)
    candidate = archived_target(tmp_path, "changed-source", changed=True)
    evaluator = Evaluator(config, tmp_path / "run", baseline, Judge(), [])
    comparison, directory = await evaluator.development_evaluation(candidate)
    assert comparison["baseline"]["judge_accept_rate"] == 0.0
    assert comparison["candidate"]["judge_accept_rate"] == 1.0
    assert comparison["candidate"]["citation_recall"] == 1.0
    assert comparison["verdict"] == "eligible_for_host_review"
    assert comparison["snapshot_digest"] == digest((directory / "candidate.tar").read_bytes()) == digest(candidate)
    assert len(set(copies)) == 2 and corpus_identity(corpus) == expected_corpus
    with sqlite3.connect(corpus / "catalog.sqlite3") as database:
        database.execute("UPDATE items SET text='changed after staging' WHERE id='ref-1'")
    with pytest.raises(BoundaryError, match="corpus.*(mismatch|changed)"):
        await evaluator.run(candidate)


async def test_actual_target_cli_uses_candidate_local_retrieval(tmp_path, corpus):
    requests = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            if len(requests) == 1:

                def names(value):
                    if isinstance(value, dict):
                        for key, item in value.items():
                            if key == "name" and isinstance(item, str):
                                yield item
                            yield from names(item)
                    elif isinstance(value, list):
                        for item in value:
                            yield from names(item)

                tool_name = next(name for name in names(body["tools"]) if name.endswith("search_chunks_hybrid"))
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": json.dumps({"query": "calibration encoder", "top_k": 1}),
                            },
                        }
                    ],
                }
                finish = "tool_calls"
            else:
                message = {
                    "role": "assistant",
                    "content": json.dumps({"status": "answered", "answer": "encoder to zero", "citations": ["ref-1"]}),
                }
                finish = "stop"
            payload = json.dumps(
                {
                    "id": "mock-response",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "target-test",
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    provider = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=provider.serve_forever, daemon=True)
    thread.start()
    try:
        env = {
            **os.environ,
            "TARGET_MODEL": "target-test",
            "OPENAI_API_KEY": "dummy",  # pragma: allowlist secret
            "OPENAI_BASE_URL": f"http://127.0.0.1:{provider.server_port}/v1",
            "META_CORPUS_ROOT": str(corpus),
            "META_RETRIEVAL_SCRATCH": str(tmp_path / "scratch"),
            "PYTHONPATH": os.pathsep.join(map(str, (REPO / "src", REPO / "services"))),
            "NO_PROXY": "*",
            "no_proxy": "*",
        }
        env.pop("ALL_PROXY", None)
        env.pop("all_proxy", None)
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "robotics_meta_harness.target.cli",
            "--local-retrieval",
            cwd=REPO,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        output, error = await asyncio.wait_for(
            process.communicate(b'{"question":"What does calibration require?"}\n'), 60
        )
        assert process.returncode == 0, error.decode()[-4000:]
        answer = json.loads(output)
        assert answer["status"] == "answered" and answer["citations"] == ["ref-1"]
        assert len(requests) == 2
        assert any("encoder to zero" in str(message.get("content")) for message in requests[1]["messages"])
    finally:
        provider.shutdown()
        provider.server_close()
        thread.join()


async def test_candidate_dependency_lock_installs_same_offline_wheel_in_clean_environments(tmp_path, corpus):
    if shutil.which("uv") is None:
        pytest.skip("offline dependency reconstruction requires uv")
    wheels = corpus / "wheels"
    wheels.mkdir()
    distribution = "trial_dependency-1.0.dist-info"
    wheel = wheels / "trial_dependency-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("trial_dependency.py", "VALUE = 'locked wheel'\n")
        archive.writestr(f"{distribution}/METADATA", "Metadata-Version: 2.1\nName: trial-dependency\nVersion: 1.0\n")
        archive.writestr(f"{distribution}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        archive.writestr(f"{distribution}/RECORD", "")
    checksum = digest(wheel.read_bytes())
    for name in ("coding", "evaluation"):
        root = tmp_path / name
        package = root / "src/robotics_meta_harness/target"
        package.mkdir(parents=True)
        for directory in (package, *list(package.parents)[:2]):
            (directory / "__init__.py").touch()
        (package / "cli.py").write_text("import trial_dependency\nprint(trial_dependency.VALUE)\n")
        (root / "requirements.candidate.txt").write_text(f"trial-dependency==1.0 --hash=sha256:{checksum}\n")
        env = {
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            "HOME": str(root),
            "META_CORPUS_ROOT": str(corpus),
            "META_DEPENDENCY_SCRATCH": str(root / "dependencies"),
        }
        proc = await asyncio.create_subprocess_exec(
            "bash",
            str(REPO / "scripts/robotics/run_candidate.sh"),
            cwd=root,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=30)
        assert proc.returncode == 0 and stdout.strip() == b"locked wheel"
        assert list((root / "dependencies").glob("*/trial_dependency.py"))
