# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real control API/lease tests with a scripted Docker transport, NOT container isolation evidence."""

import base64
import json
import socket
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from robotics_meta_harness.meta_harness.artifacts import BoundaryError
from robotics_meta_harness.meta_harness.artifacts import Journal
from robotics_meta_harness.meta_harness.artifacts import digest
from robotics_meta_harness.meta_harness.config import SandboxConfig
from robotics_meta_harness.meta_harness.config import TargetAccess
from robotics_meta_harness.meta_harness.sandbox import CandidateSandbox
from robotics_meta_harness.meta_harness.sandbox import ServiceClient
from robotics_meta_harness.sandbox_service.config import PoolConfig
from robotics_meta_harness.sandbox_service.pool import CAPABILITIES
from robotics_meta_harness.sandbox_service.pool import DockerDriver
from robotics_meta_harness.sandbox_service.pool import WorkerPool
from robotics_meta_harness.sandbox_service.server import create_server

from .test_boundaries import archive


class ScriptedDocker:
    def __init__(self):
        self.starts = []
        self.workers = {}
        self.calls = []
        self.fail_reset = False
        self.started = threading.Event()
        self.cancelled = threading.Event()

    def image_id(self, image):
        return "sha256:reviewed-test-runtime"

    def exists(self, name):
        return name in self.workers

    def start(self, slot, *args):
        self.starts.append(slot["container"])
        self.workers[slot["container"]] = {}

    def verify(self, *args):
        pass

    def remove(self, slot):
        del self.workers[slot["container"]]

    def control(self, slot, request, payload=b""):
        self.calls.append((slot["id"], request.copy()))
        state = self.workers[slot["container"]]
        if request["action"] == "reset":
            if self.fail_reset:
                raise BoundaryError("reset verification failed")
            state.clear()
        elif request["action"] == "initialize":
            state.update(snapshot=payload, uid=request["uid"])
        elif request["action"] == "snapshot":
            return {"ok": True}, state["snapshot"]
        elif request["action"] == "cancel":
            self.cancelled.set()
        elif request["action"] == "execute":
            command = request["command"]
            if command == "write-candidate":
                state["snapshot"] = archive(content=b"candidate source")
            if command == "wait-until-cancelled":
                self.started.set()
                assert self.cancelled.wait(timeout=5)
                return {"exit_code": 124, "truncated": False}, b"cancelled"
            return {"exit_code": 0, "truncated": False}, b"complete scripted output"
        return {"ok": True}, b""


@pytest.fixture
def running_service():
    with tempfile.TemporaryDirectory(prefix="sb-unit-") as directory:
        config = PoolConfig(root=directory)
        driver = ScriptedDocker()
        pool = WorkerPool(config, driver)
        server = create_server(pool)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield pool, driver, SandboxConfig(service_socket=str(Path(directory) / "control.sock"))
        finally:
            server.shutdown()
            server.server_close()
            pool.close(destroy=True)
            thread.join()


def test_service_prewarms_once_and_reuses_workers_across_cases_and_sessions(tmp_path, running_service):
    pool, docker, config = running_service
    assert len(docker.starts) == 2
    identities = []
    for index in range(4):
        sandbox = CandidateSandbox(tmp_path / f"case-{index}", archive(), config, role="evaluation")
        identities.append(sandbox.runtime_identity)
        assert sandbox.execute("test-command").exit_code == 0
        sandbox.close()
    assert len(docker.starts) == 2  # No docker run/restart on any task path.
    assert len({identity["worker_id"] for identity in identities}) == 1
    assert all(s["lease"] is None for s in pool.state["workers"])
    assert sum(request["action"] == "reset" for _, request in docker.calls) == 6


def test_coding_close_preserves_candidate_and_resume_rebinds_same_lease(tmp_path, running_service):
    pool, docker, config = running_service
    root = tmp_path / "coding"
    target = TargetAccess(model="pinned-revision", base_url="http://127.0.0.1:9/v1")
    first = CandidateSandbox(root, archive(), config, target=target)
    identity = first.runtime_identity
    lease = first.id
    assert first.execute("write-candidate").exit_code == 0
    first.close()
    assert pool.status()["workers"][0]["attached"] is False
    token = next(s for s in pool.state["workers"] if s["lease"] and s["lease"]["id"] == lease)["lease"]["gateway_token"]
    second = CandidateSandbox(root, archive(), config, target=target, resume=True)
    assert second.id == lease and second.runtime_identity == identity
    assert (
        next(s for s in pool.state["workers"] if s["lease"] and s["lease"]["id"] == lease)["lease"]["gateway_token"]
        == token
    )  # Persistent candidate services keep their lease-scoped gateway token across resume.
    assert second.snapshot() == archive(content=b"candidate source")
    second.close()
    assert len(docker.starts) == 2
    ServiceClient(config.service_socket).request("/discard", {"lease_id": lease, "discard": True})
    replacement = CandidateSandbox(tmp_path / "next-session", archive(), config)
    assert replacement.id != lease and replacement.runtime_identity["worker_id"] == identity["worker_id"]
    replacement.close()
    assert len(docker.starts) == 2


def test_pool_capacity_does_not_create_containers_on_demand(tmp_path, running_service):
    _pool, docker, config = running_service
    first = CandidateSandbox(tmp_path / "coding", archive(), config)
    with pytest.raises(BoundaryError):
        CandidateSandbox(tmp_path / "another", archive(), config)
    first.close()  # Pause retains the lease, NOT permission to overwrite the workspace.
    with pytest.raises(BoundaryError):
        CandidateSandbox(tmp_path / "another", archive(), config)
    evaluator = CandidateSandbox(tmp_path / "evaluation", archive(), config, role="evaluation")
    evaluator.close()
    assert len(docker.starts) == 2


def test_attachment_exclusivity_and_stale_clients_cannot_control_resumed_lease(tmp_path, running_service):
    _pool, _docker, config = running_service
    root = tmp_path / "coding"
    first = CandidateSandbox(root, archive(), config)
    stale = first.lease.copy()
    with pytest.raises(BoundaryError):
        CandidateSandbox(root, archive(), config, resume=True)
    first.close()
    second = CandidateSandbox(root, archive(), config, resume=True)
    client = ServiceClient(config.service_socket)
    with pytest.raises(BoundaryError):
        client.request(
            "/execute",
            {
                "lease_id": stale["lease_id"],
                "attachment": stale["attachment"],
                "command": "must not execute",
                "timeout": 1,
            },
        )
    second.close()


def test_cancel_can_interrupt_a_command_while_its_worker_operation_lock_is_held(tmp_path, running_service):
    _pool, docker, config = running_service
    sandbox = CandidateSandbox(tmp_path / "coding", archive(), config)
    with ThreadPoolExecutor(max_workers=2) as executor:
        command = executor.submit(sandbox.execute, "wait-until-cancelled")
        assert docker.started.wait(timeout=5)
        sandbox._request("/cancel")
        assert command.result(timeout=5).exit_code == 124
    sandbox.close()


def test_reset_failure_quarantines_worker_instead_of_reusing_dirty_state(tmp_path, running_service):
    pool, docker, config = running_service
    first = CandidateSandbox(tmp_path / "case", archive(), config, role="evaluation")
    docker.fail_reset = True
    with pytest.raises(BoundaryError):
        first.close()
    assert not next(s for s in pool.state["workers"] if s["role"] == "evaluation")["healthy"]
    with pytest.raises(BoundaryError):
        CandidateSandbox(tmp_path / "next-case", archive(), config, role="evaluation")
    docker.fail_reset = False
    ServiceClient(config.service_socket).request("/discard", {"lease_id": first.id, "discard": True})
    recovered = CandidateSandbox(tmp_path / "recovered", archive(), config, role="evaluation")
    recovered.close()
    assert len(docker.starts) == 2


def test_explicit_discard_replaces_a_worker_whose_helper_cannot_reset(tmp_path, running_service):
    pool, docker, config = running_service
    sandbox = CandidateSandbox(tmp_path / "case", archive(), config, role="evaluation")
    docker.fail_reset = True
    with pytest.raises(BoundaryError):
        sandbox.close()
    docker.fail_reset = False
    real_control = docker.control
    failures = 1

    def control(slot, request, payload=b""):
        nonlocal failures
        if request["action"] == "reset" and failures:
            failures -= 1
            raise BoundaryError("broken helper")
        return real_control(slot, request, payload)

    docker.control = control
    client = ServiceClient(config.service_socket)
    # The first reset fails; explicit discard removes/recreates the worker, then reset succeeds.
    client.request("/discard", {"lease_id": sandbox.id, "discard": True})
    assert len(docker.starts) == 3
    recovered = CandidateSandbox(tmp_path / "next", archive(), config, role="evaluation")
    recovered.close()
    assert len(docker.starts) == 3


def test_service_rejects_unsafe_archives_and_arbitrary_docker_settings(running_service):
    pool, docker, config = running_service
    client = ServiceClient(config.service_socket)
    payload = {"key": "0" * 64, "role": "evaluation", "snapshot": base64.b64encode(archive("../escape")).decode()}
    with pytest.raises(BoundaryError):
        client.request("/open", payload)
    payload["snapshot"] = base64.b64encode(archive()).decode()
    for key, value in (("image", "other-image"), ("mounts", ["/"]), ("privileged", True)):
        with pytest.raises(BoundaryError):
            client.request("/open", {**payload, key: value})
    assert all(s["lease"] is None for s in pool.state["workers"])
    assert len(docker.starts) == 2


def test_service_socket_private_owner_and_client_refuses_world_access(running_service):
    _pool, _docker, config = running_service
    path = Path(config.service_socket)
    assert path.stat().st_mode & 0o777 == 0o600
    path.chmod(0o666)
    try:
        with pytest.raises(BoundaryError, match="private"):
            ServiceClient(str(path))
    finally:
        path.chmod(0o600)


def test_service_bridge_reaches_only_current_host_gateway_and_preserves_pinning(tmp_path, running_service):
    pool, _docker, config = running_service
    target = TargetAccess(model="pinned-revision", base_url="http://127.0.0.1:9/v1", api_key="PRIVATE_KEY")
    sandbox = CandidateSandbox(
        tmp_path / "coding",
        archive(),
        config,
        target=target,
        journal=Journal(tmp_path / "gateway.jsonl", ["PRIVATE_KEY"]),
    )
    socket = pool.root / sandbox.runtime_identity["worker_id"] / "http.sock"
    token = next(s for s in pool.state["workers"] if s["lease"] and s["lease"]["id"] == sandbox.id)["lease"][
        "gateway_token"
    ]
    with httpx.Client(transport=httpx.HTTPTransport(uds=str(socket))) as client:
        assert client.post("http://worker/model/v1/responses", json={"model": "different-model"}).status_code == 403
        result = client.post(f"http://worker/{token}/model/v1/responses", json={"model": "different-model"})
    assert result.status_code == 403 and sandbox.gateway.violations == 1
    sandbox.close()
    with httpx.Client(transport=httpx.HTTPTransport(uds=str(socket))) as client:
        assert client.get(f"http://worker/{token}/retrieval/health").status_code == 403


def test_idle_worker_connection_does_not_block_detach_or_fixture_shutdown(tmp_path, running_service):
    pool, _docker, config = running_service
    sandbox = CandidateSandbox(tmp_path / "coding", archive(), config)
    bridge_socket = pool.root / sandbox.runtime_identity["worker_id"] / "http.sock"
    idle = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    idle.connect(str(bridge_socket))
    try:
        sandbox.close()  # No request bytes were sent; an idle socket is not in-flight gateway work.
    finally:
        idle.close()


def test_control_plane_restart_keeps_containers_volumes_and_candidate_identity(tmp_path):
    with tempfile.TemporaryDirectory(prefix="sb-restart-") as directory:
        config = PoolConfig(root=directory)
        docker = ScriptedDocker()
        first = WorkerPool(config, docker)
        lease = first.open(digest(b"session"), "coding", archive())
        first.operation(lease["lease_id"], lease["attachment"], "execute", command="write-candidate", timeout=1)
        first.detach(lease["lease_id"], lease["attachment"])
        first.close()
        second = WorkerPool(config, docker)
        try:
            resumed = second.open(digest(b"session"), "coding", archive())
            assert resumed["lease_id"] == lease["lease_id"] and resumed["worker_id"] == lease["worker_id"]
            _, snapshot = second.operation(resumed["lease_id"], resumed["attachment"], "snapshot")
            assert snapshot == archive(content=b"candidate source") and len(docker.starts) == 2
            with pytest.raises(BoundaryError, match="another process"):
                WorkerPool(config, docker)
        finally:
            second.close(destroy=True)


def _inspect_policy(tmp_path):
    gateway = tmp_path / "gateway"
    return [
        {
            "Name": "/controlled-worker",
            "State": {"Running": True},
            "Image": "sha256:reviewed",
            "Config": {"Labels": {"robotics.sandbox.pool": "pool-id"}},
            "HostConfig": {
                "Privileged": False,
                "ReadonlyRootfs": True,
                "NetworkMode": "none",
                "PidMode": "",
                "IpcMode": "private",
                "CapAdd": [f"CAP_{cap}" for cap in sorted(CAPABILITIES)],
                "CapDrop": ["ALL"],
                "SecurityOpt": ["no-new-privileges:true"],
                "Memory": PoolConfig().memory_mb * 1024 * 1024,
                "PidsLimit": PoolConfig().max_processes,
                "Devices": [],
                "DeviceRequests": None,
            },
            "Mounts": [
                {"Destination": "/data", "Type": "volume", "RW": True, "Name": "controlled-data"},
                {"Destination": "/gateway", "Type": "bind", "RW": False, "Source": str(gateway)},
            ],
        }
    ]


def test_docker_verification_rejects_mutated_isolation_policy(tmp_path):
    driver = object.__new__(DockerDriver)
    payload = _inspect_policy(tmp_path)
    driver.call = lambda *args, **kwargs: json.dumps(payload).encode()
    slot = {"container": "controlled-worker", "volume": "controlled-data"}
    driver.verify(slot, PoolConfig(), "sha256:reviewed", "pool-id", tmp_path / "gateway")
    mutations = [
        lambda item: item["HostConfig"].update(Privileged=True),
        lambda item: item["HostConfig"].update(NetworkMode="bridge"),
        lambda item: item["Mounts"].append(
            {"Destination": "/docker.sock", "Type": "bind", "RW": True, "Source": "/var/run/docker.sock"}
        ),
        lambda item: item["HostConfig"]["CapAdd"].append("CAP_SYS_ADMIN"),
        lambda item: item["Config"]["Labels"].update({"robotics.sandbox.pool": "another-pool"}),
    ]
    for mutate in mutations:
        changed = json.loads(json.dumps(payload))
        mutate(changed[0])
        driver.call = lambda *args, **kwargs: json.dumps(changed).encode()
        with pytest.raises(BoundaryError, match="isolation policy"):
            driver.verify(slot, PoolConfig(), "sha256:reviewed", "pool-id", tmp_path / "gateway")


@pytest.mark.parametrize(
    "arguments,stderr,category",
    [
        (["context", "inspect"], b"context failure", "local context"),
        (["info"], b"permission denied", "socket permissions"),
        (["image", "inspect", "runtime:local"], b"No such image: runtime:local", "image is missing locally"),
        (["image", "inspect", "runtime:local"], b"daemon unavailable", "image inspection failed"),
        (["run", "-d"], b"runtime rejected", "isolation/resource policy"),
        (["exec", "worker"], b"helper failed", "helper execution failed"),
    ],
)
def test_docker_failures_identify_the_stage_without_exposing_stderr(monkeypatch, arguments, stderr, category):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1, stdout=b"", stderr=stderr + b" PRIVATE_TEST_CREDENTIAL")

    monkeypatch.setattr("robotics_meta_harness.sandbox_service.pool.subprocess.run", run)
    driver = object.__new__(DockerDriver)
    with pytest.raises(BoundaryError, match=category) as failure:
        driver.call(arguments)
    assert "PRIVATE_TEST_CREDENTIAL" not in str(failure.value)
    assert calls == [["docker", *arguments]]  # Failure never pulls images, retries, or weakens isolation.


@pytest.mark.parametrize("error", [OSError("private transport detail"), subprocess.TimeoutExpired("docker", 1)])
def test_docker_transport_failures_keep_stage_and_hide_details(monkeypatch, error):
    def run(*args, **kwargs):
        raise error

    monkeypatch.setattr("robotics_meta_harness.sandbox_service.pool.subprocess.run", run)
    driver = object.__new__(DockerDriver)
    with pytest.raises(BoundaryError, match="image inspection failed.*transport error") as failure:
        driver.call(["image", "inspect", "runtime:local"])
    assert "private transport detail" not in str(failure.value)


def test_missing_runtime_image_stops_before_any_worker_provisioning(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append(command[1:])
        if command[1] == "context":
            return subprocess.CompletedProcess(command, 0, stdout=b"unix:///run/docker.sock\n", stderr=b"")
        if command[1] == "info":
            return subprocess.CompletedProcess(command, 0, stdout=b"linux\n", stderr=b"")
        return subprocess.CompletedProcess(command, 1, stdout=b"", stderr=b"No such image: runtime:local")

    monkeypatch.setattr("robotics_meta_harness.sandbox_service.pool.shutil.which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr("robotics_meta_harness.sandbox_service.pool.subprocess.run", run)
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    driver = DockerDriver()
    with pytest.raises(BoundaryError, match="image is missing locally"):
        driver.image_id("runtime:local")
    assert [call[0] for call in calls] == ["context", "info", "image"]


def test_docker_creation_policy_has_no_host_network_socket_or_privileged_container(tmp_path):
    calls = []
    driver = object.__new__(DockerDriver)
    driver.call = lambda args, *a, **kw: calls.append(args) or b""
    slot = {"container": "controlled-worker", "volume": "controlled-data"}
    driver.start(slot, PoolConfig(), "sha256:reviewed", "pool-id", tmp_path / "gateway")
    args = calls[-1]
    assert args[:3] == ["run", "-d", "--pull=never"]
    assert "--privileged" not in args and "--restart" not in args
    assert args[args.index("--network") + 1] == "none"
    assert "--read-only" in args
    assert "--read-only" in args and "no-new-privileges=true" in args
    assert "docker.sock" not in " ".join(args)
    assert all(path not in args for path in ("/", "/home", "/etc", "/run"))
    assert CAPABILITIES == {"SETUID", "SETGID", "KILL", "DAC_OVERRIDE", "CHOWN"}
    assert {args[i + 1] for i, arg in enumerate(args) if arg == "--cap-add"} == CAPABILITIES
    assert len([arg for arg in args if arg == "--mount"]) == 2
