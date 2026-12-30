# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistent Docker workers. No command, case or lease creates/restarts a container."""

import base64
import fcntl
import json
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path

from robotics_meta_harness.common.corpus import corpus_identity
from robotics_meta_harness.common.corpus import corpus_path
from robotics_meta_harness.common.snapshot import extract_snapshot
from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.common.storage import digest
from robotics_meta_harness.common.storage import private_directory
from robotics_meta_harness.common.storage import write_new

from .bridge import Bridge
from .config import PoolConfig

# CHOWN is required only by the trusted root helper to assign candidate file ownership.
# Candidate processes run as non-root with no capabilities and cannot access Docker controls.
CAPABILITIES = {"SETUID", "SETGID", "KILL", "DAC_OVERRIDE", "CHOWN"}

DOCKER_FAILURES = {
    "context inspect": "Docker local context could not be resolved; verify the service's Docker context",
    "info": "Docker daemon is unavailable to the sandbox service; verify the service process's socket permissions",
    "image inspect": "sandbox runtime image inspection failed; verify daemon access and the configured image tag",
    "ps": "Docker worker inventory failed; verify daemon access",
    "volume create": "Docker worker volume creation failed; verify daemon storage and permissions",
    "run": "Docker worker creation failed under the configured isolation/resource policy; no unsafe fallback",
    "inspect": "Docker worker inspection failed; verify the worker container still exists",
    "exec": "Docker worker helper execution failed; inspect worker health before retrying",
    "rm": "Docker worker removal failed; inspect worker state before retrying",
    "volume rm": "Docker worker volume removal failed; inspect volume state before retrying",
}


class DockerDriver:
    def __init__(self):
        if not shutil.which("docker"):
            raise BoundaryError("Docker CLI is missing; no host-shell fallback")
        endpoint = (
            os.environ.get("DOCKER_HOST")
            or self.call(["context", "inspect", "--format", "{{.Endpoints.docker.Host}}"]).decode().strip()
        )
        if not endpoint.startswith("unix://"):
            raise BoundaryError("this Unix gateway service requires a local Docker daemon")
        self.call(["info", "--format", "{{.OSType}}"])

    def call(self, arguments: list[str], data: bytes | None = None, timeout: int = 120) -> bytes:
        operation = " ".join(arguments[:2]) if arguments[0] in {"context", "image", "volume"} else arguments[0]
        failure = DOCKER_FAILURES.get(
            operation, "Docker control operation failed; verify daemon access and worker state"
        )
        try:
            result = subprocess.run(
                ["docker", *arguments],
                input=data,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise BoundaryError(failure + " (transport error)") from exc
        if result.returncode:
            if operation == "image inspect" and b"no such image" in result.stderr.lower():
                raise BoundaryError(
                    "sandbox runtime image is missing locally; build deploy/sandbox/Dockerfile with --target runtime "
                    "and tag it as configured in deploy/sandbox/service.yml"
                )
            # Never forward Docker stderr: it can contain registry credentials, proxy URLs or command payloads.
            raise BoundaryError(failure)
        return result.stdout

    def image_id(self, image: str) -> str:
        data = json.loads(self.call(["image", "inspect", image]))[0]
        if data.get("Config", {}).get("Labels", {}).get("robotics.sandbox.protocol") != "2":
            raise BoundaryError("runtime image lacks the reviewed sandbox helper protocol")
        return data["Id"]

    def exists(self, name: str) -> bool:
        return bool(self.call(["ps", "-aq", "--filter", f"name=^/{name}$"]).strip())

    def start(self, slot: dict, config: PoolConfig, image: str, pool_id: str, gateway: Path) -> None:
        self.call(["volume", "create", "--label", f"robotics.sandbox.pool={pool_id}", slot["volume"]])
        mounts = [
            "--mount",
            f"type=volume,source={slot['volume']},target=/data",
            "--mount",
            f"type=bind,source={gateway},target=/gateway,readonly",
        ]
        file_limit = max(config.max_snapshot_bytes, config.max_file_bytes)
        if config.corpus_snapshot:
            mounts.extend(
                ["--mount", f"type=bind,source={corpus_path(config.corpus_snapshot)},target=/corpus,readonly"]
            )
        self.call(
            [
                "run",
                "-d",
                "--pull=never",
                "--name",
                slot["container"],
                "--label",
                f"robotics.sandbox.pool={pool_id}",
                "--read-only",
                "--network",
                "none",
                "--cap-drop",
                "ALL",
                *[item for cap in sorted(CAPABILITIES) for item in ("--cap-add", cap)],
                "--security-opt",
                "no-new-privileges=true",
                "--user",
                "0:0",
                "--pids-limit",
                str(config.max_processes),
                "--cpus",
                str(config.cpus),
                "--memory",
                f"{config.memory_mb}m",
                "--memory-swap",
                f"{config.memory_mb}m",
                "--ulimit",
                "core=0",
                "--ulimit",
                "nofile=1024:1024",
                "--ulimit",
                f"fsize={file_limit}:{file_limit}",
                "--tmpfs",
                f"/tmp:rw,nosuid,nodev,size={config.tmpfs_mb}m,mode=1777",
                "--shm-size",
                f"{config.tmpfs_mb}m",
                "--log-driver",
                "none",
                *mounts,
                "--entrypoint",
                "/usr/bin/tini",
                image,
                "-g",
                "--",
                "/usr/local/bin/python",
                "-I",
                "/opt/robotics-runner/worker.py",
                "idle",
            ]
        )

    def verify(self, slot: dict, config: PoolConfig, image: str, pool_id: str, gateway: Path) -> None:
        data = json.loads(self.call(["inspect", slot["container"]]))[0]
        host = data["HostConfig"]
        mounts = {(m["Destination"], m["Type"], m["RW"]): m for m in data["Mounts"]}
        expected = {("/data", "volume", True), ("/gateway", "bind", False)}
        corpus_mount = ("/corpus", "bind", False)
        if config.corpus_snapshot:
            expected.add(corpus_mount)
        valid = (
            data["State"]["Running"]
            and data["Image"] == image
            and data["Config"]["Labels"].get("robotics.sandbox.pool") == pool_id
            and not host["Privileged"]
            and host["ReadonlyRootfs"]
            and host["NetworkMode"] == "none"
            and not host.get("PidMode")
            and host.get("IpcMode") in {"private", ""}
            and {cap.removeprefix("CAP_") for cap in host.get("CapAdd", [])} == CAPABILITIES
            and "ALL" in host.get("CapDrop", [])
            and any(option.startswith("no-new-privileges") for option in host.get("SecurityOpt", []))
            and host["Memory"] == config.memory_mb * 1024 * 1024
            and host["PidsLimit"] == config.max_processes
            and not host.get("Devices")
            and not host.get("DeviceRequests")
            and set(mounts) == expected
            and mounts[("/data", "volume", True)].get("Name") == slot["volume"]
            and mounts[("/gateway", "bind", False)]["Source"] == str(gateway)
            and (
                not config.corpus_snapshot or mounts[corpus_mount]["Source"] == str(corpus_path(config.corpus_snapshot))
            )
        )
        if not valid:
            raise BoundaryError("existing worker does not match the immutable isolation policy")

    def control(self, slot: dict, request: dict, payload: bytes = b"") -> tuple[dict, bytes]:
        data = json.dumps(request).encode() + b"\n" + payload
        raw = self.call(
            [
                "exec",
                "-i",
                "--user",
                "0:0",
                slot["container"],
                "/usr/local/bin/python",
                "-I",
                "/opt/robotics-runner/worker.py",
            ],
            data,
            timeout=request.get("timeout", request.get("snapshot_timeout", request.get("control_timeout", 60))) + 30,
        )
        header, separator, body = raw.partition(b"\n")
        try:
            result = json.loads(header)
        except (ValueError, TypeError) as exc:
            raise BoundaryError("worker control protocol failed") from exc
        if not separator or "error" in result:
            raise BoundaryError("trusted worker helper failed; worker requires review or recovery")
        return result, body

    def remove(self, slot: dict) -> None:
        if self.exists(slot["container"]):
            self.call(["rm", "-f", slot["container"]])
        self.call(["volume", "rm", slot["volume"]])


class WorkerPool:
    def __init__(self, config: PoolConfig, driver=None, bridge_factory=Bridge):
        self.root = private_directory(Path(config.root))
        self.bridges = {}
        self.closed = False
        self._lock_file = os.fdopen(
            os.open(self.root / "manager.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "rb+"
        )
        try:
            fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._lock_file.close()
            raise BoundaryError("sandbox service root is already owned by another process") from exc
        try:
            self._initialize(config, driver, bridge_factory)
        except BaseException:
            self.close()
            raise

    def _initialize(self, config: PoolConfig, driver, bridge_factory):
        self.config = config
        self.root = private_directory(Path(config.root))
        if len(str(self.root / "routes" / ("x" * 32) / "http.sock").encode()) >= 104:
            raise BoundaryError("sandbox service root is too long for Unix sockets")
        self.driver = driver or DockerDriver()
        self.lock = threading.RLock()
        self.operations: dict[str, threading.RLock] = {}
        self.bridges = {}
        self.closed = False
        image = self.driver.image_id(config.image)
        self.path = self.root / "pool.json"
        corpus = corpus_identity(corpus_path(config.corpus_snapshot)) if config.corpus_snapshot else None
        identity = digest(json.dumps([config.model_dump(), corpus], sort_keys=True).encode())
        if self.path.is_symlink():
            raise BoundaryError("pool registry cannot be a symlink")
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
            if self.state["configuration_digest"] != identity or self.state["image_id"] != image:
                raise BoundaryError("pool configuration/image changed; use a new service root")
        else:
            pool_id = uuid.uuid4().hex
            self.state = {
                "pool_id": pool_id,
                "configuration_digest": identity,
                "image_id": image,
                "corpus_digest": corpus,
                "next_uid": 20000,
                "workers": [],
            }
            for role, count in (("coding", config.coding_workers), ("evaluation", config.evaluation_workers)):
                for index in range(count):
                    name = f"robotics-sbox-{pool_id[:12]}-{role}-{index}"
                    self.state["workers"].append(
                        {
                            "id": f"{role}-{index}",
                            "role": role,
                            "container": name,
                            "volume": name + "-data",
                            "lease": None,
                            "healthy": True,
                        }
                    )
            self.save()
        private_directory(self.root / "routes")
        try:
            for slot in self.state["workers"]:
                gateway = private_directory(self.root / slot["id"])
                gateway.chmod(0o755)  # Parent service root remains 0700; worker receives only this subdirectory.
                self.bridges[slot["id"]] = bridge_factory(
                    gateway, config.proxy_timeout, config.max_gateway_request_bytes, config.max_gateway_connections
                )
                self.operations[slot["id"]] = threading.RLock()
                if not self.driver.exists(slot["container"]):
                    if slot["lease"]:
                        raise BoundaryError("leased worker is missing; never silently replace a candidate workspace")
                    self.driver.start(slot, config, image, self.state["pool_id"], gateway)
                self.driver.verify(slot, config, image, self.state["pool_id"], gateway)
                if slot["lease"]:
                    # Restart retains container, volume and lease, but not in-flight commands.
                    if slot["healthy"]:
                        self._control(slot, {"action": "cancel", "uid": slot["lease"]["uid"]})
                    slot["lease"]["attachment"] = None
                else:
                    self._control(slot, {"action": "reset"})
                    slot["healthy"] = True
            self.save()
        except BaseException:
            self.close()
            raise

    def _control(self, slot: dict, request: dict, payload: bytes = b"") -> tuple[dict, bytes]:
        enriched = {**request, "control_timeout": self.config.max_snapshot_seconds}
        return self.driver.control(slot, enriched, payload)

    def save(self) -> None:
        temporary = self.root / f"registry-{uuid.uuid4().hex}.tmp"
        write_new(temporary, json.dumps(self.state, indent=2).encode())
        os.replace(temporary, self.path)

    def status(self) -> dict:
        with self.lock:
            return {
                "protocol": 2,
                "pool_id": self.state["pool_id"],
                "image_id": self.state["image_id"],
                "corpus_digest": self.state["corpus_digest"],
                "workers": [
                    {
                        "id": s["id"],
                        "container": s["container"],
                        "role": s["role"],
                        "healthy": s["healthy"],
                        "lease_id": (s["lease"] or {}).get("id"),
                        "attached": bool((s["lease"] or {}).get("attachment")),
                    }
                    for s in self.state["workers"]
                ],
            }

    def validate_snapshot(self, snapshot: bytes) -> None:
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            extract_snapshot(snapshot, Path(directory), self.config.max_snapshot_bytes)

    def open(self, key: str, role: str, snapshot: bytes) -> dict:
        if role not in {"coding", "evaluation"} or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise BoundaryError("invalid lease identity or role")
        self.validate_snapshot(snapshot)
        with self.lock:
            if self.closed:
                raise BoundaryError("sandbox service is shutting down")
            existing = next((s for s in self.state["workers"] if s["lease"] and s["lease"]["key"] == key), None)
            if existing:
                slot = existing
                lease = slot["lease"]
                if not slot["healthy"] or slot["role"] != role or lease["snapshot_digest"] != digest(snapshot):
                    raise BoundaryError("lease identity, baseline or worker integrity changed")
                if lease["attachment"]:
                    raise BoundaryError("session already has an attached sandbox client")
            else:
                slot = next(
                    (s for s in self.state["workers"] if s["role"] == role and s["healthy"] and not s["lease"]), None
                )
                if slot is None:
                    raise BoundaryError("sandbox pool is full; release a lease or explicitly provision a larger pool")
                uid = self.state["next_uid"]
                self.state["next_uid"] += 1
                lease = {"id": uuid.uuid4().hex, "key": key, "uid": uid, "snapshot_digest": digest(snapshot)}
                slot["lease"] = lease
                slot["healthy"] = False
                self.save()  # A crash during initialization quarantines this lease, never recycles it silently.
                try:
                    self._control(slot, {"action": "initialize", "uid": uid}, snapshot)
                    response, _ = self._control(
                        slot,
                        {
                            "action": "execute",
                            "uid": uid,
                            "timeout": min(60, self.config.max_command_seconds),
                            "max_file_bytes": self.config.max_file_bytes,
                            "max_output_bytes": self.config.max_output_bytes,
                            "max_workspace_bytes": self.config.max_workspace_bytes,
                            "command": "git init -q && git config user.name 'Meta Candidate' && "
                            "git config user.email 'candidate@invalid' && "
                            "git -c core.hooksPath=/dev/null add -A && "
                            "git -c core.hooksPath=/dev/null commit --allow-empty -qm baseline && "
                            "git tag -f baseline",
                        },
                    )
                    if response["exit_code"]:
                        raise BoundaryError("candidate Git initialization failed")
                    slot["healthy"] = True
                finally:
                    self.save()
            lease["attachment"] = uuid.uuid4().hex
            route = private_directory(self.root / "routes" / lease["id"])
            self.save()
            return {
                "lease_id": lease["id"],
                "attachment": lease["attachment"],
                "gateway_directory": str(route),
                "worker_id": slot["id"],
                "pool_id": self.state["pool_id"],
                "image_id": self.state["image_id"],
                "corpus_digest": self.state["corpus_digest"],
                "configuration_digest": self.state["configuration_digest"],
            }

    def lookup(self, lease_id: str, attachment: str | None = None) -> dict:
        with self.lock:
            slot = next((s for s in self.state["workers"] if s["lease"] and s["lease"]["id"] == lease_id), None)
            if slot is None or not slot["healthy"]:
                raise BoundaryError("sandbox lease is missing or quarantined")
            if attachment is not None and slot["lease"].get("attachment") != attachment:
                raise BoundaryError("stale sandbox client attachment")
            return slot

    def operation(self, lease_id: str, attachment: str, action: str, **values) -> tuple[dict, bytes]:
        slot = self.lookup(lease_id, attachment)
        # Cancellation must be able to interrupt a blocked execute without waiting for its operation lock.
        lock = threading.RLock() if action == "cancel" else self.operations[slot["id"]]
        with lock:
            self.lookup(lease_id, attachment)
            request = {"action": action, "uid": slot["lease"]["uid"]}
            payload = b""
            if action == "execute":
                seconds = values["timeout"]
                if type(seconds) is not int or not 1 <= seconds <= self.config.max_command_seconds:
                    raise BoundaryError("command timeout exceeds the host service policy")
                if not isinstance(values["command"], str):
                    raise BoundaryError("command must be text")
                request.update(
                    command=values["command"],
                    timeout=seconds,
                    max_file_bytes=self.config.max_file_bytes,
                    max_output_bytes=self.config.max_file_bytes
                    if values.get("file_transfer") is True
                    else self.config.max_output_bytes,
                    max_workspace_bytes=self.config.max_workspace_bytes,
                    embedding_model=self.config.embedding_model,
                    gateway_token=slot["lease"].get("gateway_token", "unattached"),
                )
                payload = base64.b64decode(values.get("input", ""), validate=True)
                if len(payload) > self.config.max_file_bytes:
                    raise BoundaryError("command input exceeds the host file size limit")
            elif action == "snapshot":
                request["max_snapshot_bytes"] = self.config.max_snapshot_bytes
                request["snapshot_timeout"] = self.config.max_snapshot_seconds
            elif action != "cancel":
                raise BoundaryError("unsupported worker action")
            try:
                header, data = self._control(slot, request, payload)
                if action == "snapshot" and not header.get("snapshot_unavailable"):
                    self.validate_snapshot(data)
                return header, data
            except BaseException:
                with self.lock:
                    slot["healthy"] = False
                    self.save()
                raise

    def connect(self, lease_id: str, attachment: str) -> None:
        slot = self.lookup(lease_id, attachment)
        with self.operations[slot["id"]]:
            route = self.root / "routes" / lease_id
            if not (route / "http.sock").is_socket():
                raise BoundaryError("client gateway has not started")
            with self.lock:
                token = slot["lease"].get("gateway_token") or uuid.uuid4().hex
                slot["lease"]["gateway_token"] = token
                self.save()
            self.bridges[slot["id"]].connect(route, token)

    def detach(self, lease_id: str, attachment: str, release: bool = False) -> None:
        slot = self.lookup(lease_id, attachment)
        with self.operations[slot["id"]]:
            self.lookup(lease_id, attachment)
            try:
                self.bridges[slot["id"]].disconnect()
                if release:
                    self._control(slot, {"action": "reset"})
                with self.lock:
                    if release:
                        slot["lease"] = None
                    else:
                        slot["lease"]["attachment"] = None
                    self.save()
            except BaseException:
                with self.lock:
                    slot["healthy"] = False
                    self.save()
                raise

    def discard(self, lease_id: str) -> None:
        # Explicit trusted-host administration, never a tool. Can recover quarantined leases too.
        with self.lock:
            slot = next((s for s in self.state["workers"] if s["lease"] and s["lease"]["id"] == lease_id), None)
            if slot is None:
                raise BoundaryError("lease not found")
        with self.operations[slot["id"]]:
            self.bridges[slot["id"]].disconnect()
            # Reset itself kills ALL candidate UIDs, including partially initialized/quarantined leases.
            try:
                self._control(slot, {"action": "reset"})
            except BoundaryError:
                # Explicit host discard may replace a broken worker; normal task paths never do this.
                self.driver.remove(slot)
                self.driver.start(
                    slot,
                    self.config,
                    self.state["image_id"],
                    self.state["pool_id"],
                    private_directory(self.root / slot["id"]),
                )
                self.driver.verify(
                    slot,
                    self.config,
                    self.state["image_id"],
                    self.state["pool_id"],
                    private_directory(self.root / slot["id"]),
                )
                self._control(slot, {"action": "reset"})
            with self.lock:
                slot.update(lease=None, healthy=True)
                self.save()

    def close(self, *, destroy: bool = False) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            for bridge in self.bridges.values():
                bridge.close()
            if destroy:
                for slot in self.state["workers"]:
                    self.driver.remove(slot)
                self.path.unlink(missing_ok=True)
        finally:
            self._lock_file.close()
