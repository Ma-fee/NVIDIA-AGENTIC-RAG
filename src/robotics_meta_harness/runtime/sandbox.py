# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sandbox service client and Deep Agents BaseSandbox adapter without host-shell fallback."""

import asyncio
import base64
import os
import shlex
import stat
from pathlib import Path

import httpx
from deepagents.backends.protocol import ExecuteResponse
from deepagents.backends.protocol import FileDownloadResponse
from deepagents.backends.protocol import FileUploadResponse
from deepagents.backends.sandbox import BaseSandbox

from robotics_meta_harness.common.fs import BoundaryError
from robotics_meta_harness.common.fs import Journal
from robotics_meta_harness.common.fs import digest
from robotics_meta_harness.common.fs import private_directory
from robotics_meta_harness.common.fs import read_regular_json
from robotics_meta_harness.common.fs import write_immutable_json

from .config import SandboxConfig
from .config import TargetAccess
from .gateway import Gateway


class ServiceClient:
    def __init__(self, socket: str):
        self.socket = Path(socket).expanduser().absolute()
        try:
            mode = self.socket.stat()
        except OSError as exc:
            raise BoundaryError("sandbox service is unavailable; start sandbox_service serve first") from exc
        if (
            self.socket.is_symlink()
            or not stat.S_ISSOCK(mode.st_mode)
            or mode.st_uid != os.getuid()
            or mode.st_mode & 0o077
        ):
            raise BoundaryError("sandbox control socket must be private and owned by the current user")

    def request(self, endpoint: str, data: dict | None = None, *, timeout: int = 120) -> dict:
        try:
            with httpx.Client(
                transport=httpx.HTTPTransport(uds=str(self.socket)),
                timeout=timeout,
                trust_env=False,
            ) as client:
                response = (
                    client.get("http://sandbox/health")
                    if data is None
                    else client.post("http://sandbox" + endpoint, json=data)
                )
                if response.status_code != 200:
                    raise BoundaryError("sandbox service rejected the operation; inspect pool status and lease state")
                return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise BoundaryError("sandbox service transport/protocol failed; no host-shell fallback") from exc


async def acquire_sandbox(factory, *args, **kwargs):
    """Clean up a lease even when the caller cancels while the service is opening it."""
    opening = asyncio.create_task(asyncio.to_thread(factory, *args, **kwargs))
    try:
        return await asyncio.shield(opening)
    except asyncio.CancelledError:
        try:
            sandbox = await opening
            await asyncio.to_thread(sandbox.close)
        except Exception:  # noqa: BLE001
            pass
        raise


class CandidateSandbox(BaseSandbox):
    def __init__(
        self,
        root: Path,
        snapshot: bytes,
        config: SandboxConfig,
        *,
        target: TargetAccess | None = None,
        journal: Journal | None = None,
        resume: bool = False,
        role: str = "coding",
    ):
        self.root = private_directory(root)
        self.config, self.role = config, role
        self.client = ServiceClient(config.service_socket)
        self.gateway: Gateway | None = None
        self.closed = False
        self.lease = None
        if len(snapshot) > config.max_snapshot_bytes:
            raise BoundaryError("candidate snapshot exceeds the client resource ceiling")
        manifest = self.root / "service-lease.json"
        if manifest.is_symlink():
            raise BoundaryError("sandbox client metadata cannot be a symlink")
        stored = read_regular_json(manifest, "sandbox client metadata") if manifest.exists() else None
        if stored is not None and not resume:
            raise BoundaryError("existing candidate requires explicit resume")
        if resume and stored is None:
            raise BoundaryError("sandbox resume metadata is missing")
        if self.client.request("/health").get("protocol") != 2:
            raise BoundaryError("sandbox service protocol changed; start a reviewed v2 pool")
        self.lease = self.client.request(
            "/open",
            {
                "key": digest(str(self.root).encode()),
                "role": role,
                "snapshot": base64.b64encode(snapshot).decode(),
            },
            timeout=config.snapshot_timeout + 120,
        )
        try:
            identity = {"lease_id": self.id, **self.runtime_identity}
            if stored is not None and stored != identity:
                raise BoundaryError("persistent candidate lease/runtime changed; refusing a silent reset")
            if stored is None:
                write_immutable_json(manifest, identity)
            if target is not None:
                self.gateway = Gateway(
                    target, journal or Journal(self.root / "gateway.jsonl"), root=Path(self.lease["gateway_directory"])
                )
                self._request("/connect")
        except BaseException:
            self.close()
            raise

    @property
    def id(self) -> str:
        return self.lease["lease_id"]

    @property
    def runtime_identity(self) -> dict:
        return {
            key: self.lease[key]
            for key in ("pool_id", "worker_id", "image_id", "corpus_digest", "configuration_digest")
        }

    def _request(self, endpoint: str, **values) -> dict:
        return self.client.request(
            endpoint,
            {
                "lease_id": self.lease["lease_id"],
                "attachment": self.lease["attachment"],
                **values,
            },
            timeout=values.get(
                "timeout", self.config.snapshot_timeout if endpoint == "/snapshot" else self.config.command_timeout
            )
            + 60,
        )

    def _invoke(
        self, command: str, seconds: int, input_data: bytes | None = None, *, file_transfer: bool = False
    ) -> tuple[bytes, int, bool]:
        if self.closed:
            raise BoundaryError("sandbox client is closed")
        result = self._request(
            "/execute",
            command=command,
            timeout=seconds,
            input=base64.b64encode(input_data or b"").decode(),
            file_transfer=file_transfer,
        )
        return base64.b64decode(result["data"], validate=True), result["exit_code"], result["truncated"]

    def execute(self, command: str, *, timeout: int | None = None, input_data: bytes | None = None) -> ExecuteResponse:
        seconds = self.config.command_timeout if timeout is None else timeout
        if type(seconds) is not int or seconds < 1:
            return ExecuteResponse(output="Error: timeout must be a positive integer in seconds", exit_code=2)
        data, code, truncated = self._invoke(command, seconds, input_data)
        text = data.decode("utf-8", errors="replace")
        if code == 124:
            text += "\nError: command timed out; its process group was stopped. Independent services were retained."
        if code == 122:
            text += "\nError: workspace size limit exceeded; move or delete generated files before continuing."
        if truncated:
            text += "\nError: output resource ceiling reached; output may be incomplete."
        return ExecuteResponse(output=text, exit_code=code, truncated=truncated)

    async def aexecute(
        self, command: str, *, timeout: int | None = None, input_data: bytes | None = None
    ) -> ExecuteResponse:
        try:
            return await asyncio.to_thread(self.execute, command, timeout=timeout, input_data=input_data)
        except asyncio.CancelledError:
            await asyncio.to_thread(self._request, "/cancel")
            raise

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.lease is not None:
                self._request("/detach", release=self.role == "evaluation")
        finally:
            if self.gateway is not None:
                self.gateway.close()

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        results = []
        for path, content in files:
            script = (
                "from pathlib import Path; import sys; "
                f"p=Path({path!r}); p.parent.mkdir(parents=True,exist_ok=True); "
                "p.write_bytes(sys.stdin.buffer.read())"
            )
            _, code, _ = self._invoke("python -I -c " + shlex.quote(script), self.config.command_timeout, content)
            results.append(FileUploadResponse(path=path, error=None if code == 0 else "permission_denied"))
        return results

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        results = []
        for path in paths:
            script = f"import sys; sys.stdout.buffer.write(open({path!r},'rb').read())"
            data, code, truncated = self._invoke(
                "python -I -c " + shlex.quote(script), self.config.command_timeout, file_transfer=True
            )
            content = data if code == 0 and not truncated else None
            results.append(
                FileDownloadResponse(
                    path=path, content=content, error=None if content is not None else "file_not_found"
                )
            )
        return results

    def snapshot(self) -> bytes:
        result = self._request("/snapshot")
        if result.get("snapshot_unavailable"):
            raise RuntimeError("snapshot could not be created within the resource limits")
        content = base64.b64decode(result["data"], validate=True)
        if len(content) > self.config.max_snapshot_bytes:
            raise BoundaryError("candidate snapshot exceeds the client resource ceiling")
        return content

    def stage_snapshot(self, snapshot: bytes, *, short_id: str, mode: str = "scratch") -> str:
        """Extract a verified snapshot into /scratch/candidates/<short_id> or reset /workspace/repo."""
        if mode not in {"scratch", "replace"}:
            raise BoundaryError("checkout mode must be 'scratch' or 'replace'")
        if len(snapshot) > self.config.max_snapshot_bytes:
            raise BoundaryError("candidate snapshot exceeds the client resource ceiling")
        destination = f"/scratch/candidates/{short_id}" if mode == "scratch" else "/workspace/repo"
        script = (
            "import io, shutil, sys, tarfile\n"
            "from pathlib import Path\n"
            f"dest = Path({destination!r})\n"
            f"mode = {mode!r}\n"
            "if mode == 'scratch':\n"
            "    if dest.is_symlink(): dest.unlink()\n"
            "    elif dest.exists(): shutil.rmtree(dest)\n"
            "    dest.mkdir(parents=True, exist_ok=True)\n"
            "else:\n"
            "    dest.mkdir(parents=True, exist_ok=True)\n"
            "    for child in list(dest.iterdir()):\n"
            "        if child.name == '.git': continue\n"
            "        if child.is_symlink() or not child.is_dir(): child.unlink()\n"
            "        else: shutil.rmtree(child)\n"
            "with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:\n"
            "    tf.extractall(dest, filter='data')\n"
        )
        _, code, _ = self._invoke("python -I -c " + shlex.quote(script), self.config.snapshot_timeout, snapshot)
        if code != 0:
            raise RuntimeError(f"failed to stage snapshot into {destination}")
        return destination
