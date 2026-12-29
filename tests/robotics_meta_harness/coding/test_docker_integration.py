# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in real Docker + persistent sandbox-service integration. Requires daemon access."""

import asyncio
import io
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import uuid
from pathlib import Path

import pytest

from robotics_meta_harness.meta_harness.config import SandboxConfig
from robotics_meta_harness.meta_harness.config import TargetAccess
from robotics_meta_harness.meta_harness.sandbox import CandidateSandbox
from robotics_meta_harness.sandbox_service.config import PoolConfig
from robotics_meta_harness.sandbox_service.pool import WorkerPool
from robotics_meta_harness.sandbox_service.server import create_server

from .test_boundaries import archive


@pytest.fixture
def docker_worker_image():
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("Docker CLI is unavailable")
    probe = subprocess.run([docker, "info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if probe.returncode:
        pytest.skip("Docker daemon is not accessible from this process; real container isolation not validated")
    image = f"robotics-sandbox-test:{uuid.uuid4().hex}"
    build = subprocess.run(
        [docker, "build", "--target", "worker", "--file", "deploy/sandbox/Dockerfile", "-t", image, "."],
        capture_output=True,
        timeout=300,
        check=False,
    )
    if build.returncode:
        pytest.fail("minimal sandbox test image could not be built; check Docker build configuration")
    try:
        yield docker, image
    finally:
        subprocess.run(
            [docker, "image", "rm", image], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False
        )


@pytest.mark.integration
def test_real_docker_service_reuses_containers_and_isolates_reset_state(tmp_path, docker_worker_image):
    docker, image = docker_worker_image
    with tempfile_directory() as root:
        pool = WorkerPool(PoolConfig(root=str(root), image=image))
        server = create_server(pool)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            names = [slot["container"] for slot in pool.state["workers"]]
            created = [
                subprocess.check_output([docker, "inspect", "--format", "{{.Id}}", name], text=True).strip()
                for name in names
            ]
            assert len(set(created)) == 2
            config = SandboxConfig(service_socket=str(root / "control.sock"))
            target = TargetAccess(model="pinned-test-model", base_url="http://127.0.0.1:9/v1")
            coding = CandidateSandbox(tmp_path / "coding", archive(), config, target=target)
            worker_id = coding.runtime_identity["worker_id"]
            try:
                process_check = (
                    "import os,pathlib; "
                    "exclude={str(os.getpid()),str(os.getppid())}; "
                    "assert any(p.name not in exclude and b'sleep-probe' in p.joinpath('cmdline').read_bytes() "
                    "for p in pathlib.Path('/proc').glob('[0-9]*'))"
                )
                script = (
                    "import os,pathlib\n"
                    "pathlib.Path('candidate.txt').write_text('retained')\n"
                    "try:\n"
                    "    open('/data/lease.json').read()\n"
                    "except PermissionError:\n"
                    "    pass\n"
                    "else:\n"
                    "    raise AssertionError('read lease')\n"
                    "assert not os.path.exists('/run/docker.sock')\n"
                    "print(os.geteuid(), os.environ.get('OPENAI_API_KEY'))"
                )
                assert coding.execute("python -c " + shlex.quote(script)).exit_code == 0
                assert coding.execute("test ! -r /data/lease.json").exit_code == 0
                assert coding.execute("touch /usr/candidate-write").exit_code != 0
                # A background process survives across commands but cannot survive evaluation reset.
                background = "python -c 'import time; time.sleep(300)' sleep-probe & echo started"
                assert coding.execute(background).exit_code == 0
                assert coding.execute("python -c " + shlex.quote(process_check)).exit_code == 0
                assert coding.execute("sleep 10", timeout=1).exit_code == 124
                assert coding.execute("python -c " + shlex.quote(process_check)).exit_code == 0
            finally:
                coding.close()

            resumed = CandidateSandbox(tmp_path / "coding", archive(), config, target=target, resume=True)
            try:
                assert resumed.runtime_identity["worker_id"] == worker_id
                assert resumed.id == coding.id
                assert resumed.execute("cat candidate.txt").output.strip() == "retained"
                assert resumed.execute("python -c " + shlex.quote(process_check)).exit_code == 0
                with tarfile.open(fileobj=io.BytesIO(resumed.snapshot())) as frozen:
                    assert any(name.rstrip("/").removeprefix("./") == "candidate.txt" for name in frozen.getnames())
                    assert not any(".git" in Path(name).parts for name in frozen.getnames())

                async def cancel_running_command():
                    code = "from pathlib import Path; import time; Path('cancel-started').touch(); time.sleep(60)"
                    command = "python -c " + shlex.quote(code) + " cancel-probe"
                    task = asyncio.create_task(resumed.aexecute(command, timeout=90))
                    container = next(slot["container"] for slot in pool.state["workers"] if slot["id"] == worker_id)
                    try:
                        for _ in range(200):
                            probe = await asyncio.to_thread(
                                subprocess.run,
                                [docker, "exec", container, "test", "-f", "/workspace/repo/cancel-started"],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                check=False,
                            )
                            if probe.returncode == 0:
                                break
                            await asyncio.sleep(0.1)
                        else:
                            pytest.fail("candidate command did not start")
                    finally:
                        task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(task, timeout=15)

                asyncio.run(cancel_running_command())
                assert resumed.execute("test -f cancel-started").exit_code == 0
                assert resumed.execute("echo command-after-cancel").exit_code == 0
            finally:
                resumed.close()

            evaluator = CandidateSandbox(tmp_path / "eval-one", archive(), config, role="evaluation")
            evaluation_worker = evaluator.runtime_identity["worker_id"]
            assert evaluation_worker != worker_id
            assert evaluator.execute("touch dirty-state").exit_code == 0
            assert evaluator.execute("python -c 'import time; time.sleep(300)' sleep-probe &").exit_code == 0
            evaluator.close()
            clean = CandidateSandbox(tmp_path / "eval-two", archive(), config, role="evaluation")
            try:
                assert clean.runtime_identity["worker_id"] == evaluation_worker
                assert clean.execute("test ! -e dirty-state").exit_code == 0
                assert clean.execute("python -c " + shlex.quote(process_check)).exit_code != 0
            finally:
                clean.close()
            still_running = [
                subprocess.check_output([docker, "inspect", "--format", "{{.Id}}", name], text=True).strip()
                for name in names
            ]
            assert still_running == created
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
            pool.close(destroy=True)


class tempfile_directory:
    """Short service root helper independent of pytest's often-long tmp_path basename."""

    def __init__(self):
        self.value = tempfile.TemporaryDirectory(prefix="sb-real-")

    def __enter__(self):
        return Path(self.value.name)

    def __exit__(self, *args):
        self.value.cleanup()
