# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def postgres_bin():
    if os.geteuid() == 0:
        pytest.skip("initdb requires a non-root user")
    configured = os.environ.get("ROBOTICS_TEST_POSTGRES_BIN")
    pg_config = shutil.which("pg_config")
    if configured:
        bin_dir = Path(configured)
    elif pg_config:
        bindir = subprocess.check_output([pg_config, "--bindir"], text=True, timeout=5).strip()
        bin_dir = Path(bindir)
    else:
        pytest.skip("PostgreSQL server binaries are not installed")
    if not all((bin_dir / name).is_file() for name in ("initdb", "pg_ctl")):
        pytest.skip("PostgreSQL server binaries are not installed")
    return bin_dir
