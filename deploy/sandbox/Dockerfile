# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Small image for real worker/pool integration tests, without model/framework dependencies.
FROM python:3.13-slim AS worker
RUN apt-get update && apt-get install -y --no-install-recommends bash git socat tini ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /data /workspace /gateway /opt/robotics-runner \
    && ln -s /data/repo /workspace/repo && ln -s /data/scratch /scratch
COPY src/robotics_meta_harness/sandbox_service/worker.py /opt/robotics-runner/worker.py
COPY src/robotics_meta_harness/meta_harness/bootstrap.py /opt/robotics-runner/bootstrap.py
LABEL robotics.sandbox.protocol="2"
ENTRYPOINT ["/usr/bin/tini", "-g", "--", "/usr/local/bin/python", "-I", "/opt/robotics-runner/worker.py", "idle"]

# Resolve the existing frozen workspace in a build stage. No host .venv or .env is copied.
FROM worker AS dependencies
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir uv==0.14.0
WORKDIR /build
COPY pyproject.toml uv.lock README.md LICENSE LICENSE-THIRD-PARTY ./
COPY src/ ./src/
COPY sources/ ./sources/
COPY frontends/cli/ ./frontends/cli/
COPY frontends/debug/ ./frontends/debug/
COPY frontends/deep_researcher_api/ ./frontends/deep_researcher_api/
COPY frontends/benchmarks/freshqa/ ./frontends/benchmarks/freshqa/
COPY frontends/benchmarks/deepsearch_qa/ ./frontends/benchmarks/deepsearch_qa/
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never
RUN uv sync --frozen \
    && for project in ./sources/* ./frontends/cli ./frontends/debug \
        ./frontends/deep_researcher_api ./frontends/benchmarks/freshqa \
        ./frontends/benchmarks/deepsearch_qa; do \
        uv pip install --python /opt/venv/bin/python --no-deps -e "$project" || exit 1; \
    done

# Only runtime dependencies and entry-point metadata survive. Editable /build sources are absent:
# root/source modules MUST resolve to the actual candidate, never an installed baseline copy.
FROM worker AS runtime
COPY --from=dependencies /opt/venv /opt/venv
COPY --from=dependencies /usr/local/bin/uv /usr/local/bin/uv
ENV PATH="/opt/venv/bin:/usr/local/bin:/usr/bin:/bin"
