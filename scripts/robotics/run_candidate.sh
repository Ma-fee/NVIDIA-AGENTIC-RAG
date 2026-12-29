#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eu
# Candidate-owned entrypoint. Use this same command in the coding and evaluation leases.
lock=requirements.candidate.txt
if [[ -s "$lock" ]]; then
    scratch=${META_DEPENDENCY_SCRATCH:-/scratch/dependencies}
    wheels=${META_CORPUS_ROOT:-/corpus}/wheels
    digest=$(sha256sum "$lock")
    deps="$scratch/${digest%% *}"
    if [[ ! -d "$deps" ]]; then
        mkdir -p "$scratch"
        staging=$(mktemp -d "$scratch/install.XXXXXXXXXX")
        trap 'rm -rf -- "$staging"' EXIT
        uv --offline --no-config --no-cache --no-python-downloads pip install \
            --python "$(command -v python)" --no-index --find-links "$wheels" \
            --require-hashes --only-binary :all: --no-deps --target "$staging" -r "$lock"
        mv -T -- "$staging" "$deps"
        trap - EXIT
    fi
    # Source precedes cached dependencies. The base runtime supplies all other imports.
    export PYTHONPATH="$PWD/src:$PWD/services:$deps${PYTHONPATH:+:$PYTHONPATH}"
fi
exec python -m robotics_meta_harness.target_agent.retrieval_qa.cli --local-retrieval "$@"
