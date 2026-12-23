# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deployment entrypoint for the local robotics retrieval service."""

from robotics_knowledge.interfaces.retrieval_api import create_app

app = create_app()
