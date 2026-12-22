# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared isolated SQLite and PostgreSQL schema fixture."""

import os
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url

from deep_researcher_agent.evolution.persistence.database import Database
from deep_researcher_agent.evolution.persistence.migrations import MigrationManager


@pytest.fixture(params=["sqlite", "postgresql"])
def database(request, tmp_path):
    if request.param == "sqlite":
        with Database(f"sqlite:///{tmp_path / 'schema.db'}") as db:
            MigrationManager(db).upgrade()
            yield db
        return
    url = os.environ.get("EVOLUTION_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("EVOLUTION_TEST_POSTGRES_URL not provided")
    admin = Database(url)
    schema = "evo_test_" + uuid4().hex
    try:
        with admin.transaction() as tx:
            tx.execute(text(f'CREATE SCHEMA "{schema}"'))
        scoped_url = make_url(url).update_query_dict({"options": f"-csearch_path={schema}"})
        with Database(scoped_url) as db:
            MigrationManager(db).upgrade()
            yield db
    finally:
        with admin.transaction() as tx:
            tx.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        admin.close()
