# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Version 1: immutable initial Core DDL. Never edit published v1 table definitions."""

from sqlalchemy.schema import CreateIndex
from sqlalchemy.schema import CreateTable

from ...schema import datasets
from ...schema import evaluations
from ...schema import experiments
from ...schema import runs
from ...schema import tasks


def upgrade(session):
    for table in (datasets, tasks, experiments, runs, evaluations):
        session.execute(CreateTable(table))
        for index in sorted(table.indexes, key=lambda item: item.name):
            session.execute(CreateIndex(index))
