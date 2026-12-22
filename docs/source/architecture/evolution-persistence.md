<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Evolution persistence foundation

Evolution's independent SQLAlchemy Core metadata defines five business tables and an
`evolution_schema_migrations` technical table. It does not modify NAT, JobStore, Relay,
or checkpoint tables. This foundation does not itself expose a repository, API, agent
integration, authorization, or business operations.

Schema upgrade is an **explicit operator action**, not part of a normal request or
application startup. Configure a dedicated Evolution database URL securely and invoke
`MigrationManager(database).upgrade()` using an explicitly owned `Database`. Before an
application uses Evolution, `MigrationManager(database).check_compatible()` checks the
registered version and checksum without applying DDL; an absent or incompatible schema
raises an error. These methods do not replace deployment backup, permissions or review.
There is no automatic downgrade.

PostgreSQL upgrades use an Evolution transaction-level advisory lock. SQLite upgrades
acquire `BEGIN IMMEDIATE` before DDL and version registration; SQLite is intended for
development and low-concurrency use, not multi-worker high availability. The migration
and its version record share one transaction. The v1 checksum covers its frozen source
files, which must remain readable by the migration manager. Never edit a released v1
migration or its frozen schema source: implement subsequent changes as new migrations.

Composite foreign keys enforce the documented scope and retry relationships. They do
**not** ensure that an Experiment and its Run's Task reference the same Dataset. A future
trusted Repository must compare their dataset IDs, including null-to-null, in the same
transaction before writing; database constraints do not grant user authorization.
