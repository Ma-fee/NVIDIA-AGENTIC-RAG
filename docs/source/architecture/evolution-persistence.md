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

Dataset and Task repositories accept a caller-owned `TransactionSession`; they never
commit, roll back, or create a connection. Each query is constrained by the supplied
scope, which must already come from a trusted authorization boundary. The repositories
provide no mutation or deletion operation. A unique-key race raises
`ConcurrentCreateConflict`: the caller must roll back the transaction and decide whether
to retry in a new transaction. This is not an exactly-once guarantee.

Creating a record with ArtifactRefs requires an explicit `VerifiedReferences` assertion
from a trusted caller. The caller must obtain authorization and validate the exact
references for that scope outside the transaction, and keep those assertions valid for
the operation. This object is not cryptographic evidence and must never be accepted from
an untrusted API client. Replays require assertions for both incoming and previously
stored references. Missing assertions fail closed; no Publisher or storage integration
is implemented here. Dataset reference equivalence uses the verified digest, media type
and content encoding. A caller may need to read the existing record, end its transaction,
verify its references, and retry in a new transaction.

Experiment registration accepts only an empty `DRAFT`; the trusted caller must set
`configuration_resolved=True` only when the creation configuration is comparable and
no unresolved execution-affecting unknown is being treated as equal. This assertion is
not safe to accept from an untrusted client. Existing Experiment and Run history can be
read, including plan and trajectory projections. `bind_plan` and creation of a new Run
belonging to an Experiment raise `OperationDeferred`: the required common Experiment
lock, manifest-to-Run comparison, and statistics CAS are not implemented. Replaying an
already-existing Run key does not create another Run. Standalone retries require a
`CommittedRetryParent` assertion from trusted code that read the exact parent after its
transaction committed; the repository rechecks its stored identity and retry state.
The assertion itself is not a database commit proof and cannot be supplied by a client.
The Dataset-active predicate is rechecked in the Experiment insert statement; this is
not a general CAS or serialization protocol for concurrent lifecycle operations.
SQLite requires version 3.35 or later for this insert's `RETURNING` clause.

Composite foreign keys enforce the documented scope and retry relationships. They do
**not** ensure that an Experiment and its Run's Task reference the same Dataset. A future
trusted Repository must compare their dataset IDs, including null-to-null, in the same
transaction before writing; database constraints do not grant user authorization.
