<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Evolution persistence foundation

Evolution's SQLAlchemy Core metadata defines five business tables and an
`evolution_schema_migrations` technical table. It does not modify NAT, JobStore,
Relay, or checkpoint tables. This library exposes no API, authorization system,
external execution, Publisher, or scheduler. It is for trusted application code;
each scope must come from the authenticated authorization boundary.

## Schema and transaction ownership

Schema upgrades are an **explicit operator action**. Use
`MigrationManager(database).upgrade()`; applications check compatibility with
`check_compatible()` without applying DDL. PostgreSQL uses a transaction-level advisory
lock; SQLite uses `BEGIN IMMEDIATE`. Never edit v1 migration or frozen schema sources;
implement approved changes as new migrations. There is no automatic downgrade.

All five repositories take a caller-owned `TransactionSession` and do not commit, roll
back, create engines, or perform external I/O. Use `database.write_transaction()` for
writes: SQLite obtains writer access with `BEGIN IMMEDIATE` before reading; PostgreSQL
uses a normal transaction. Failed multi-statement write groups mark the session
rollback-only, even if application code catches the exception. Unique-key races require
rollback before any retry; never continue in an aborted PostgreSQL transaction. SQLite
3.35 or later is required for `RETURNING`.

## Registration and trusted evidence

`atomic_create(database, callback)` owns short transactions and makes at most three
attempts for recognized unique-key races, SQLite busy, or PostgreSQL serialization and
deadlock errors. For version/series conflicts it makes at most one unchanged replay
which can discover an already committed same-key winner. The callback must contain only
database work, with stable IDs and request keys; never place model, Agent, Publisher,
Relay, or JobStore calls inside it. A commit or connection failure is not retried:
resolve an unknown outcome by querying the business key in a fresh transaction. This
protects business records, not exactly-once external Agent execution.

Creating a record with ArtifactRefs requires a scope-bound `VerifiedReferences`
assertion. Trusted code must authorize and verify the exact reference outside the
transaction and preserve its validity for the operation. It is an assertion, not an
authorization mechanism or a proof, and must never come from an untrusted client.
Replays may require assertions for both incoming and stored references. Likewise,
`configuration_resolved=True` is a trusted assertion that execution-affecting unknowns
are not falsely treated as equal. Standalone retries require a `CommittedRetryParent`
assertion for the exact parent read after its transaction committed; the repository
rechecks the stored parent. None of these assertions perform external verification.

## Plans, CAS and statistics

To seal a plan, trusted code obtains the exact Publisher-verified immutable bytes
outside the transaction and calls `VerifiedPlan.from_verified_bytes` with the matching
reference and verification assertion. It validates the canonical `PlanManifestV1`
structure and bytes but does **not** contact a Publisher or verify stored content.
`bind_plan` checks the plan against each registered Run and its Task dataset in the same
transaction. It compares run ID, request key, task, series, attempt and retry parent;
the manifest supplies the unique item bindings, which are not duplicated in Run rows.
Run registration is allowed only in an unsealed DRAFT, and Task and Experiment dataset
IDs must match, including NULL/NULL. Existing `Dataset` ACTIVE status is rechecked by the
Experiment insert statement; this is not a serialization protocol for concurrent
Dataset retirement.

Every Experiment-bound Run creation, Run business transition, Evaluation creation or
transition, plan seal and statistics recomputation uses the **same** conditional
`stats_version` update and transaction. After child changes, counts are recomputed from
rows and updated before commit. Completion additionally requires the verified sealed
plan and all planned Runs in terminal states; individual failures do not prevent
completion. Evaluations may finish after completion without changing the Experiment's
status or finish time. A stale expected version is a `VersionConflict`; a record not
visible in the authorized scope is `NotFound`. `ScopeMismatch` only compares trusted
inputs and never probes other scopes.

`LifecycleRepository` provides Run and Evaluation state transitions, Experiment finish
and recomputation, dispatch recording and late trace root binding. Run CAS uses
`version_counter` and expected status; Evaluation uses expected status because v1 has
no evaluation version column. Terminal results are immutable and exact replays are
idempotent. `VerifiedRunEvent` is a trusted executor's out-of-transaction assertion;
async success additionally requires an assertion of the exact JobStore-committed output
and `VerifiedReferences` for the output. A Graph return, HTTP 202 or Relay event is not
success evidence. `VerifiedRootLink` is a separate trusted assertion; root conflicts
retain the first root and mark CONFLICT without changing business status.

Use `RunRepository.create_standalone` for independent Runs. Evaluation registration
requires a `SUCCEEDED` Run with a verified output and a comparable evaluator config;
`get_latest_successful` selects the latest finished successful Evaluation across all
evaluator names and versions on a Run. Composite FKs do not themselves grant scope
authorization or guarantee Task/Experiment dataset equality.
