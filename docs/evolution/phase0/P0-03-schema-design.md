<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# P0-03：Evolution 数据协议设计

**修订版本：P0-03-R3（协议精简与架构冻结候选，待评审）**

R3：由独立 Publisher 统一管理不可变 Artifact 的摘要；删除业务表重复摘要和请求摘要；使用 UUID 幂等键及不可变创建字段比较；保留 R2 执行、隔离和迁移决策。§18–21 为精简与实施契约。本次仅修改设计，未实现。

承袭 R2 的独立 Evolution Publisher、Eval Runner、Relay handle 首选、启动前封存计划、scope 复合外键和独立迁移；承袭 R1 对实验完成、无总分 Evaluation、运行快照及轨迹观测的区分。R1 曾提出独立结果摘要，R3 已取消，以 Publisher 的 `ArtifactRef.digest` 为准。未实现或执行迁移。

## 1. Architecture Overview

**状态：设计提案，待评审，不是现有实现。** 基线为本地 Linux 工作区 `develop` / `951a1a1114e9818073ddbe2a5fdbfa824751f4d3`。R2 审查时 HEAD 为 `f66e4a4`（R1 文档提交）；先读了 [P0-01](P0-01-audit.md)、[P0-02](P0-02-dataflow-audit.md) 和 [AGENTS.md](../../../AGENTS.md)，再按下文列出的入口复核源码。本地已安装 NAT core/eval 1.8.0、NeMo Relay 0.8.0、DeepAgents 0.7.7、LangGraph 1.2.11、Pydantic 2.13.4、SQLAlchemy 2.0.50；审计时根锁解析的 Pydantic 为 2.14.4，不将其当成已验证运行时。设计使用 Pydantic v2 和 SQLAlchemy Core 2.0 的已有接口，不新增依赖。

Evolution 只负责业务身份、状态、评分和外部结果引用。Agent 执行仍由现有 NAT/DeepAgents/LangChain/LangGraph 完成，Job 状态和输出仍归 NAT JobStore/API，原始 trace 仍归 Relay，原始评测批次输出仍归 NAT Eval。既不复制 `job_events`、Relay Event 或 checkpoint，也不修改这些表、NAT JobStore 或 API 契约。普通 PDF 上传、Sandbox Artifact 和 Evolution Publisher 各自保留读取与授权边界；R2 选择独立 Publisher（§15.1）。无 MLflow、Temporal、Alembic 或新任务调度框架。本文件只定义设计边界；大改动先评审，未来代码遵守 repo 范围、Ruff、最窄测试与 DCO 规范。

路径约定：`A/` = `src/deep_researcher_agent/agents/`；`R/` = `src/deep_researcher_agent/relay/`；`API/` = `frontends/deep_researcher_api/src/deep_researcher_api/`；`B/` = `frontends/benchmarks/`；`SP/` = `.venv/lib/python3.13/site-packages/`，仅作本机版本证据。以下签名和表均为建议，不代表库已有同名接口。

## 2. ID Specification

| ID | 类型 / 产生方 | 语义与边界 |
|---|---|---|
| `dataset_id` | 服务端 UUIDv4 | 一个不可变 Dataset Version；变更内容建新版本、新 UUID。 |
| `task_id` | 服务端 UUIDv4 | 稳定样本/交互任务；重复导入按 `(dataset_id, source_item_id)` 找回原 ID，不用内容或 NAT ID 生成 UUID。 |
| `experiment_id` | 服务端 UUIDv4 | 一次实验，至多一个 dataset version；同数据可复用。 |
| `run_id` | 服务端 UUIDv4 | 一次 Agent 尝试；重试新 ID，重复提交同一次请求不生成新 Run。 |
| `evaluation_id` | 服务端 UUIDv4 | 一次针对一个 Run 的评估；有意重评用新请求键和新 ID。 |
| `relay_root_uuid` / Relay `uuid` / `parent_uuid` | Relay 原生字符串 | 记录 start scope 的真实 ID；按 Relay 原值比较，不解析为 Evolution UUID，不假定等同 NAT/OTLP trace ID。可缺。 |
| `job_id` / `thread_id` / `workflow_run_id` | 原系统字符串 | Job、checkpoint 会话、NAT 执行上下文。现有 async worker 把 `workflow_run_id` 设置为 `job_id`，不是全局协议（`API/jobs/runner.py:850–895`；`A/chat_researcher/agent.py:657–705`）。 |
| `nat_trace_id` | NAT trace 数值的 32 位小写十六进制字符串 | 来自活动 `workflow_trace_id`，非零值；无值为 null。提交侧 `submission_trace_id` 是另一条链路（`API/jobs/submit.py:109–125`），不填入此字段。 |
| LangChain `run_id` / `parent_run_id` | LangChain callback 原生 ID | 保留在 callback/原系统（`API/jobs/callbacks.py:211–261,580–620`），不单独落 Evolution，也不填 `run_id`。 |
| `trace_id` | 输出 sink 的 trace 选择器，可空 | OTLP 可查的 trace ID（实际导出观测获得）；ATOF 通过 `relay_root_uuid` 定位，`trace_id` 可空。不从 NAT trace / Relay root 推导 OTLP ID。 |

Evolution ID 在 Python 用 `UUID` 并验证 version=4；JSON、NAT 边界、Dask、Relay metadata 用 RFC 4122 风格小写带连字符的 36 字符串，拒绝非 canonical 的 wire 形式；无值用 JSON null，Relay 可选键省略。Postgres 原生 UUID；SQLite 使用 SQLAlchemy `Uuid(as_uuid=True)` 的 32 字符 hex 回退，读出 UUID，重新按相同 wire 序列化；不向调用方暴露数据库表示。`scope_id` 是可信鉴权域给出的不透明 UUID（不是业务实体）；`series_id` 复用首个 `run_id`，表示一条重试链。`request_key` 是由调用方生成并持久化以供重试的 UUIDv4（允许由受控服务代理生成，但必须在首个可能提交前返回/持久保存），不是认证凭证；作用域及比较规则见 §19。所有读取/关联均验证授权域，知道 ID 不等于有权限。

```mermaid
flowchart LR
    D[dataset_id] -->|版本内原始样本 source_item_id| T[task_id]
    D --> X[experiment_id]
    T --> R[run_id]
    X --> R
    P[先前 run_id] -->|retry_of_run_id| R
    R --> E[evaluation_id]
    R -.-> J[job_id / workflow_run_id / nat_trace_id]
    R -.-> C[thread_id]
    R -.-> RR[relay_root_uuid]
    RR -->|沿 parent_uuid 还原| RE[Relay scope / mark]
    N[NAT item.id + batch 绑定] -.->|执行前分配| R
    L[LangChain run_id] -.-> K[既有 callbacks / job events]
    J -.-> K
```

NAT 数据集处理 `SP/nat/plugins/eval/dataset_handler/dataset_handler.py:94–127,146–182,205–238` 会在构建 item 前重写部分 ID；不得从 `item.id` 按正则截掉 `_repN` 猜原 ID（原 ID 本身可以有该后缀）。导入时先保留不可变 `source_item_id`，另用不被 NAT 当作已有 rep 后缀的唯一、可控基础 eval ID。重复次数由准备执行时的映射显式给出。没有源 ID 时由导入器在 manifest 首次分配稳定 ID（可基于该不可变版本的有序行号），后续重用；缺稳定键或有冲突的批次拒绝进入 Evolution 路径。

## 3. Pydantic Schema

拟议模块 `src/deep_researcher_agent/evolution/schemas/{common,dataset,task,experiment,run,trajectory,evaluation}.py`，本阶段不创建。用 `BaseModel`、`ConfigDict(extra='forbid', frozen=True, allow_inf_nan=False)`、受限类型、`field_validator` / `model_validator(mode='after')`、`AwareDatetime`；以本地 `SP/pydantic/{config,types,functional_validators}.py` 为接口依据。冻结不等于深度不可变：容器入口复制，持久化前校验，状态更新走独立命令/SQL，不原地改对象。写入模型不接受服务端生成 ID、scope 或状态的任意客户端赋值；下列是经验证后的业务记录字段。`?` = 允许 null；集合默认空，非 null。UTC aware datetime；JSON 输出统一 RFC 3339 `Z`、微秒精度；拒绝 naive 外部时间。`Digest` 仅存在于 Publisher 签发的 `ArtifactRef`，初版格式为小写 `sha256:<64 hex>`；摘要规则集中管理，不在业务实体增加版本列。

| 模块 / 记录 | 字段（类型） |
|---|---|
| `dataset.py` — `Dataset` | `dataset_id: UUID`, `scope_id: UUID`, `name: str`, `version: str`, `schema_version: str`, `source_type: SourceType`, `manifest_ref: ArtifactRef`, `sample_count: int`, `metadata: SafeMetadata`, `provenance: DatasetProvenance?`, `status: DatasetStatus`, `created_at: UTC`, `retired_at: UTC?`。`SourceType = PDF / JSONL / CSV / JSON / FACTORY`（Factory 只记录来源，不要求运行该包）。 |
| `task.py` — `Task` | `task_id: UUID`, `scope_id: UUID`, `dataset_id: UUID?`, `source_item_id: str?`, `task_type: TaskType`, `input: Payload`, `expected_output: Payload?`, `evidence_refs: tuple[EvidenceRef, ...]`, `metadata: SafeMetadata`, `request_key: UUID?`, `created_at: UTC`。`TaskType = PDF_QA / QA / INTERACTIVE / OTHER`。dataset/source item 同空或同非空；交互 task 无 dataset 并有命令幂等键。 |
| `experiment.py` — `Experiment` | `experiment_id: UUID`, `scope_id: UUID`, `name: str`, `description: SafeText?`, `dataset_id: UUID?`, `agent_version: str?`, `git_commit: str?`, `dirty_tree: bool?`, `model_snapshot: ModelSnapshot?`, `prompt_snapshot: PromptSnapshot?`, `retrieval_snapshot: RetrievalSnapshot?`, `tool_snapshot: ToolSnapshot?`, `dataset_snapshot: DatasetSnapshot?`, `evaluator_snapshot: EvaluatorSnapshot?`, `request_key: UUID`, `status: ExperimentStatus`, `plan_manifest_ref: ArtifactRef?`, `planned_run_count: int?`, `plan_closed_at: UTC?`, `total_run_count: int`, `succeeded_run_count: int`, `failed_run_count: int`, `cancelled_run_count: int`, `timed_out_run_count: int`, `evaluation_completed_count: int`, `stats_version: int`, `created_at: UTC`, `started_at: UTC?`, `finished_at: UTC?`。这些 snapshot 是计划配置；计划封存及统计口径见 §6。无数据的实验只接收无数据集 Task；计划配置变更建新实验。 |
| `run.py` — `Run` | `run_id: UUID`, `scope_id: UUID`, `task_id: UUID`, `experiment_id: UUID?`, `series_id: UUID`, `retry_of_run_id: UUID?`, `attempt: int`, `request_key: UUID`, `execution_mode: SYNC / ASYNC_JOB`, `job_system: str?`, `job_id: str?`, `thread_id: str?`, `workflow_run_id: str?`, `nat_trace_id: NatTraceID?`, `relay_root_uuid: str?`, `status: RunStatus`, `dispatch_status: DispatchStatus?`, `dispatch_updated_at: UTC?`, `version_counter: int`, `created_at: UTC`, `started_at: UTC?`, `finished_at: UTC?`, `error_type: str?`, `error_message: SafeText?`, `input_ref: ArtifactRef?`, `output_ref: ArtifactRef?`, `artifact_refs: tuple[ArtifactRef, ...]`, `effective_snapshot: EffectiveRunSnapshot?`, `trajectory: Trajectory`（投影；root UUID 同一列）。输入/输出只保存授权、不可变的安全引用，不复制正文；`SUCCEEDED` 必须有最终结果持久化证据，见下。 |
| `trajectory.py` — `Trajectory` | `run_id: UUID`, `trace_id: str?`, `relay_root_uuid: str?`, `trace_format: ATOF_JSONL / OTLP / null`, `trace_uri: SafeURI?`, `root_link_status: RootLinkStatus`, `event_completeness: EventCompleteness`, `atof_export_status: AtofExportStatus`, `event_count: int?`, `started_at: UTC?`, `finished_at: UTC?`, `exported_at: UTC?`。三种观测独立；时间是轨迹观察时间，不等于 Run 时间。 |
| `evaluation.py` — `Evaluation` | `evaluation_id: UUID`, `scope_id: UUID`, `run_id: UUID`, `evaluator_name: str`, `evaluator_version: str?`, `evaluator_snapshot: EvaluatorConfigSnapshot`, `judge_model: ModelRef?`, `metric_details: tuple[MetricResult, ...]`, `overall_score: float?`, `passed: bool?`, `status: EvaluationStatus`, `reasoning: SafeText?`, `error_type: str?`, `error_message: SafeText?`, `evidence_refs: tuple[EvidenceRef, ...]`, `result_ref: ArtifactRef?`, `request_key: UUID`, `created_at: UTC`, `started_at: UTC?`, `finished_at: UTC?`。Task/Dataset/Experiment 通过 `run_id` 关联读取，不重复存 FK。 |

`common.py` 定义 UUID/UTC/Digest、SafeURI、SafeMetadata、EvidenceRef、ArtifactRef、Payload 和共享限制。JSON 只允许有限深度、长度、条数/字节上限和有限浮点；解析拒绝 duplicate keys、NaN、Infinity、bytes 或任意 Python 对象。元数据为各对象的键/值类型白名单，例如语言、标签、生成方式；不接受随意 `dict[str, Any]` 透传、原始 cookie/headers、prompt、异常堆栈或 PII。`SafeText` 是经审核的截断文本/错误代码模板，不是对任意异常 `str()` 的承诺。`SafeURI` 只允许配置的内部 artifact/document/sink 定位符，不含凭据、临时签名、query/fragment；解析和鉴权在业务层，不接受任意 URL、路径穿越或自动下载。

- `Payload` 是 `{kind:'inline', value: JsonValue}`（仅受权小内容）或 `{kind:'ref', artifact_ref: ArtifactRef}`；SQL NULL 是未提供，JSON null 是明确值。`EvidenceRef` 含 `document_id`, 可选 `document_version` / `artifact_ref`、PDF 1-based `page_start/page_end` 和可选版本绑定 locator，不存全文。统一 `ArtifactRef` 为 `{artifact_id: UUID, uri: SafeURI, immutable_version: str, digest: Digest, media_type: str, content_encoding: str | null}`；非空 version 可为受控存储的版本令牌或受验证内容寻址版本，digest 必须由 Publisher 计算/验证，客户端提供的引用在绑定前重新授权验证，不能自报摘要；无压缩或纯二进制时 encoding 为 null。它不含 Job ID；旧 sandbox artifact 使用现有单独接口，不伪装为 Evolution Artifact。`DatasetProvenance` 仅保存 `factory_id?`, `generator_version?`。
- `MetricResult`: `name: str`, `metric_version: str`, `scale: MetricScale`, `status: SCORED | SKIPPED | ERROR`, `value: MetricValue?`, `reasoning: SafeText?`, `error_type: str?`, `error_message: SafeText?`, `evidence_refs`；同一 Evaluation 内 `name` 唯一。`MetricValue` 是严格判别联合：`{kind: NUMERIC, score: finite float}`、`{kind: BOOLEAN, passed: bool}`、`{kind: CATEGORICAL, label: str}`；布尔值不是数值 0/1。每项 `MetricScale` 均含 `scale_id`, `scale_version`, `kind`，NUMERIC 另含可空 `minimum/maximum/unit`，BOOLEAN 定义 PASS/FAIL，CATEGORICAL 定义允许的 labels；结果 kind/值须与尺度匹配。`SCORED` 必须有恰一 value；`ERROR` 必须无 value 且有安全错误类型；`SKIPPED` 无 value。可用 result_ref 保存原始 evaluator 输出，不能将其错误中的伪 0 当有效分数。Evaluation `SUCCEEDED` 表示评估执行正常完成，`overall_score` 可为 null；若存在须有限。支持独立 metric 判定及可选整体 `passed`，且评分不触发 Agent 重跑。指标错误是否使整个 Evaluation 失败由版本化评估策略明确；无总分不是失败。
- Experiment 的 snapshot 是不可变**计划**；`Run.effective_snapshot` 是实际生效配置与来源及相对计划的差异，定义见 §11。缺失用 null；已确认空列表和未知有区别。Run 的业务 ID/状态/错误与轨迹字段分开验证；`relay_root_uuid` 只在首次确认后固定，不因 trace 回填重跑。初次 `attempt=1` 且 `series_id=run_id`，重试需父记录。配置意义和跨行校验不靠 Pydantic 单对象 validator。
- 成功证据：`SUCCEEDED` 必须有 Publisher 已提交、按不可变版本读回并验证的 `output_ref`，含 Publisher 计算的 digest；异步路径还要有现有 JobStore 成功提交证据。Graph 返回不是最终业务提交。`input_ref` 可空，非空时在创建 Run 前发布、绑定且不可更改。摘要针对 Publisher 接收的逻辑字节，压缩/加密在存储适配层透明处理；敏感低熵内容的摘要须与引用同样访问控制，策略禁止时不得宣称成功。

## 4. Database Schema

五张表共用独立 `MetaData`，命名约定 `pk_` / `fk_` / `uq_` / `ix_` / `ck_`，不绑定现有 ORM/metadata。依据：`API/jobs/event_store.py:325–395` 与 `A/deep_researcher/sandbox/artifacts/store.py:165–194` 现有 Core `Table/Column/Index`；本机 `SP/sqlalchemy/sql/sqltypes.py:739–805,2238–2298,3619–3731`、`SP/sqlalchemy/sql/type_api.py:651–695`、`SP/sqlalchemy/dialects/postgresql/json.py:235–264` 提供下列类型/变体。设计用 SQLAlchemy `Table`, `Column`, `ForeignKey`, `ForeignKeyConstraint`, `CheckConstraint`, `UniqueConstraint`, `Index`；不要求新增 ORM 或 SQL-only 生产分支。

| 表中缩写 | PostgreSQL / SQLAlchemy Core |
|---|---|
| `U` | `UUID` / `Uuid(as_uuid=True)`。 |
| `V(n)`、`TXT` | `VARCHAR(n)` / `String(n)`；`TEXT` / `Text()`。SQLite 不依赖声明长度强制执行，应用层统一校验。源样本 ID 经验证保留原值并区分大小写。 |
| `I`、`L`、`B`、`F` | `INTEGER` / `Integer()`、`BIGINT` / `BigInteger()`、`BOOLEAN` / `Boolean()`、`DOUBLE PRECISION` / `Double()`；总分 finite 在业务层验证。 |
| `T` | `TIMESTAMP WITH TIME ZONE` / Core `DateTime(timezone=True)` 加 UTC TypeDecorator（SQLite 见 §12）。时间和 UUID 初值由服务端命令赋值；无隐式 DB `now()` 默认，方便并发同一时钟与跨方言测试。 |
| `J` | `JSONB` / `JSON(none_as_null=True).with_variant(JSONB(none_as_null=True), 'postgresql')`。对象/列表结构由 Pydantic 校验；完整替换或 CAS，勿假设原地改 dict 会持久化。非 null 的 JSON 列由命令显式写入 `{}` / `[]`，不用 SQL NULL 替代空对象；可空 JSON 未提供时用 SQL NULL。无 JSON GIN、JSON path 或方言专用默认值是业务前提。 |

下表 `N` = NOT NULL，`Y` = nullable；逗号并列的列采用完全相同的类型/nullable。**除明确标出的 PK、FK、UQ 外，所有列不唯一也不引用外表**。所有内部 FK `ON DELETE RESTRICT ON UPDATE RESTRICT`（不依赖 cascade）；所有表的 `scope_id` 为业务鉴权域，不 FK 到既有身份数据库。`scope_id`、Task/Dataset/Experiment 归属、Run 重试身份均写入后不可变；跨表同域和 dataset 一致性由受控 repository 在事务内读取并验证，不宣称仅靠 FK 可保证，禁止旁路生产写入。

| 表 | 完整列定义（列：类型，nullable；键） |
|---|---|
| `evolution_datasets` | `dataset_id: U N PK`; `scope_id: U N`; `name, version: V(128) N`; `schema_version: V(32) N`; `source_type: V(24) N`; `manifest_ref: J N`; `sample_count: L N`; `metadata: J N`; `provenance: J Y`; `status: V(24) N`; `created_at: T N`; `retired_at: T Y`. |
| `evolution_tasks` | `task_id: U N PK`; `scope_id: U N`; `dataset_id: U Y`（复合 FK，见下）；`source_item_id: V(512) Y`; `task_type: V(32) N`; `input: J N`; `expected_output: J Y`; `evidence_refs: J N`; `metadata: J N`; `request_key: U Y`; `created_at: T N`. |
| `evolution_experiments` | `experiment_id: U N PK`; `scope_id: U N`; `name: V(128) N`; `description: TXT Y`; `dataset_id: U Y`（复合 FK，见下）；`agent_version, git_commit: V(128) Y`; `dirty_tree: B Y`; `model_snapshot, prompt_snapshot, retrieval_snapshot, tool_snapshot, dataset_snapshot, evaluator_snapshot: J Y`; `request_key: U N`; `status: V(24) N`; `plan_manifest_ref: J Y`; `planned_run_count: L Y`; `plan_closed_at: T Y`; `total_run_count, succeeded_run_count, failed_run_count, cancelled_run_count, timed_out_run_count, evaluation_completed_count, stats_version: L N`; `created_at: T N`; `started_at, finished_at: T Y`. |
| `evolution_runs` | `run_id: U N PK`; `scope_id: U N`; `task_id: U N`、`experiment_id: U Y`（复合 FK，见下）； `series_id: U N`; `retry_of_run_id: U Y`（复合自 FK，见下）；`attempt: I N`; `request_key: U N`; `execution_mode: V(24) N`; `job_system: V(64) Y`; `job_id, thread_id, workflow_run_id, relay_root_uuid: V(512) Y`; `nat_trace_id: V(32) Y`; `status, dispatch_status: V(24)`（前 N 后 Y）；`dispatch_updated_at: T Y`; `version_counter: L N`; `created_at: T N`; `started_at, finished_at: T Y`; `error_type: V(128) Y`; `error_message: TXT Y`; `input_ref, output_ref: J Y`; `artifact_refs: J N`; `effective_snapshot: J Y`; `trace_id: V(512) Y`; `trace_format: V(24) Y`; `trace_uri: V(2048) Y`; `root_link_status, event_completeness, atof_export_status: V(24) N`; `event_count: L Y`; `trace_started_at, trace_finished_at, trace_exported_at: T Y`. |
| `evolution_evaluations` | `evaluation_id: U N PK`; `scope_id: U N`; `run_id: U N`（复合 FK，见下）； `evaluator_name, evaluator_version: V(128)`（前 N 后 Y）；`evaluator_snapshot: J N`; `judge_model, metric_details: J`（前 Y 后 N）；`overall_score: F Y`; `passed: B Y`; `status: V(24) N`; `reasoning: TXT Y`; `error_type: V(128) Y`; `error_message: TXT Y`; `evidence_refs: J N`; `result_ref: J Y`; `request_key: U N`; `created_at: T N`; `started_at, finished_at: T Y`. |

| 表 | UQ、非唯一 Index（不重复 PK/UQ 隐式索引）与 CHECK |
|---|---|
| datasets | UQ `(scope_id,name,version)`；索引 `(scope_id,status,created_at)`；CHECK `sample_count >= 0`、状态/来源枚举、`retired_at` 仅在 RETIRED 且该状态必填。名称/version 冲突不修改旧版本，按 §19 比较不可变创建字段及 manifest 引用。 |
| tasks | UQ `(dataset_id,source_item_id)`、`(scope_id,request_key)`（对于数据集导入命令键为 SQL NULL，可有多行）；索引 `(scope_id,created_at)`；CHECK dataset/source item 同空，dataset 非空时 request_key 为空，dataset 为空时 request_key 必填；task type 枚举。 |
| experiments | UQ `(scope_id,request_key)`；索引 `(dataset_id)`、`(scope_id,status,created_at)`；CHECK 状态枚举；六个计数和 `stats_version` 非负，四类终态计数之和 `<= total_run_count`；`plan_manifest_ref`、`planned_run_count`、`plan_closed_at` 三列全空或全非空；非空时 count > 0，RUNNING/COMPLETED 必须已封存；COMPLETED 必须已封存且 `total_run_count=planned_run_count`、四类 Run 终态数之和等于总数；终态时间和时间顺序见下。统计与来源一致性及计划封存通过事务保证，不声称 CHECK 单独能做到。 |
| runs | UQ `(scope_id,request_key)`、`(scope_id,series_id,attempt)`；复合候选键和外键见下。索引 `(scope_id,retry_of_run_id,task_id,series_id)`、`(task_id,created_at)`、`(experiment_id,status,created_at)`、`(scope_id,job_system,job_id)`、`(scope_id,relay_root_uuid)`、`(status,dispatch_status,dispatch_updated_at)`。CHECK 首次 `attempt=1 AND retry_of_run_id IS NULL AND series_id=run_id`，否则 `attempt>1 AND retry_of_run_id IS NOT NULL AND retry_of_run_id<>run_id`；`version_counter>=0`、`event_count IS NULL OR event_count>=0`、状态/dispatch/format 及三种轨迹观测枚举；`status <> 'SUCCEEDED' OR output_ref IS NOT NULL`。该 CHECK 只确保列非空，引用形状、结果真实提交、归属及 Publisher digest 匹配必须在受控服务验证。同步要求 `dispatch_status/dispatch_updated_at` 为空，异步要求 `dispatch_status` 与 `dispatch_updated_at` 必填；`job_system` 与 `job_id` 在异步提交确认前可均为 NULL；绑定 Job 时须在同次事务同时写入二者，绑定后均非空且不可改变；同步 Run 的二者均为 NULL。`relay_root_uuid` 可空且非唯一，不依赖外部 ID 的全局唯一性。 |
| evaluations | UQ `(run_id,request_key)`；索引 `(run_id,evaluator_name,evaluator_version)`、`(scope_id,status,created_at)`；CHECK 状态枚举；仅 SUCCEEDED 可有非空 `overall_score`/`passed`，但 SUCCEEDED 的两者**均可为 NULL**；FAILED 要求 `error_type`。`metric_details` 的尺度/版本与联合类型由 Pydantic 校验。不对 `(run_id,evaluator_name,evaluator_version)` 唯一。 |

适用于实验/Run/Evaluation 的 CHECK：`started_at` 若有则 `>= created_at`；RUNNING、Run/Evaluation 的 SUCCEEDED 及 Experiment 的 COMPLETED 必有 `started_at`，待开始状态不得有 `started_at`；`finished_at` 当且仅当该对象业务终态必填，且 `>= coalesce(started_at,created_at)`。Run FAILED/TIMED_OUT 要有 `error_type`。轨迹 `root_link_status=LINKED` 必须有 root UUID；`UNKNOWN` 必须无 root UUID，`CONFLICT` 保留已有 root UUID；`atof_export_status=EXPORTED` 仅当 format 为 ATOF_JSONL 且 URI、root UUID、exported_at 非空；导出成功**不证明事件完整**，不要求 event_count。轨迹时间只在两端都有时检查顺序。约束以显式 `IS NULL` / `IS NOT NULL` 写，避免 SQL UNKNOWN 绕过必填条件。

**Core 复合键（冻结）。** 保留单列 UUID PK；下表为额外 `UniqueConstraint` 和 `ForeignKeyConstraint`，不是多个独立单列 FK。全部 FK `ON UPDATE RESTRICT ON DELETE RESTRICT`；给引用侧添加对应左前缀索引，已有索引覆盖则不重复。

| 外键来源 | 外键列 | 目标候选键（显式 UQ） |
|---|---|---|
| Tasks、Experiments | `(scope_id,dataset_id)` | Datasets `(scope_id,dataset_id)` |
| Runs | `(scope_id,task_id)` | Tasks `(scope_id,task_id)` |
| Runs | `(scope_id,experiment_id)` | Experiments `(scope_id,experiment_id)` |
| Runs（父重试） | `(scope_id,retry_of_run_id,task_id,series_id)` | Runs `(scope_id,run_id,task_id,series_id)` |
| Evaluations | `(scope_id,run_id)` | Runs `(scope_id,run_id)` |

可空关系使用默认 MATCH SIMPLE：仅 dataset/experiment/retry ID 为 NULL 时跳过对应 FK；非空时 scope 必须相同。复合自 FK 强制父 Run 同 scope/task/series；事务另验父已提交且处于可重试终态、`attempt=parent.attempt+1`、身份列不可更新；`UNIQUE(scope_id,series_id,attempt)` 阻止并发分叉。rep 初次尝试各自独立 series。属于 Experiment 的 Run 在同一写事务内校验 Task 与 Experiment 的 dataset 完全一致（包括 NULL 对 NULL），两端 dataset 绑定创建后不可改；可空 FK 不能独自保证此等式，不引入哨兵或冗余可空键。历史可读 RETIRED 数据，禁止用它开新实验。所有读写须从已验证主体取得 scope 并做业务授权（FK 不等于 ACL）；artifact 由已授权引用行解析。索引与事务均不依赖 JobStore 同库。

## 5. Mermaid ER Diagram

```mermaid
erDiagram
    EVOLUTION_DATASETS o|--o{ EVOLUTION_TASKS : provides_samples
    EVOLUTION_DATASETS o|--o{ EVOLUTION_EXPERIMENTS : pins_version
    EVOLUTION_TASKS ||--o{ EVOLUTION_RUNS : executes
    EVOLUTION_EXPERIMENTS o|--o{ EVOLUTION_RUNS : groups
    EVOLUTION_RUNS o|--o| EVOLUTION_RUNS : retries_previous
    EVOLUTION_RUNS ||--o{ EVOLUTION_EVALUATIONS : receives_scores
    EVOLUTION_RUNS ||--|| TRAJECTORY_REFERENCE : projects_not_a_table
    EVOLUTION_DATASETS {
        uuid dataset_id PK
        string version
    }
    EVOLUTION_TASKS {
        uuid task_id PK
        uuid dataset_id FK
        string source_item_id
    }
    EVOLUTION_EXPERIMENTS {
        uuid experiment_id PK
        uuid dataset_id FK
        string status "COMPLETED is coordination completion"
        json plan_manifest_ref
        bigint planned_run_count
        bigint total_run_count
        bigint succeeded_run_count
        bigint failed_run_count
        bigint cancelled_run_count
        bigint timed_out_run_count
        bigint evaluation_completed_count
        json planned_snapshots
    }
    EVOLUTION_RUNS {
        uuid run_id PK
        uuid task_id FK
        uuid experiment_id FK
        uuid retry_of_run_id FK
        json input_ref
        json output_ref
        json effective_snapshot
        string relay_root_uuid
    }
    EVOLUTION_EVALUATIONS {
        uuid evaluation_id PK
        uuid run_id FK
        json metric_details "multiple MetricResult values"
        float overall_score "nullable"
    }
    TRAJECTORY_REFERENCE {
        uuid run_id "projection, not stored as a separate row"
        string root_link_status
        string event_completeness
        string atof_export_status
        string trace_uri
    }
```

- **Trajectory** 一 Run 一投影视图（可全无 trace），仅几个列即可定位 Relay 原始事实；拆表不增加信息，另建原始事件存储会重复 Relay。首版只选一个主要 sink 可查引用，完整性不由 Evolution 推导。
图中 `planned_snapshots` 是 Experiment 多个计划 snapshot 列的概念性合称，**不是新增数据库列**；`TRAJECTORY_REFERENCE` 是 Run 的概念投影，**不是表**。

- **Dataset / Experiment** 独立版本化：数据是稳定输入及样本清单，实验是一次针对该版本的配置与执行尝试。同数据可用不同模型、提示词和评分器做对照。
- **Task / Run** 分离：同一稳定样本允许 rep、重试、跨实验重复执行；运行失败不使样本本身失败或改 ID。
- **Evaluation / Run** 分离：一次执行可用多个 evaluator 或版本重新打分，不重跑 Agent，不覆写原分数；评分执行错误不能改变 Run 结果。

## 6. State Machine

业务状态采用持久化 CAS；不是“写入某状态”即可绕过前置。不同实体有独立状态，且 Dataset 生命周期不改变 Task 历史。重复事件应幂等返回，相同 `run_id` 对应不同规范化创建字段是冲突，不是创建新 Run（§19）。

| 对象 | 枚举与合法迁移 |
|---|---|
| Dataset | `ACTIVE → RETIRED`；初始 ACTIVE；RETIRED 是保留终态，不删除或改旧行以“重新激活”。新内容/恢复后可用新版本。 |
| Experiment | `DRAFT → RUNNING → COMPLETED / FAILED / CANCELLED / TIMED_OUT`；也允许 `DRAFT → CANCELLED`。`COMPLETED` 表示计划已封存、所有计划 Run 已到终态且协调完成，**不代表所有 Run 成功**；单个或多个 Run 失败不直接触发 Experiment FAILED。FAILED 专指协调/实验基础设施不可恢复错误，CANCELLED/TIMED_OUT 专指实验层取消/超时。终态不可重开。 |
| Run | `PENDING → RUNNING → SUCCEEDED / FAILED / CANCELLED / TIMED_OUT`；显式取消/超时可允许 `PENDING → CANCELLED / TIMED_OUT`。只有启动成功才进入 RUNNING；worker 预检查/排队失败可 PENDING→FAILED 并保留直接失败原因，不能伪造已运行。 |
| Evaluation | `PENDING → RUNNING → SUCCEEDED / FAILED / CANCELLED / TIMED_OUT`；执行前可 `PENDING → FAILED / CANCELLED / TIMED_OUT`。SUCCEEDED 仅表示评估执行完成，不要求总分或全部 metric 通过；非关键分项 ERROR 是否可共存由版本化评估策略决定。不存在 PARTIAL_SUCCESS；失败与 0 分分开表示。 |

**计划封存与统计快照。** 实验只在未封存的 DRAFT 登记 Run，封存并转 RUNNING 前不派发。按 §16 的独立不可变 manifest 验证 Run 清单逐项相等而非仅等数量；封存事务写入经 Publisher 验证的 `plan_manifest_ref`（其中包含摘要与不可变版本）、`plan_closed_at`、`planned_run_count` 并转 RUNNING；不另写摘要或版本列。拒绝空计划；封存后不增删、更换已登记 Run，失败重试进入新的后续 Experiment（或无 Experiment 时沿用独立 Run 重试）。实验取消/超时请求子 Run 停止，不直接宣称子 Run 已退出；子 Run 依据自身证据更新。只有已封存、清单一致且所有计划 Run 达终态才 CAS 为 COMPLETED。

统计快照在同一 Experiment 作用域内按**行**重算，不做事件增量：`total_run_count` 为已登记 Run 行数（含 PENDING/RUNNING、每次 retry/rep 均单独计数）；`succeeded_run_count`、`failed_run_count`、`cancelled_run_count`、`timed_out_run_count` 分别统计对应业务终态行。`evaluation_completed_count` 统计这些 Run 关联的 `status=SUCCEEDED` Evaluation **记录数**，同一 Run 多次成功评价分别计数；FAILED/CANCELLED/TIMED_OUT 评价不计入，评估是否通过、总分是否为空均不影响该数。Run 结束与评估完成时间不同，`evaluation_completed_count` 可在 Experiment COMPLETED 后继续增长，实验业务状态和 `finished_at` 不变；实验完成不等待评估完成。所有写入含创建 Run、终态变化、创建/终结 Evaluation、封存计划与统计重算都必须先在同一 DB 事务获得同一 Experiment 行的串行写入权：跨方言以条件 `UPDATE ... SET stats_version = stats_version + 1 WHERE experiment_id = :id AND stats_version = :expected` 获取写锁，冲突/SQLite busy 回滚重试后重新读取；随后执行子行变更，并在同一事务以一致视图 `COUNT` 重算并替换六个统计值，最后一起提交；纯重算只执行 COUNT 和替换。封存与 Run 创建使用同一锁并重新检查 `plan_closed_at IS NULL`；COMPLETED 前在锁内重算、核对所有 Run 终态，避免并发漏计。`stats_version` 为并发令牌，不是事件数；重算同一结果不会重复加计，重放只重算/返回原结果。不得只用未串行化的异步 COUNT 覆盖较新的快照；外部组件无法参与时，该保证尚未实现，须先完成接入测试。

同步 Run 的 `dispatch_status` 为 `NULL`；异步 Run 的非业务投递枚举为 `PENDING → ENQUEUED | NOT_APPLIED`：`PENDING` 表示已登记但入队未确认，`ENQUEUED` 表示已有调度接收证据并保留，`NOT_APPLIED` 表示已确认未入队。它不能把 `NOT_APPLIED` 当作业务终态，也不能把 `ENQUEUED` 当 Started；未知入队结果保持 PENDING 并对账。只有受权执行器收到可核验启动证据才写 RUNNING；调用 API 的 202/提交成功不是 Run 成功。同步执行器可直接按执行租约完成 PENDING→RUNNING。

- 允许显式有原因/鉴权的人工补偿，但不在正常 API 直接把终态改回 RUNNING；凡需要重新执行都用新 Run，设置 `retry_of_run_id`、继承 series 和 attempt。重试只从 FAILED / TIMED_OUT / CANCELLED（包含确认没有启动过的 cancelled）派生。SUCCEEDED Run 的重新评分使用新的 Evaluation，不重跑 Agent；确需重新执行相同任务时新建独立 Run/series 与请求键，不标记成故障重试。让取消中的任务进入终态须 worker 确认退出；取消请求本身不是退出证据。
- Run 状态写携带 `(from_status, to_status, version_counter)`，同一事务按 `run_id/status/version_counter` 条件更新并递增版本；Experiment 在 `stats_version` 串行锁内按旧状态更新；Evaluation 没有版本列，以 `evaluation_id` 与旧状态条件更新，终态不可重开，重复终态须比较已提交结果。只有影响 1 行或确认同值重放才成功。从 RUNNING 转为终态必须保留原来 `started_at` 并写 `finished_at`；业务终态仅保持终态或同值重放；先到终态后再到 RUNNING/其他终态是冲突/迟到 info，不覆盖。异常和取消需要执行结果/退出证据；DB 写入冲突通过重读处理，不当作 Agent 失败。
- Trajectory 有三个**正交**的观测：`root_link_status = UNKNOWN | LINKED | CONFLICT`；`event_completeness = UNKNOWN | PARTIAL | COMPLETE`；`atof_export_status = NOT_CONFIGURED | UNKNOWN | PENDING | EXPORTED | FAILED`。初始分别 UNKNOWN、UNKNOWN、按配置 NOT_CONFIGURED 或 UNKNOWN；仅可信 root 绑定得 LINKED，冲突保留原 root 并标 CONFLICT；只有具备受定义采集边界和完整性证据才可标 COMPLETE，start/end 或计数不能单独证明；只有 ATOF sink 的可信确认才能标 EXPORTED，不能从 subscriber 见过事件推断。OTLP 可有 trace_format/URI，但 ATOF 状态仍按 ATOF 实际配置/观测，不代替 OTLP 导出状态。迟到的可靠证据可改善未知/部分状态；重复与过时更新不抹除已确认事实，冲突/修复须审计。任何轨迹更新均不得修改 Run 业务状态。
- 幂等终止写：先确认外部业务结果提交，再在 Evolution 单库事务同时写入已验证不可变 `output_ref` 和 Run 成功状态；外部提交与该事务不假装原子。随后 best-effort 回填轨迹引用；回调在后台重试，不阻塞 subscriber。重复 trace 或两不同 root 争抢一个 Run 时保留第一个可信关联、标冲突并告警（仅标识/安全错误摘要），禁止覆盖抢绑；旧值修复需受审计命令。

## 7. NAT Adapter Interface

以下为**拟议** `deep_researcher_agent.evolution.adapters.nat.NatEvolutionAdapter` 类型签名，不创建真实实现；建议以 `typing.Protocol`, `dataclass(frozen=True, slots=True)`, `collections.abc`、异步方法为主，避免依赖 NAT 内部私有对象。持久端口 `EvolutionStore` 后续用 Core 实现，下列对象是协议，不是输出代码。Pydantic 模型是 API 边界；请求上下文是只含已授权 canonical ID 的可序列化对象。下列 `RunStart.context` 是可信服务内部上下文，`run_id` 由服务端预分配并持久交付/记录，不允许外部请求任意指定；服务端必须在可能丢失响应前持久化恢复所需映射。

```python
@dataclass(frozen=True, slots=True)
class EvolutionContext:
    scope_id: UUID
    task_id: UUID
    run_id: UUID
    experiment_id: UUID | None = None

@dataclass(frozen=True, slots=True)
class RunStart:
    context: EvolutionContext
    execution_mode: Literal["SYNC", "ASYNC_JOB"]
    request_key: UUID
    retry_of_run_id: UUID | None = None
    input_ref: ArtifactRef | None = None

@dataclass(frozen=True, slots=True)
class RunObservation:
    context: EvolutionContext
    status: Literal["running", "succeeded", "failed", "cancelled", "timed_out"]
    observed_at: datetime
    job_system: str | None = None
    job_id: str | None = None
    thread_id: str | None = None
    workflow_run_id: str | None = None
    nat_trace_id: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    output_ref: ArtifactRef | None = None
    effective_snapshot: EffectiveRunSnapshot | None = None
    artifact_refs: tuple[ArtifactRef, ...] = ()

class NatEvolutionAdapter(Protocol):
    def create_run(self, start: RunStart) -> Run: ...
    def record_run(self, observation: RunObservation) -> Run: ...
    async def execute(
        self,
        run_id: UUID,
        operation: Callable[[], Awaitable[T]],
        *,
        session_id: str | None = None,
        input_value: Any = None,
    ) -> T: ...
    def handoff_to_dask(self, run_id: UUID) -> EvolutionContext: ...
```

`create_run` 先在一个事务解析/建 Task（新交互）、登记 Run/幂等键并提交 PENDING；`execute` **不创建第二业务 Run**，按已提交记录/执行租约调用 `workflow_scope(..., metadata=whitelist(...))` 或既有 `run_workflow(...)` 包住原操作，并把原操作的参数与返回值原样传递。`operation` 可以包 `session.run(...)/runner.result()` 或 worker `_execute_agent`，但**不能仅包 graph 返回**：最终成功以现有异常/取消/明确结果与产物持久化状态判定，执行期只写 RUNNING 启动观测；完成由上层持久化结果与终止分支确认，graph 返回不等于业务提交成功（`A/deep_researcher/agent.py:342–439`；`API/jobs/runner.py:994–1138`）。业务失败保留原异常传播，不吞掉、不重试原业务操作。同步适合按 prompt 返回的应用边界；async worker 是独立生命周期，不能以 submit HTTP 协程结束判断同步 Run。`record_run` 接受处理后的业务观察并做 CAS；执行状态与 trace 分别审核，记录缺失/冲突显式返回。

`handoff_to_dask` 显式复制/校验 ID 为普通 JSON 可序列化字段，随原 `job_args` 或独立可选参数传递，**不使用 ContextVar 作为跨界载体、不修改 NAT JobStore 对象或从全局读 Run**。worker 在业务执行前调用 `record_run`/受控执行租约建立 ENQUEUED→RUNNING 的证据，再注入 metadata。调用前落库/后 enqueue 不能原子：先提交 create，再入队；入队明确失败则记录 NOT_APPLIED，结果不明则 reconciler 查原 job/dispatch 证据，不可盲目再创建/再执行。业务 `request_key` 用于按 §19 比较创建命令并查找已有记录；未知 job ID 需有幂等 dispatch token 或安全补偿，不能把所有 5xx 当未送达。worker 取消、超时、会话续写、`workflow_run_id=job_id`、Dask ContextVar 的既有缺口由调用/观测明确，不重写它们的 ID 或 checkpoint；业务输入输出、Job 状态/输出与 `job_events` 仍归原系统。保持 `run_id` 与 Job ID 异名异义、允许 `job_id=NULL`。

C 的边界补充：NAT 数据集可注册 dataset loader，执行运行时对本地/远程执行没有通用 per-item before hook。`SP/nat/plugins/eval/runtime/evaluate.py:214–250` 在 `run_one` 读 `item` 后仅调用 `session.run(item.input_obj)`，故**分配 per-item Task/Run 和注入的时点必须在 Agent workflow 调用之前**。冻结自有 Evolution Eval Runner（§15.2）：在应用层取完整 item、绑定并封存，然后由 Runner 包裹 NAT session 调用并显式把白名单 ID 交给 Relay 根边界。保持 `item.input_obj` 原类型，不假定 NAT 会传播 `full_dataset_entry`。NAT CLI 不提供 Evolution 绑定保证；评分后补 ID 或改动 NAT 核心均不允许。

## 8. Relay Adapter Interface

**拟议 `deep_researcher_agent.evolution.adapters.relay.RelayEvolutionAdapter`**。依据：`R/runtime.py:263–292,334–392` 的单一 metadata merge、`nemo_relay.subscribers.register(name, callback)` / `deregister`（`SP/nemo_relay/subscribers.py:141–187`）、`ScopeEvent` 的 `uuid,parent_uuid,metadata,timestamp,scope_category`（`SP/nemo_relay/_native.pyi:777–828`）、`R/config.py:129–164` ATOF sink 和 `A/deep_researcher/sandbox/artifacts/store.py:64–98` 外部引用方式。这些仅是现有 API；不将未验证的属性当稳定协议。

```python
@dataclass(frozen=True, slots=True)
class RootObservation:
    relay_root_uuid: str
    scope_id: UUID
    run_id: UUID
    started_at: datetime | None
    # 仅白名单 metadata；不保存/处理 event 正文

class RelayEvolutionAdapter(Protocol):
    def start(self, recorder: Any) -> None: ...
    def attach_run(self, run_id: UUID, context: EvolutionContext, *, sink: TraceSink) -> None: ...
    def on_event(self, event: ScopeEvent | MarkEvent) -> None: ...
    def on_root_end(self, root: RootObservation, *, ended_at: datetime | None) -> None: ...
    def reconcile(self, *, run_id: UUID | None = None, limit: int = 100) -> None: ...
    def stop(self) -> None: ...
```

`start` 注册一个进程级固定名的 subscriber，回调只做受上限控制的筛选、复制必要 ID、投递进程内队列；**不在 callback 调 DB/await 网络/阻塞**，满队显式计数/告警而不抛弃已排队内容，正常停止先注销并隔离 worker 后 drain 有时限的本地队列，失败保留为未完成而非假成功。关闭和并发重建要和 plugin 生命周期协调；不读取原 endpoint/凭据或凭据化 URL。`attach_run` 在发起对应 workflow **之前**把已持久化的 Run/context 交给本地 registry，随后应用层调用既有 `relay.run_workflow(..., metadata=...)`；仅塞入若干白名单 ID（如 `evolution.schema.v1.run_id/task_id/experiment_id/dataset_id`），不能覆盖内置键/传任意 metadata；native 层额外按需从 `nemo_relay.scope` 取可信 `ScopeHandle.uuid` 直接回填，subscriber 是补充与故障恢复，不能假定 callback 的事件完整或顺序。

`on_event` 是内存状态候选，不是事务提交：先核验 signed-internal scope/run 绑定、限制 metadata key/value 长度及类型、解析 UTC timestamp、只保留有限结构（sink/framework/name、UUID/parent、start/end）。用 `uuid` 与 `parent_uuid`、start/end 分开建树；同进程为 race-safe registry，同一 root 的迟到/重复 event 通过单调水位去重，乱序允许 forward parent，暂时缺 parent 放 pending 有界集合，不能把“seen root”字面推断成“Event 已导出”。慢速 DB 持久化在 subscriber event loop 外批量异步执行，只对受信 scope/namespace 采样，不序列化 data、annotated_request/response、完整 attributes、body 或 prompts，也不依靠时间戳覆盖 Run 状态。`on_root_end` 只更新轨迹闭合候选；事件可先 start 再见 end，还要与 sink flush 确认分开。

`reconcile` 可离线扫描 ATOF（文件身份、位置、partial JSONL）或读取支持的实际 trace API，以 root UUID 定位、parent_uuid 重建树，记录 event_count 时须明确计数口径（建议按事件类型和 UUID 去重，0 不等于完整）；有缺失证据仅将 `event_completeness` 记为 PARTIAL，无法判断则 UNKNOWN；ATOF 导出是否成功独立记录。`trace_uri` 是配置的安全受控 sink URI（本地路径/受权对象存储/支持的 OTLP 查询引用），不可由事件正文构建任意 URL；不假定 Relay 存有 OTLP 远端 root 内容。为 root 与 run 形成固定关联，持久化 `SET ... WHERE relay_root_uuid IS NULL` 或匹配原值，不用迟到 root 改业务状态。一次导出含多 root，不能读取整个文件冒充该 Run 或写出总条数到其他 Run。隐私按 `R/privacy.py:34–112` 既有边界处理，不用 metadata 携带秘密、用户正文或可重放链接。Dask worker 与原 API 进程分别订阅各自可观察的 sink；跨进程需各自入库/引用协调，不依赖 fork 的 ContextVar。

## 9. Evaluation Adapter Interface

**拟议 `deep_researcher_agent.evolution.adapters.evaluation.EvaluationAdapter`**。现有 `EvalInput` / `EvalInputItem` / `EvalOutput` / `EvalOutputItem` 在 `SP/nat/data_models/evaluator.py:44–86`、`SP/nat/plugins/eval/data_models/evaluator_io.py:27–49`；`@register_evaluator` 提供 `EvaluatorInfo.config/evaluate_fn`（`SP/nat/builder/evaluator.py:23–31`）；NAT `SP/nat/plugins/eval/runtime/evaluate.py:575–625` 及 `evaluate` 返回 awaitable。兼容现有 `EvalOutputLike` 的 Item 用 `id, score, reasoning, error`，Pydantic 实现可直接返回 `EvalOutput`；新 adapter 不重写 LLM judge 或聚合公式。

```python
@dataclass(frozen=True, slots=True)
class EvaluationRequest:
    scope_id: UUID
    evaluator_name: str
    evaluator_version: str | None
    evaluator_snapshot: EvaluatorConfigSnapshot
    request_key: UUID  # 一次批量评估尝试；item 的 UUID 键由调用方持久绑定

@dataclass(frozen=True, slots=True)
class EvaluationBinding:
    eval_item_id: str
    run_id: UUID
    request_key: UUID  # 对该 item 持久保存的唯一请求键

class EvaluationAdapter(Protocol):
    async def record(
        self,
        request: EvaluationRequest,
        raw: EvalOutputLike | None,
        *,
        bindings: Sequence[EvaluationBinding],
        evaluator_error: EvaluationFailure | None = None,
    ) -> tuple[Evaluation, ...]: ...
    async def evaluate(
        self,
        request: EvaluationRequest,
        eval_input: EvalInput,
        evaluator: Callable[[EvalInput], Awaitable[EvalOutputLike]],
        *,
        bindings: Sequence[EvaluationBinding],
    ) -> tuple[Evaluation, ...]: ...

class EvaluationFailure(Protocol):  # 建议类型化原始异常/状态，不存任意异常 repr
    error_type: str
    safe_message: str | None
```

**映射单位为 item：** NAT `EvalInput` 可包含多个 Run 的 items；适配器 `evaluate` 返回每个条目的独立 Evaluation，不把整批评分冒充一个 Run 的分数。`bindings` 必须与本次 EvalInput 的 item IDs 一一一致（NAT 故意保留重复 ID 时不隐式覆盖，要求 prepared ID 稳定唯一）；`record` 接受已有 EvalOutputLike 的各 item 结果并允许原始聚合对象/文件放安全结果引用。批量级开始/结束元数据在适配器自建结果文件或审计记录引用，原始 `<evaluator>_output.json` 按权限归档，不写入 Evolution 表已有字段之外的新列。`evaluate_item` 只评已存在的 Run；若该 Run 未由前置 NAT Adapter 登记，拒绝并记录缺失关联，不能自动建已成功执行。若评估器是逐项调用，可按该项调用原 evaluator 或构造单条 EvalInput，不改变它的计分规则；聚合 rerun 时仅登记新增评分 ID。evaluator 异常或取消，逐项保留已知结果并给未完成项 Evaluation 状态 FAILED/CANCELLED（不编造 0 分）；分项错误用 MetricResult 的 ERROR；只有服务可确认的终态才标 SUCCEEDED，无法确认的异常不得猜测退出。失败/取消后同一请求的重评使用新 Evaluation IDs/幂等键并记录版本，不覆盖失败旧记录。

`evaluate` 先检查请求、评估器身份与输入绑定，再在 DB CAS 建 PENDING/记 RUNNING（适当时复用已提交请求）。它调用原 evaluator 并返回/转换原协议，不改输出 id/分数/聚合规则；不重跑 Agent，也不能附加缺失的 Relay metadata。在 `EvalOutputLike` 是模型或 protocol 时用本地已安装的字段/getter 读取，不假定具体 class。run_id 永不从 full_dataset_entry 或评分器上下文拿。

**错误区分（必须）：** FreshQA `B/freshqa/src/evaluator.py:695–696,718–719,742–743`、DeepSearchQA `B/deepsearch_qa/src/register.py:608–629,676` 有把“缺输出/评估器异常/LLM 异常”编码为 `score=0.0` 和 reasoning 中 `error` 字符串的既有路径，故无法单从 score 判断真零。适配器不能把所有 reasoning.error 一概改 FAILED（有的 evaluator reasoning 正常带字段），优先观察显式异常/受控失败分类器、NAT known field `EvalOutputItem.error` 有值时对应 `metric_details`/评估 ERROR（不能把真实评零与错误混淆）；如果旧 evaluator 仅给 `reasoning.error` 且分数为 0，保留原始结果引用，标约定 SKIPPED/FAILED 需与 evaluator 定义确认，不能伪造成功。对 `EvalOutputItem.error` 有值同时给 numeric score 时只在受控原始结果引用保留该原值，标准化 metric 标 ERROR 且 value 为 null，不产生可信总分；缺失答案未检出期望证据是正常 0 还是 invalid 由 evaluator 决定。必要变更只通过独立 adapter/evaluator 的版本化输出，不批量改旧 evaluator。

`record` 支持原始 `EvalOutput` 配合 `bindings` 补录/重放（带受控错误状态），不是构造未知 Run 或改写输出来源；每个评估项按一 Evaluation 入库，批量聚合仅作其 `result_ref`（Publisher 生成的版本化原始文件引用），不把多 Run 批次均值作为每条 Evaluation 的 `overall_score`，不猜测覆盖写 NAT output_dir。Evaluation 使用 `evaluation_id` 唯一、可按 `run_id+request_key` 幂等，相同 Final 不重复入库，相同键不同 payload 拒绝；两个不同 evaluator/版本或有意重评是不同 ID；评估失败不会有分数或返真零。

## 10. Persistence Strategy

**最小写入流程。** 所有持久化由领域 service/repository 使用 SQLAlchemy Core `engine.begin()`（短事务），不借 `EventStore`、`SummaryStore` 或 `SqlArtifactStore` 的独立 session/commit API 拼“大事务”。单次调用可跨多个短事务，但不能宣称整体原子；每个事务只做本库变更。

| 操作 | 顺序、事务和幂等 |
|---|---|
| Dataset Version | Publisher 先发布不可变原始对象及列出各对象 ArtifactRef 的 Dataset Manifest；事务外先按不可变版本读取并验证 manifest 与所需权限；短事务内重新校验授权和引用绑定并 INSERT dataset，不在数据库事务中等待对象存储。`(scope,name,version)` 冲突按 §19 比较不可变创建字段与经验证的 manifest 内容，相同返回已有版本、不同拒绝；外部写入不与 DB 原子。 |
| 创建 Task、Experiment 与 Run | 导入 Task 按 dataset/source item 唯一键并比较不可变字段；交互 Task、Experiment、Run 使用 UUID 请求键及 §19 的事务冲突比较。Experiment 先 DRAFT；Run 先 PENDING、异步 dispatch=PENDING，所需 input_ref 在创建前发布且绑定不变。相同创建命令返回原实体，不同命令冲突；不从键派生业务 ID，不重新执行。 |
| Async submit + Dask | 提交前已提交 Evolution Run 绑定 request key。复用现有 NAT JobStore `submit_agent_job` 路径，预先确定 job_id 或拿到其返回后事务写 `job_system/job_id`；不把 JobStore 行复制到 Evolution。Adapter 在现有入队成功证据后 CAS/dispatch 标记 ENQUEUED；worker 在真正启动前声明/租用并写 RUNNING 证据。DB 入队前/后崩溃在 PENDING 可恢复，不自动新建 Run。 |
| Run 结果与状态 | Publisher 发布最终结果并按不可变版本读回验证 `output_ref.digest`；异步路径另确认 JobStore 成功 CAS；之后才在 Evolution 事务内一起写 output_ref 和 SUCCEEDED。跨存储不原子：提交成功而 Evolution 更新失败可由具备同一版本、授权和业务提交证据的 reconciler 补写，不重跑 Agent；发布失败或提交结果未知时不得 SUCCEEDED。失败/取消/超时须依据相应证据；错误仅安全摘要。 |
| Evaluation | Evaluator 结束得到各项结果后，与对应 Run 绑定验证后按条目/幂等键在短事务 INSERT PENDING→最终状态。若当次启动未登记可先提前登记（随后调用），否则在完整输入可验证后幂等 upsert CAS；结果文件和 DB 不是原子，先持久化不可变的原始结果/错误片段，再提交各 Evaluation 指向它，再重试关联，失败记录不伪成功。已有评估重放只读/幂等，新增 evaluator 或版本重新评估另建 ID。 |
| Relay Trace 回填 | subscriber/worker 在别的事务 CAS 更新 Run 的 `relay_root_uuid`/trace 列；短事务失败重试，与业务终态互不等待。Root UUID 首写胜出、Null 可回填、同值幂等，未关联/冲突作为待查而非假完整。不把事件写入表，只有根引用、导出状态、计数等最小元数据。计数在终态导出后由具体 sink 更新。 |
| Experiment 汇总 | 按 §6 使用同一 Experiment 行事务串行化计划封存、子行变更及 COUNT 快照；无重复增量计数。协调器显式确认计划完整并封存后，仅所有已登记 Run 终态才可 COMPLETED；失败 Run 不导致 Experiment FAILED。Evaluation 可在完成后新增，统计仍按锁内重算更新，不改变终态/完成时间。 |

`RecordScope` 由已验证 principal 给出，不接受请求 body 任意 UUID 越权；先用现有 auth/owner/准入约束取得可授权标识，再进入 adapter。`scope_id` 可来自稳定系统命名空间，不直接使用未文档化的主体身份字段。Task 输入在授权下读取，metadata 的白名单/过滤先于比较和入库。数据库隔离的用户授权与错误持久化分开：禁止将秘密塞入请求或输出。保留错误只限枚举和不会回显密钥/正文的摘要，未清洗的异常留在受权日志。

**幂等分层。** 不只是数据库唯一键：API/JobStore/Dask 重试 + adapter/worker 重试可能重复调用；同幂等键相同语义 payload 返回同资源，冲突拒绝，CAS 终态只允许同值/无操作；不要以“更新成功”掩盖第二次已无用。数据库保证的是**唯一键和 CAS 写一次**，不能凭空保证外部 Agent/LLM/tool 的单次执行。上层的重试策略和取消重发继续归现有系统，Evolution 不自行再执行失败 Agent。

**非原子补偿。** PG 自身事务可涵盖本公司相关表，但不能涵盖文件、S3、Artifact Store、Relay 导出、NAT JobStore/Dask 或 Eval 子进程。对 Dask：先记录 PENDING intent，后 enqueue；明确未接收可标 NOT_APPLIED 再按原 API 允许的重试语义处理（不自动复用“失败”请求直接再交给 Dask）；结果未知保持 PENDING 由对账查同一 job ID、任务状态/未来和交付证据；确认已消费转 ENQUEUED；若 Dask 丢失或 worker 失联，不从调度层猜测 Agent 是否做事，使用 fencing/幂等、显式业务失败或授权重试（新 Run）。无新增 dispatch 表时，以 Run 自身状态/版本/原 job ID 做最小补偿；若需要多 attempt 投递审计且五表不够，作为新增表评审项，不在本设计偷偷扩表。Dask 不保证跨进程 ContextVar、不保证 exactly-once；worker fencing 和所有权继续使用现有 admission/JobStore，不在 Evolution 重做它。

**删除、外键、存储边界。**

- Job 到期/删除发生在 `job_info` / `job_events` / `job_access` 等原库，Evolution 不 FK 它们；`job_id/workflow_run_id/thread_id` 是保留的引用字符串，清理后仍可读历史但需标“原 Job 可能已清理”，不承诺从已清理的 JobStore 取回报告/事件。`thread_id` 或 checkpoint 删除只影响会话恢复。`job_system` 命名未来 MCP 等不同 job 来源，不能仅一个 `job_id` 混为全局外键。
- Dataset 默认 RETIRED，不物理删历史；`evolution_tasks` 和 `experiments` FK RESTRICT，避免有引用时删 version。任务内容可能含敏感输入，删除/匿名化和法律保留属于显式受权流程。现有五表无完整删除审计/擦除模型：若必须删除含数据 Task 或原字节，不能靠改不可变行或依赖级联；标记未可读状态、撤回 URI 权限、清理受管 blob，并另设计所需的脱敏墓志/操作记录。`retired_at` 不等于已删字节，旧实验与审计继续可见须符合权限和保留政策。同内容新版本仍是新 dataset_id/version，不覆盖旧行。
- Artifact/trace/dataset/result URI 是配置的引用，不把字节或完整文件正文塞进 DB；metadata 记录安全定位、digest、类型和必要权限域。写入内容必须是不可变对象（或经支持的版本指针）并先验证归属；旧 sandbox `job_id+artifact_id` 读取继续沿用现有 guardrails（`API/routes/jobs.py:1297–1326`、`A/deep_researcher/sandbox/artifacts/store.py:64–98`）；Evolution Publisher 引用独立按所属 Evolution 行的 scope 授权，不借用该 job 路由。元数据可先存在而 blob 暂缺/被保留期回收，需表现不可读，不能自动重建。Evolution 的五表事务并不使 Artifact Store 的 SQL 与对象存储事务原子；如无内容版本/授权接口，可通过独立自有发布器写版本化对象并只存安全引用，不假定普通 PDF 上传现在就是 artifact。禁止将临时签名 URL 落库。

## 11. Reproducibility Strategy

**快照规则。** Experiment Snapshot 是脱敏、不可变的**计划配置**，不是对运行时事实的承诺，也不是重放代理所需的秘密或代码副本；部分字段不收集时用 null/unknown。`Run.effective_snapshot` 是每次执行实际可观测配置、差异及其来源，如数据源筛选/工具集、model 端点版本；二者分开保存、按字段比较。不得把未知值替换为全局默认后声称已验证；当前默认配置可以记为配置意图，运行时版本需有实际观测证据。已有 config YAML/环境变量中的密钥在读取前排除，不进入快照或比较材料。

| Snapshot 项 | 可取得来源与失败处理 |
|---|---|
| Git Commit / Dirty Tree / Agent Version | 在可信构建/部署记录 commit、dirty 状态（Nix/容器不保证 `.git` 可读，则 null）；`agent_version` 可用已安装包元数据（当前 2.2.0，P0-01）或发布版本，不把它等同 commit；部署可变/dirty 要显式标真。 |
| Model IDs | 按角色记录 provider `model_id`、可选 deployment/revision、来源配置/运行时观测；`A/deep_researcher/register.py:222–242` 的模型引用和 Relay 可见请求模型可作线索；provider 内部版本仍可能未知，别把模型名当不可变权重版本。 |
| Prompt 版本 | 保存各角色 source ID 与可取得的不可变版本；确需验证持久化模板时使用 Publisher ArtifactRef，不渲染用户消息、不把提示词全文/秘密写 DB；来源 `A/deep_researcher/agent.py:185–193` → `common/prompt_utils.py:37–55`。缺失用 unknown。 |
| Tool Set | 保存本次生效工具名称的有序集合、来源包 revision（可取得时）和脱敏配置。来源：`A/deep_researcher/register.py:193–210,259–270` 与 `data_source_registry.py:148–155,193–253`；无统一工具谱系时 revision=未知。 |
| Retrieval Config / Embedding / Reranker | 保存配置中可观测 backend、filter/top_k、集合/index scope、模型名和版本或 unknown；不能把 Foundational RAG 外部 reranker 模型猜成已知（`sources/knowledge_layer/src/register.py:100–128,220–270,363–475,605–635`；`foundational_rag/adapter.py:308–339`；`llamaindex/adapter.py:540–548`；`nemo_retriever/_local_client.py:390–395,440–445`）。 |
| Dataset Version | Experiment 的 dataset_id 外键指向 Dataset 行；业务版本/schema 和 Publisher manifest_ref 从该行查询，不跨表复制。 |
| Evaluator Version / Judge | 保存 evaluator 注册名、代码/包版本（未知则 null）、不可变脱敏配置快照和 judge provider/model/deployment；现有两个注册入口证据 `B/freshqa/src/evaluator.py:465–470,804–829`、`B/deepsearch_qa/src/register.py:488–499,720–735`。不把 judge 同配置别名的未知后端版本伪造出来。 |

建议 typed snapshot:
`ModelSnapshot = {roles: {role: ModelRef | unknown}}`；`ModelRef = {provider?, model_id, deployment?, revision?}`；`PromptSnapshot = {entries: [{role, source_id, revision?, artifact_ref?}]}`；`ToolSnapshot = {names: list[str] | null, versions_by_name: {...} | null, config: JsonValue-Safe | null}`；`RetrievalSnapshot = {backend?, config: JsonValue-Safe | null, embedding: ModelRef | null, reranker: ModelRef | null, index_version?}`；`DatasetSnapshot` 只记录运行计划中非 Dataset 行字段（如选样规则），Dataset 身份通过 FK 查询；`EvaluatorSnapshot = {entries: [{name, version?, config: JsonValue-Safe | null, judge: ModelRef?}] | null}`；`EvaluatorConfigSnapshot = {config: JsonValue-Safe | null}` 为 Evaluation 创建时实际使用的不可变脱敏配置，不重复 evaluator_name/version/judge_model。空列表是确认“没有 evaluator”，null 是未知；无法确认角色/工具完整集合时用 null 而非空。全部 Pydantic forbid extra、限制集合/长度。`EffectiveRunSnapshot` 保存 `{snapshot_version, observed_at, fields, differences}`：`fields` 按 model/prompt/tool/retrieval 分别记录 `value | null`、`evidence_source: CONFIG_RESOLUTION | RUNTIME_OBSERVATION | UNKNOWN`、`source_ref?`（受控安全定位）和 `observed_at?`；`differences` 对每个可比较字段记录 `path, planned_value, effective_value, comparison: SAME | DIFFERENT | UNKNOWN, reason?, source`。计划与实际值均脱敏；未知不可假设相等。完整记录实际可观测项和变化，禁止将用户正文、secret 或临时 URL 放入；实际不一致并不自动修改计划快照或宣告错误。写入 RUNNING 前尽可能捕获已解析配置，运行时发现新事实后在终态前按 CAS 补充，终态后只允许带来源与审计的追加观测修正；不声称现有源码已暴露所有运行事实。

**快照一致性。** 幂等比较使用 §19 的类型化值比较，不对业务请求或配置计算 hash；可选发布的 Prompt 文件才由 Publisher 验证持久化内容。摘要算法和字节定义只在 §18 维护，不能把密钥纳入可持久化配置或摘要。

## 12. SQLite Compatibility

业务实现以同一 Core 类型与 repository 为路径，PostgreSQL 和 SQLite 的差异集中在编译类型/连接设置，不维护两套 schema、SQL writer 或 SQLite-only 逻辑。

- **已确认 API（本机 SQLAlchemy 2.0.50）：** `Uuid(as_uuid=True)` 默认对支持 native UUID 的 Postgres 使用 UUID，对 SQLite 的 fallback 使用 CHAR(32) 并转换 Python UUID（`SP/sqlalchemy/sql/sqltypes.py:3619–3713`）；`JSON` 可用 `.with_variant(JSONB, 'postgresql')`（`type_api.py:651–695`、`postgresql/json.py:235–264`）；DateTime `timezone=True` 不等于 SQLite 保存了时区（`sqltypes.py:739–805`）。不用 PostgreSQL-only UUID, ARRAY, INET、GIN、`ON CONFLICT`、`ILIKE`、`gen_random_uuid()`、server-generated timestamps 或部分索引作为唯一正确性路径。
- **类型细节：** 采用 §4 `json_type`；`none_as_null=True` 防 JSON null 混淆 SQL NULL。`DateTime(timezone=True)` 加 UTC `TypeDecorator`，写入规范化 UTC 微秒无 aware 转换偏差，读取恢复 tz-aware UTC；时间比较与 ordering 要在 SQLite/Postgres 相同，不依赖字符串排序偶然一致。`Double`、`BigInteger`、Boolean 有 SQLite 等价类型；JSON 序列化必须是等价 canonical JSON 且反序列化后通过 Pydantic；SQLite JSON 不用于必要查询，若今后 JSON query 需新工程决策。`Uuid` 数据库格式不能被外部当成协议格式。
- **约束/并发：** SQLite 需要每个连接启用 `PRAGMA foreign_keys=ON`（SQLAlchemy connect/pool checkout 事件）；不依赖 SQLite 默认关闭外键。用普通 `UniqueConstraint`/FK/CHECK、短 `BEGIN` 事务和条件 UPDATE CAS；不能依赖 `FOR UPDATE`。按数据库忙碌/SQLAlchemy 可重试异常重置事务/有界重试；避免持事务等待外部调用。若 WAL/busy_timeout 成为选型，这是连接配置，不是业务分叉，需联调验证。SQLite 单写锁适合开发/低并发，不是多 worker 生产并发或高可用保证；Dask 多进程共享 SQLite 并非推荐组合。
- **迁移和测试：** 本仓库没有统一 migration 框架。P0-03 不创建表/迁移；未来实施按 §16 使用显式 Core 版本迁移和独立技术元数据表，不以 `create_all` 冒充升级；不修改 NAT/JobStore/Checkpoint SQL。SQLite 测试须实际启用 FK 后验证复合外键、唯一键、CHECK、rollback、CAS 重试和 datetime/null 行为；PostgreSQL CI 是生产约束验收，不能只以 SQLite 测试通过声称一致。SQLite 不保证事务跨 ATTACH 库、网络/S3 或 Dask；同一事务边界原则仍适用。

## 13. Test Requirements

**本阶段不编写、不运行测试**；下面是 P0-04 实现接受标准后的最小覆盖。测试路径未来可放 `tests/deep_researcher_agent/evolution/`（新目录不在 P0-03 创建）；遵守 `pyproject.toml:127–148` 的 pytest importlib/async auto，外部 PostgreSQL 标 integration，既有 CI 需含这些用例。适配器可复用 Relay 现有 tmp-file 隔离方式和 SQLite/Postgres 测试模式，不调用真模型、网络或线上库。

1. **Pydantic/ID：** 版本 UUID 验证、canonical serialization、naive 时间/重复 JSON key/NaN/超额深度长度/extra 字段拒绝；元数据白名单拒绝 secrets 字段/不合格 URI；null 和空集合未混淆；稳定 ID 和 NAT `_repN`/真实源 ID 冲突；Publisher 对实际字节的 SHA-256 已知向量、发布者不可伪造摘要与读回损坏检测。
2. **表与状态：** 在 SQLite（FK on）和 PostgreSQL 验证 PK/FK/UQ/CHECK、dataset/source 唯一、复合 retry FK、一 Task 多 Run/一 Experiment 多 Run/一 Run 多 Evaluation、不同 evaluator 同 run 重评、终态不回 RUNNING、重复 CAS 幂等、并发同 request key 只一成功、payload 冲突拒绝、终态重放不改时间/分数；同 scope/task/experiment/dataset 及 session/dataset 跨表验证；Job/Checkpoint/Events 表不被新建或写入。Run 延迟 Relay start/end 和重复回填不改业务状态；乱序 parent、缺事件、多个 root 抢绑、计数 partial 均覆盖。
3. **Adapter/NAT：** 原 Agent 输入输出、tool 执行、错误传播和 Job 行为回归不变；sync 和 Dask 序列化传 Evolution ID 不依赖 ContextVar；worker 重启/提交异常/入队成功但 DB 未确认时 `PENDING` 不自动重做 Agent；Job 成功但 Run 持久化失败可补写；清理 Job/Checkpoint 后 Evolution 行仍可读且没有失效 FK；Job 入队失败与取消/超时/中断状态证据；agent graph 返回后外层校验/产物失败仍不得 SUCCEEDED。
4. **Relay：** 实际注册/注销 `nemo_relay.subscribers.register`、只注入白名单且不覆盖内置 metadata；root UUID 可从可信 scope handle 或 subscriber 确认；不读正文不写完整 event；慢 DB 下 callback 有界/不阻塞、shutdown drain/丢失/排队满行为；parent_uuid 重建、ATOF 部分行/追加多 run/OTLP 缺失、轨迹未导出不改业务终态；清理后 subscriber 不再泄漏；隐私测试覆盖事件正文/metadata 和错误信息。
5. **Eval：** 在 `run_one`/对应操作之前构造 bindings，缺失 run 映射宁可阻断被跟踪执行也不能评分后补造；NAT EvalInput/EvalOutput 两方向转换保持原 item score/id/reasoning，多个 Run items 不混总分；真实 0 分、skipped、`EvalOutputItem.error`、异常+0、timeout/cancel 区分；重复评分/版本不同的新记录；原始结果文件不覆盖、不可读 URL、不假定 evaluator 收到 Relay metadata；已有 FreshQA/DeepSearchQA 语义不因 adapter 改变（仅新增测试或不改旧源码）。
6. **Reproducibility/兼容：** commit 缺失/不可读 Git/脏树未知正确为 null/true/dirty，不伪造当前模型版本；快照和引用脱敏不漏 API Key/Token/密码/环境主机；Snapshots 空列表 vs 未知；SQLite-only 行为与 Postgres 差异测试、无 PG-only SQL 的返回/排序/并发限制；测试不连接真实外部服务，生产错误消息不泄漏敏感原值。

**P0-03-R1 必须新增的具体验收场景：**

1. 计划清单含 1000 个 Run，部分 SUCCEEDED、部分 FAILED/CANCELLED/TIMED_OUT：封存后终态齐备时 Experiment 为 COMPLETED 而非 FAILED；各计数精确、重放/并发重算不双计。测试重试只可登记到后续实验，封存后拒绝向旧实验加行；模拟漏登记的计划清单时拒绝封存。
2. Evaluation 的 `overall_score=null`，多个带尺度和版本的数值/布尔/分类 MetricResult 正常完成时可 SUCCEEDED；验证 scale 不匹配被拒绝、空总分不转失败。
3. 真正得分 0.0 以 SCORED/NUMERIC 保存；evaluator 明确报错但输出 0.0 时以 ERROR/无标准化数值保存，原值仅保存在安全原始结果引用；旧 evaluator 信息不足时不得猜测成功。
4. Experiment 计划模型、Prompt 版本/ArtifactRef、Tool Set、Retrieval 与 Run 实际值不一致时，四项差异、各自来源和观测时间均可追溯；缺失实际值为 UNKNOWN 而非 SAME，计划 snapshot 不被覆盖。
5. 模拟 Agent Graph 成功返回，但结果发布、读取、摘要验证或 JobStore 最终提交失败/结果未知：Run 不得 SUCCEEDED；之后真实持久化完成且安全引用经 Publisher 验证成功才可 CAS 成功。校验 `input_ref/output_ref` 非正文、拒绝跨 owner 或可变/过期引用。
6. 同一 Run 多 evaluator、多版本和同 evaluator 有意重复评估均生成独立 Evaluation；相同幂等键重放不覆盖历史，新的成功评价在 Experiment 已完成后仅增加正确的 evaluation 统计，不改变完成状态/时间。
7. 分别模拟 root 已关联但事件缺失、事件已记录但 ATOF 未导出、ATOF 已导出但完整性未知，确保三轴独立且任意迟到/重放事件不改变 Run 状态；同步覆盖 PostgreSQL 与启用 FK 的 SQLite。

## 14. Open Questions

1. **同步发现边界与结果持久化：** 普通 NAT serve/CLI 的 per-request 包装落点是受支持的 NAT 扩展/既有权衡还是仅由 API adapter 包装；Chat/Deep 注册函数与 runtime 之间存在 NAT 内部边界。当前 JobStore 结果不自动提供不可变 ArtifactRef，需评审同步和异步路径的结果发布器、授权与不可变版本来源、hash 使用的逻辑字节编码、跨存储失败补偿；在这些证据可用前不能声称能将 Run 标为 SUCCEEDED。取消/断线超时退出证据及一个 turn 与 `thread_id` 的关系仍需验证。
2. **Evaluation 的粒度与批量协调：** 本设计一 EvalInput item 对应一 Evaluation，多个指标归入 `metric_details`，NAT 批次聚合可放结果文件；独立批量记录表超出五表。R2 已选择自有 Runner，仍需验证与 CLI 的执行/导出 parity；不能靠 monkey-patch NAT 私有局部函数。
3. **实验协调实现：** R2 规定非空不可变 manifest、封存前完整比对、封存后重试进新实验；manifest 作为被授权计划来源，但业务调用者提供的计划是否符合真实需求仍需业务校验。何种不可恢复协调错误属于 Experiment FAILED、统计串行化成本及终态后评估更新的权限/保留策略需联调。
4. **Trace 可观察性：** ATOF 文件/对象存储 vs OTLP 的 `trace_uri` 规范、哪些 exporter 能事后生成稳定 OTLP trace ID、root subscriber 与 Relay plugin 启动/关闭次序、多 worker 汇总、缺失/冲突恢复与保留期。若目前订阅/导出接口无法观测真实 flush/文件完整性，需要独立受权 sink 引用或离线索引，而非假定可用。
5. **删除与多租户：** 授权域如何落到 `scope_id`、跨用户协作/管理员能力和数据保留；是否要求删除输入/评测内容的可审计合规流程，以及内容被删除后保留哪些 ID/哈希；当前五表取消物理级联，Dataset RETIRED 不是字节删除。Artifact/document 发布器、访问策略和 URI 权限需与现有上传/artifact 分开定界。
6. **Repro 完整性：** 实际部署提供哪些 commit/config/tool/index/evaluator 证据，远端 provider 版本无法确切获取时在 UI/查询层如何表达 unknown；计划配置变更须新 Experiment，实际配置偏差记 Run 快照，但差异达到什么程度需要阻止执行仍待决策；以及在不把 secret 写盘前提下如何区分凭据/部署政策变化。
7. **范围/数据迁移：** 后续是否纳入 MCP Job、离线导入的旧 NAT eval 文件、原生非评测的独立 Deep workflow；谁负责任务调度重试与 reconciliation（不在 Evolution 内实现 Temporal 式调度）；R2 选择独立 migration 元数据表与显式升级命令；生产 DB URL 是独立配置还是复用、以及在正式实现前对 Postgres 权限/备份/迁移做设计评审。

---

**审查证据与契约优先级：** §15 保留 R2 的源码事实；涉及协议字段、发布与幂等的现行规范以 §3–6、§18–21 的 R3 契约为准。未证实的运行时事实及产品/部署策略仍须评审，不得把静态可行性当成实现或集成测试通过。

## 15. Source Feasibility Verification

以下路径 `SP/` 指本机 `.venv/lib/python3.13/site-packages/`，静态证据基于 NAT 1.8.0、Relay 0.8.0、SQLAlchemy 2.0.50；不是对未来版本的保证。本节所有测试均为**未来实现的最小测试建议**，本次未运行 Agent/迁移或进行写入型测试。

### 15.1 Artifact Publisher：结论为独立 Publisher

| 问题及结论 | 源码、真实接口与边界 | 新增代码 / 兼容风险 / 最小测试 |
|---|---|---|
| 非 Sandbox 发布：底层可由调用者手工构造 Artifact 并调用 `put`，但没有现成通用受权发布流程 | `A/deep_researcher/sandbox/artifacts/{manifest.py,manager.py,models.py,store.py}`：`ManifestEntry.path` 是 sandbox 绝对路径；`ArtifactManager._harvest/_capture` 从 sandbox 下载、限制路径/大小/MIME、做清洗及计算摘要；`SqlArtifactStore.put(artifact, data)` 不要求 sandbox 连接但 Artifact/表需要 job_id、sandbox_path 等模型字段。普通 Agent 返回值不会自动成为该 artifact。 | 需要新 Publisher 和可验证 ownership；直接复用 manager 会伪造 sandbox/job 语义；最小测试：非 sandbox 字节发布和授权读取，不启用 sandbox。 |
| 不可变版本：**现状无保证** | `store.py:151–243` 用 `artifact_id` 主键和 `(job_id,sha256)` 非唯一索引；`blob_store.py:129–151` 以 job/artifact 为 key 调 `put_object`，未携带 version ID、条件写或对象锁。无显式更新接口不等于存储/管理员层不可变。 | 新增不可变版本发布与受控版本读取；不同 S3 服务版本/条件写行为不同；测试覆盖覆盖尝试、竞争写及具体部署后端版本能力，缺失能力 fail closed。 |
| Job 清理后读取：**现有 API 不保证** | `API/routes/jobs.py:1295–1347` 先 `authorize_job_access` 再 `store.get(job_id,artifact_id)`；`API/jobs/access.py:370–395` 先 `job_store.get_job`，不存在即 404，且仅 `REQUIRE_AUTH=true` 强制 owner；`store.py:334–372` 和 `API/routes/jobs.py:1749–1759` 还按保留期清理 artifact。底层行残留不等于 API 可访问或有保留承诺。 | Evolution 新读取入口按所属 Evolution 行的 scope 授权及独立 retention；风险为遗留数据被旧 cleanup 删除；测试清理 Job 后 Evolution 引用仍可读、越权拒绝。 |
| Artifact ID 证明 owner：**不能单独做到** | Artifact 模型/`artifacts` 表记录 job_id 而非 principal；`get(job_id,artifact_id)` 限定所属 job；`authorize_job_access(job_store, db_url, job_id, principal)` 在启用认证时从 job_access 验证 owner。知道 artifact_id 不是授权凭证；关闭认证时无 owner 强制。 | 新 Publisher 按已授权 Run/Experiment 的 `scope_id` 解析，不信任调用者提供的 URI/owner；scope 到 principal 的映射尚须产品授权设计；测试同 ID 跨 scope、缺 job、auth 开关。 |
| 内容 Hash：**捕获路径计算，不是存储端全链路保证** | `manager.py:_capture` 对经处理 `data` 计算 `hashlib.sha256(data).hexdigest()` 后填 Artifact；`store.py:put` 信任调用者提供的 sha256、不重新校验；S3 元数据也只是传入值，`open_bytes` 不验 hash。旧值仅能反映 manager 送交的数据，不能作为新 Publisher 的可信证明。 | 新 Publisher 按 §18 对逻辑字节计算并读回验证；风险是清洗/编码后内容与原始返回值不同；测试故意篡改字节、错误 digest、二进制/UTF-8。 |
| SQL 与 Blob 故障：仅有 best-effort，不能视为原子 | `SqlArtifactBlobStore.put` 返回 bytes，`SqlArtifactStore._insert_metadata` 一次 SQL INSERT/commit（content 同行）；`S3ArtifactBlobStore.put` 先 `put_object`，SQL 后插入；异常调用 `delete` 补偿，清理也可能失败或进程中途崩溃。`find_by_digest` 查后写且 UQ 不保证并发去重；未知提交结果不能盲删。 | 新 Publisher 使用不可变唯一版本、可验证重试与显式对账，失败不误报成功；默认不自动删除疑似 orphan，回收需受控审计和活跃发布保护；测试 SQL commit 未知、S3 成功/SQL 失败、进程中断和并发重放。 |
| PDF 上传：不是结果 Publisher | `API/routes/documents.py:upload_documents` 经 `validated_upload_batch` 将临时文件传 `BaseIngestor.submit_job(..., config={cleanup_files: True,...})` 并返回 ingestion job/file IDs；`sources/knowledge_layer/.../adapter.py` 是具体摄取路径。未见该路径创建上述 sandbox artifact 或提供统一可复现版本。 | 需要独立摄取与 Publisher 桥接（如以后需要），不得假定已有原始 PDF 保留；测试 mock ingestor 验证无隐式结果引用。 |

**选择：独立 Publisher，而不是直接或扩展复用 `SqlArtifactStore`。** 后者的 job/sandbox 必填、清理和 owner 权限绑定与独立实验结果寿命不兼容；改造其共享表/清理路由会扩大风险。独立实现仍可复用现有依赖、S3 客户端配置模式及流式读写思想，但不借用旧 artifacts 表或自造 job。具体存储接口和 fail-closed 恢复见 §16；这是设计，不声称后端已有这些保证。

### 15.2 NAT Eval per-item 绑定：冻结独立 Runner

| 问题及结论 | 源码和真实接口 | 新增代码 / 兼容风险 / 最小测试 |
|---|---|---|
| 公开 before-item hook：检查范围内**未找到** | `SP/nat/plugins/eval/runtime/evaluate.py:EvaluationRun.run_workflow_local` 的 `run_one(item)`、`wrapped_run(item)` 均是局部函数；`session.run(item.input_obj)` 仅传 input；`callback_manager.on_prediction(item=..., output=...)` 在结果产生后调用。`SP/nat/data_models/evaluator.py:EvalInputItem` 有完整项，但 evaluator 是执行后消费。 | 新 Runner；NAT 版本升级可能改变数据结构；测试 item 输入相同且 id 不同，确保无按内容猜测绑定。 |
| workflow 能否包装：**可在应用层包装，不改 NAT** | `SP/nat/builder/workflow.py:Workflow.run(message, runtime_type=...)`、`Workflow.from_entry_fn` 和项目 `A/deep_researcher/register.py:deep_research_workflow` 的 `@register_function`/`FunctionInfo.from_fn(_run)` 允许业务组合；但 NAT CLI 仅给 wrapper `input_obj`，不能可靠得到唯一原 item/rep。 | 新增应用层入口或 Runner 外层包装；不能修改 input schema 偷塞元数据而声称透明兼容；测试原类型/返回值、相同输入和并发隔离。 |
| session 前完整 item：**自有 Runner 可以；现有 CLI 无公开外部钩子可取得** | `DatasetHandler.get_eval_input_from_df` 生成 `EvalInput.eval_input_items`；本机 `run_one` 在调用前持有 item，但其为私有局部闭包。`SP/nat/runtime/session.py:SessionManager.session(...)`、`session.run(message)` 可由应用组合调用。 | 新 Runner 遍历 item 并预绑定；不是 monkey patch 或复制 NAT 私有函数；测试在 fake `session.run` 前断言 item→run 映射已提交。 |
| rep：**每个展开 item 分配独立 Run/series** | `SP/nat/plugins/eval/dataset_handler/dataset_handler.py:setup_reps` 对 DataFrame ID 增 `_repN`；`_preprocess_eval_input`、自定义 loader 路径不应假定都经相同展开。 | 新验证器以展开后的唯一 item ID 建映射；拒绝空/重复 ID，独立复跑和失败 retry 分开；测试 DataFrame reps、自定义 loader、重复/伪造 suffix。 |
| Run Context→Relay：**通过 Runner 新建外层应用 root，显式 metadata** | `R/runtime.py:run_workflow(..., metadata=...)`→`workflow_scope`→`_semantic_scope`→`nemo_relay.scope.push(metadata=_safe_value(...))`。现有 Deep workflow 的 `_run(query)` 没有 metadata 参数；Chat 和异步 Job 的根封装不同。 | Runner 在同一进程、调用 session 前用受控外层 scope/边界传 `scope_id/run_id/...`；不改 NAT，不能依赖输入自动传递或跨进程 ContextVar。`run_workflow` 不直接返回 handle，首选 handle 方案需应用侧新边界，详见 §15.3；测试 async task context 隔离与重复 root。 |
| 不改 NAT 核心可靠性：**可行但尚未验证生产 parity** | `SP/nat/plugins/eval/runtime/builder.py:WorkflowEvalBuilder.from_config(config)` / `get_evaluator`；`SP/nat/builder/evaluator.py:EvaluatorInfo.evaluate_fn`；`DatasetHandler`、`EvalInput/Output` 和 `SessionManager` 可继续复用。 | 实现独立编排、取消/并发、结果转换及兼容 callback/export；版本/输出/资源管理存在差异风险；以固定 stub 比较 NAT CLI item 输出与自有 Runner，再故障/取消测试。 |
| CLI 边界 | 原 `nat eval` 保留原本批次和评测能力，但没有可证明的前置 Evolution binding；新 Runner 选择复用现有 evaluator（不重做 NAT Eval），用显式绑定交给 EvaluationAdapter。 | 不修改 CLI，不宣称 CLI 输出可事后安全反推 Run；测试 CLI 结果无 binding 时拒绝导入为已跟踪 Evaluation。 |

**最小 Runner 顺序：** 使用 loader/DatasetHandler 得到完整、经过 rep 处理的 EvalInput；逐项验证非空唯一 ID、授权、dataset/task 关系，预分配 Run UUID、业务请求键和 binding，在首次创建前持久保存于受控批次清单；登记 Run 行，发布并封存 manifest（§16）；对每项先确认 Run，开启 Relay 外层根，再 `async with session_manager.session(...) as session` / `async with session.run(item.input_obj) as runner` / `await runner.result()`；按可配置并发处理取消和失败；发布/验证结果后写终态；保留 NAT 标准 EvalInput/Output 给已注册 evaluator，并将输出与原先的 binding 一一关联。重复评分仅新建 Evaluation，不触发 Agent 重跑。受控 mock 在无真实模型下测试；NAT workflow 提取 JSONPath、trajectory、usage/callback 与输出文件等 parity 须逐项实现或明确不支持，禁止宣称自动等同原 CLI。

### 15.3 Relay root 与 exporter

| 结论 | 源码和真实接口 | 新增代码 / 兼容风险 / 最小测试 |
|---|---|---|
| root 首选获取 handle | `R/runtime.py:workflow_scope(...)` yield 的 `_AgentScopeLifecycle.handle` 是 `nemo_relay.scope.push(...)` 返回值；`SP/nemo_relay/_native.pyi:ScopeHandle.uuid`。`run_workflow` 返回 operation 结果而不是 handle，且 `_run_at_request_boundary` 会建立隔离 stack/task。 | 新应用拥有的请求边界须在**同一真实根 scope 内**读取 handle.uuid 并保存；可设计扩展 app 的 relay runtime 提供 root-observer 回调或等价受控 wrapper，不能在外层盲目访问另一个 scope。`push` 异常被 runtime 吞掉时 handle 为 None，不得假装关联成功。用 stub/synthetic scope 验证 handle、嵌套和异常。 |
| subscriber 备选 | `SP/nemo_relay/subscribers.py:register(name, callback)/deregister(name)`；`ScopeEvent.scope_category`, `uuid`, `parent_uuid`, `metadata`，`R/logging.py:log_event` 为项目 subscriber 示例。仅将有白名单 ID 且被验证的 root start 作为候选。 | 新 subscriber 和受限队列；可能丢包/乱序、名称冲突、异步关闭丢事件；测试重复 start/end、缺 parent、队列满、不同 Run 冲突；不得存完整 event。 |
| metadata 的真实位置 | `R/runtime.py:_semantic_scope` 先合并语义字段和传入 metadata，再 `_safe_value` 后传 `scope.push`；`API/jobs/runner.py:run_relay_workflow(...metadata={...})` 已为异步 job 传现有键；Deep workflow `_run` 不自动提供 Evolution ID。 | 应用接入点显式添加白名单且不覆盖保留键；不假设子 scope 自动复制 metadata。测试启动前 ID 已存在、root metadata 与预绑定一致。 |
| 多 worker | `R/runtime.py:_run_at_request_boundary` 用新 task/stack；Python ContextVar 不跨 Dask 进程。 | 新调用层使用经身份验证的可序列化 Run context 与持久化 Run 绑定，每 worker 独立订阅/回填；不改 JobStore core。测试双进程或隔离模拟、重放/租户错配。 |
| ATOF flush/export | `R/bootstrap.py:shutdown_async/shutdown` 分别调 `plugin.clear_async/clear`；`SP/nemo_relay/_native.pyi:AtofExporter.force_flush()/shutdown()` 说明 stream 超时仅记录日志，未必报错；`subscribers.flush()` 只等 subscriber，不是 exporter ack。plugin 初始化配置下未见向应用公开逐 root 成功回执。 | 新受控 sink/只读对账与可验证的具体 root 数据位置；可将 flush 作为尝试，只有受信 sink 确认该 root 的数据持久落盘/远端 ack 才标 EXPORTED，不等于事件 COMPLETE。模拟 stream timeout、文件截断、远端无 ack。 |
| 缺失、乱序、重复 | `ScopeEvent` 提供 parent UUID 与 start/end，不能保证任意 start/end 的完整顺序或 sink 完整性。 | 保留 UNKNOWN/PARTIAL、按 `(uuid,scope_category)` 处理生命周期候选并限界排队，root 冲突不覆盖；可用持久 sink 复核恢复，不能从时间接近猜 ID。测试重复、end 先于 start、root 永久缺失及恢复。 |

### 15.4 迁移与复合键可行性

| 结论 | 源码和真实接口 | 新增代码 / 兼容风险 / 最小测试 |
|---|---|---|
| 独立版本迁移，不引入 Alembic | `mcp/src/deep_researcher_mcp/job_store.py:JobStore.init/_ensure_schema` 在 PostgreSQL 事务用 `pg_advisory_xact_lock`，维护 `mcp_schema_migrations(component,version,applied_at)` 并执行 DDL；`A/deep_researcher/sandbox/artifacts/store.py:SqlArtifactStore._ensure_table` 的 `MetaData.create_all` 仅初始化，非完整升级工具。 | 新独立 migration runner 与 `evolution_schema_migrations` 技术元数据表（非第六张业务表），不碰 MCP 表；MCP 用 asyncpg/PostgreSQL，不能原样照搬 SQLite。测试空库、重放、并发、故障回滚及未知未来版本拒绝启动。 |
| 跨 scope 完整性 | `SP/sqlalchemy/sql/schema.py:ForeignKeyConstraint/UniqueConstraint`、`SP/sqlalchemy/sql/sqltypes.py:Uuid`；Evolution 为新表，现有 JobStore/Checkpoint 不承担 FK。 | 按 §4 新增复合键；SQLite 必须 `PRAGMA foreign_keys=ON` 每连接启用，MATCH SIMPLE 的 nullable 行需业务验证；测试每条 FK 的跨 scope 写入直接失败与 NULL 分支，再测 ACL 拒绝越权读取。 |

## 16. Final Implementation Decisions

以下为本轮静态审查后**冻结候选**，仍需架构评审；不代表代码、基础设施或运行验证已存在。

1. **Publisher。** 独立 Publisher 的 `publish(scope_id, purpose, publication_key, content, media_type, content_encoding) -> ArtifactRef`、`open_verified(scope_id, authorized_owner, ref) -> bytes` 仅接受受控流/字节，不接受调用方摘要。按已授权的 Dataset/Task/Experiment/Run/Evaluation 行与 scope 解析引用；发布前使用已验证主体与受限 purpose 授权。后端必须实现唯一发布槽位的原子条件创建、不可变版本读取和保留保护，否则 fail closed；对象与 DB 不原子。按 §18 安全对账，不盲删、不重跑 Agent。旧 Sandbox 表不满足该契约。
2. **Manifest 精确定义。** 在 DRAFT 生成独立、不可变的 `PlanManifestV1`，字段 `schema_version='1'`, `scope_id`, `experiment_id`, `dataset_id|null`, `entries`；每项包含预分配 `run_id`, `request_key`, `task_id`, `series_id`, `attempt`, `retry_of_run_id|null`, `eval_item_id`（非 Eval 可用独立 plan item ID）、`rep_index`。ID 和请求键使用规范小写 UUIDv4，条目按 `run_id` 排序；run_id、request_key 与 item ID 各唯一，包含非空 entries；不得含正文/秘密。序列化按固定的 UTF-8 JSON 配置（排序键、拒绝重复键及非有限数、无额外空格）生成实际发布字节；完整性只使用 Publisher 返回的 `plan_manifest_ref.digest`，不额外计算业务摘要。
3. **封存与重试。** 先发布、授权读取并通过 Publisher 验证 manifest 引用；获取 Experiment 事务串行权，重新读取已登记 Run，以 `(run_id,request_key,task_id,series_id,attempt,retry_of_run_id)` 与 manifest 条目做完整集合等值比对，逐项检查 scope/dataset/唯一 item binding；item→run 映射以不可变 manifest 为权威。全部通过才原子写 plan_manifest_ref、count、封存时间并转 RUNNING；验证及提交间 Publisher 必须确保存储版本不可变且留存，失败则保持 DRAFT（可能有受控孤儿）。封存后禁止新增/删除/替换 Run；需要重试则后续 Experiment 的 manifest 包含新 Run 与老 parent ID，保留旧结果；同 scope/task/series、父终态及 attempt 连续由 §4 约束和事务共同保证。空计划不允许。该设计不需要第六张业务表；manifest 的可用性、版本不可变和 scope 保护是先决条件。
4. **Eval Runner 与 Relay。** 不 monkey patch NAT；不重写 evaluator。新 Runner 在 `session.run` 前构造 binding 和根 metadata，严格 per-item 与 rep，随后复用 NAT SessionManager、dataset/evaluator/output 协议；仅自有 Runner 承诺 Evolution 关联，原 NAT CLI 不承诺。handle 回填为首选，subscriber 为备选；三种 trace 状态独立。生产启用须通过 NAT 1.8.0 parity、作用域传播与 export 对账测试，否则 fail closed 或标 UNKNOWN，不得虚报。
5. **迁移。** 在 Evolution 使用的同一数据库新增技术表 `evolution_schema_migrations(component, version, checksum, applied_at)`，主键 `(component,version)`，checksum 固定于已审阅版本；迁移版本含确定性 Core DDL/显式迁移函数，禁止修改已发布版本，顺序升级并检查缺号/未知未来版本/checksum 漂移。采用显式运维命令，应用进程只检查兼容版本并拒绝不匹配，不在普通请求自动 DDL。PostgreSQL 事务级 advisory lock 用 Evolution 独立锁域、同连接事务中执行 DDL 与记录版本；SQLite 独占/`BEGIN IMMEDIATE` 串行 writer、每连接启用 FK，在受支持的事务 DDL 操作内同事务执行及记录；必要的 SQLite table rebuild 在维护窗口、外键校验后提交，实测不具事务语义的步骤必须单独定义可恢复流程，不得宣称万能原子。失败回滚后重试；备份和前向修复优先，不自动 destructive downgrade。该元数据表是技术设施，不增加业务实体，不使用/更改 MCP migration 表或引入 Alembic。

## 17. P0-04 Implementation Contract

| 实现交付物 | 基线源码 / 真实接口 | 新增代码及兼容风险 | 最小验收测试（实施时执行） |
|---|---|---|---|
| 五表与迁移 | `SP/sqlalchemy/sql/schema.py:Table/ForeignKeyConstraint`；`mcp/.../job_store.py:JobStore._ensure_schema` 仅作迁移模式参考 | 新 Core schema/独立 migration runner；SQLite/Postgres DDL/锁语义不同 | PostgreSQL + SQLite（FK on）空库升级、重复、并发、故障中断、未来版本、跨 scope 所有 FK 和 nullable dataset 一致性；不修改其他系统表 |
| Publisher 与安全读取 | `A/deep_researcher/sandbox/artifacts/store.py:put/open_bytes`、`API/jobs/access.py:authorize_job_access` 为旧系统行为，不是新授权接口 | 新独立发布器与 Evolution 行归属授权；后端版本/保留/条件写不一定可用 | 无 sandbox 发布、跨 scope 拒绝、Job 删除后读取、覆盖/损坏检测、提交未知与 orphan 故障注入，确认无不可变支持时 fail closed |
| Plan 与统计 | `SP/nat/plugins/eval/dataset_handler/dataset_handler.py:get_eval_input_from_df/setup_reps`；真实 NAT 没有本计划 API | 新 PlanManifestV1、封存协调和同事务 COUNT；高并发锁成本、数据集 loader 差异 | 1000 Run 混合终态完成；相同数量不同集合拒绝、重复 ID/rep、manifest 篡改/不可读拒绝、并发创建/封存及后续实验 retry |
| per-item 执行/评测 | `SP/nat/runtime/session.py:SessionManager.session`；`SP/nat/plugins/eval/runtime/builder.py:WorkflowEvalBuilder.from_config/get_evaluator`；`SP/nat/builder/evaluator.py:EvaluatorInfo.evaluate_fn` | 自有 Runner + adapters；NAT API 升级、CLI parity 与 callback 输出差异 | stub session 断言执行前 binding、并发同输入不同 ID、rep 独立；评分不重跑 Agent；无 binding 禁止事后猜测；无总分/真实零/异常零与多次 Evaluation |
| Relay 关联 | `R/runtime.py:workflow_scope/_semantic_scope`；`SP/nemo_relay/subscribers.py:register`；`SP/nemo_relay/_native.pyi:ScopeHandle/ScopeEvent/AtofExporter` | 应用 root-observer 接入及进程级 subscriber；关闭、丢包和 stream timeout 风险 | synthetic handle/root metadata、两 worker、缺 root/乱序/重复、flush 无 ack 和独立 trace 三轴；不复制完整 event |
| 部署及安全门禁 | `API/jobs/runner.py:_write_job_success_if_running_sync` 调用分支、`API/jobs/access.py:authorize_job_access`；现有 JobStore 不保证新结果引用 | 新执行边界/发布与权限接入，保持原 NAT JobStore/API/checkpoint 不变；auth-disabled 模式不能声称多租户强隔离 | Graph 成功但提交失败不得 Run 成功；scope principal 映射、无凭据日志、独立 retention、重放及丢失恢复；先通过架构安全评审再启用 |

**执行门禁：** 仅实现经评审批准的子集；不以源码分析代替验证，不创建新的 Agent Framework/Trace Collector/调度系统，不更改 NAT/Relay/LangGraph 核心，不修改 JobStore/checkpoint 或重复保存 job_events/完整 Relay Event。依赖兼容性另行处理，不属于本设计实现。R3 的精简与最终契约见下。

## 18. Hash Simplification

| R2 字段 | R3 决定及理由 |
|---|---|
| Dataset `content_hash`, `content_hash_version` | 删除；`manifest_ref` 指向 Publisher 管理的不可变 Dataset Manifest，其内的每个原始文件各有 ArtifactRef。Manifest 的摘要只在其自身引用内，不等于全部源文件字节的直接摘要；完整校验须逐个验证引用文件。 |
| Task `input_hash`, `input_hash_version`, `request_hash` | 删除；ID/来源键标识 Task，重放比较不可变实际输入等字段；ID 本身不证明内容相等。大型/敏感输入先发布为 ArtifactRef。 |
| Experiment `config_hash`, `config_hash_version`, `request_hash` | 删除；保存不可变脱敏计划快照并比较创建字段，不声称凭快照可还原秘密或远程版本。 |
| Run `request_hash`, `result_hash`, `result_hash_version` | 删除；请求比较初始字段，最终结果仅使用 `output_ref.digest`。 |
| Evaluation `evaluator_config_hash`, `evaluator_config_hash_version`, `request_hash` | 删除；以 evaluator 身份、版本、`evaluator_snapshot` 和 judge 比较请求；原始结果用 `result_ref`。 |
| Experiment `plan_manifest_hash`, `plan_manifest_hash_version` | 删除；`plan_manifest_ref.digest` 是 Publisher 对已持久化 manifest 字节唯一计算的摘要。 |

**唯一摘要规范：** Publisher v1 对其接收并读取验证的**逻辑字节**计算 `sha256:` + SHA-256 的 64 位小写十六进制；不加业务域前缀，不按业务类型另算。压缩、加密在受控存储层透明还原后验证同一逻辑字节；格式/编码记录在 ref。生成结构化内容时由调用方确定字节编码，Publisher 不替调用方规范化 JSON；同一字节同一算法用于 Dataset 原文件、Dataset/Plan Manifest、Run 输入/输出、Evaluation 原始结果及附件。`sha256:` 既标识算法也选择集中版本化的 Publisher 校验实现；未来更换规则引入新算法标识/协议版本并保留旧校验器，不改变历史 ref，不增加业务表版本列。不得将 digest 作为 ID、授权凭据、业务版本或跨租户全局去重键。digest 可能泄露低熵内容，需与内容同等访问控制。

**发布及未知提交对账（无额外业务表）：** 对 `(scope_id,purpose,publication_key)` 在受控命名空间建立稳定对象槽位（不是 hash 或业务 ID）；首次写前服务端生成随机 artifact_id，后端以一次**原子条件创建**同时提交字节与受控元数据（artifact_id、媒体类型、编码），并能读取确切不可变版本。槽位按不可变写入且 retention 受保护；不允许另一个对象覆盖。并发重放读取获胜对象，验证元数据、逐字节内容和 Publisher 摘要后返回同一 ref；同槽不同字节或媒体属性返回冲突。条件写结果未知时读取该槽位和具体版本验证：已存在且匹配则返回，明确不存在后才以同槽条件重试；不可判定/无可靠 read-after-write 则保留 UNKNOWN 并对账，不报成功、不重跑 Agent。若后端不支持上述原子元数据、条件创建、一致读取或不可变版本，必须拒绝启用；不能假定当前 S3/SQL sandbox 适配器已满足。暂不自动删除孤儿；未来带审计的 GC 须保护正在发布/已被任何业务引用的版本。已签发 ref 在绑定业务行前也需临时发布授权，绑定后读取通过所属业务行及 scope 授权；旧 Job 清理不得触及 Evolution 对象/保留策略。

**发布键生成与持久化。** `publication_key` 是一条发布意图的 UUIDv4，不是自动生成的临时重试参数或 artifact_id。发布前必须有可恢复的 `(scope_id, purpose, publication_key)` 及可恢复的原始字节/内容来源和媒体属性；不从内容摘要推导键。单个已存在的 Run 输出可复用该 Run 行的业务 `request_key` 作为发布键、固定 purpose=`run-output`；Experiment 计划可复用 Experiment 行的业务 `request_key`、固定 purpose=`experiment-plan`。两者均先提交所属行，再执行外部发布；不同 purpose 将相同 UUID 隔离。其它发布（Dataset 原文件/manifest、Run 输入、Evaluation 原始结果、附件）由调用方或受控导入/评测协调器为每个发布意图生成唯一 UUIDv4，并**在首次外部写入前**持久保存至已有的受权客户端持久清单或受控批次持久清单；同一 scope、purpose 下不得对不同对象复用键。Evaluation 的业务键仅保证每个 Run 内唯一，因此不能无条件直接作为 scope 级发布键；使用独立的持久化发布键。多文件/附件各有不同发布键。可在受控批次清单中登记待分配 Dataset ID、稳定数据来源及各发布键；清单自身可由调用方本地持久保存或由已有受权外部存储持久保存，但不能仅放内存，也不引入新业务表。若作为 Artifact 发布，该批次清单的发布键及内容必须先由调用方独立持久保存，不能循环依赖自身。

**恢复边界。** 恢复器从上述所属行或受控批次清单读取相同槽位、字节来源及属性，然后按前述条件读取/验证/必要时重试；不能靠列举相似对象、重新生成 UUID、时间接近或仅凭 digest 猜测。若可信键或原始字节/可验证业务结果无法恢复，标记待人工对账/UNKNOWN，不声明发布成功、不重复执行 Agent。受控批次清单由实现方定义保留期、鉴权和崩溃恢复路径；无法提供这一前提的部署不得启用需要它的发布场景。首次请求若由服务代生成键，必须先持久交付给可恢复的调用方或持久清单，再允许写入；响应丢失也须能通过该持久记录找回。

**引用位置：** Dataset `manifest_ref` 必填，manifest 包含原始文件各自 ref 与来源 item 映射；Experiment `plan_manifest_ref` 在封存后必填；Run `input_ref` 为可选创建输入、`output_ref` 成功时必填；Evaluation `result_ref` 是可选原始评测产物，业务附件仅在关联实体的既有 `artifact_refs` 或 `evidence_refs` 字段所支持的场景引用，不对不存在这些字段的实体隐含新增列。每个 ref 的 artifact_id 是 Publisher 分配 UUID；immutable_version 是底层可读版本；digest 是内容校验值；Dataset `version` 是独立的业务版本；五者不可互换。Dataset 注册时可先分配 dataset_id 再发布其 manifest 并写行，失败不对外声称创建完成。

## 19. Idempotency Contract

**键的产生和作用域。** API 调用方在第一次发送前生成并持久化 UUIDv4 `request_key`，同一次网络重放保留；服务代发时必须在可能创建前把键持久交付给调用方或在受控批次清单保存，客户端无法找回键则不承诺安全重放。UUID 是请求标识不是业务 ID/认证令牌。表内唯一约束：交互 Task、Experiment、Run 分别 `(scope_id,request_key)`；数据集 Task 用 `(dataset_id,source_item_id)`；Evaluation 用 `(run_id,request_key)`（先以 scope 验证 Run）；Dataset 用 `(scope_id,name,version)`。相同 UUID 在不同表/Run 的含义彼此独立；对非空请求键校验 UUIDv4 和规范 wire 格式。

**不可变比较字段（创建时写入所属既有行，不增加摘要或请求副本）：**

| 操作 | 与已有行对比的规范化创建字段；这些字段创建后不可修改 |
|---|---|
| Dataset | `name, version, schema_version, source_type, manifest_ref, sample_count, metadata, provenance`；ref 内容身份按经授权和验证的 `digest, media_type, content_encoding` 比较，若相同内容以不同 artifact/version 提交须先验证两者均可读取和有权使用。 |
| Task | `dataset_id, source_item_id, task_type, input, expected_output, evidence_refs, metadata`；空缺按 schema 固定默认值处理，引用经过 Publisher 授权验证。 |
| Experiment | `name, description, dataset_id, agent_version, git_commit, dirty_tree` 和六种计划 snapshot；配置在创建时解析、脱敏、固定，不能事后用运行时观察覆盖。 |
| Run | `task_id, experiment_id, retry_of_run_id, execution_mode, input_ref`；`series_id/attempt` 仅由父记录服务端推导，初始任务及其 input 本身不可变。任何改变执行语义的 override 必须先固化为新的 Task/计划，或成为不可变输入 Artifact；不能让创建接口接受未记录的参数。 |
| Evaluation | `run_id, evaluator_name, evaluator_version, evaluator_snapshot, judge_model`；评估对象固定为该 Run 的不可变输出，数据和期望值通过不可变 Task/Dataset 查询；只有可验证的 SUCCEEDED Run 输出可启动评分。 |

字段采用经 Pydantic 校验后的结构化比较：UUID 规范值、时间 UTC、缺失默认和 null 由各 schema 固定（允许未知时明确作为值）、对象键序不影响比较、数组顺序有意义、布尔不等于数值；拒绝 NaN/重复键/超限。有限数值在 schema 类型校验后按十进制数值比较（整数用十进制整数、浮点用 `Decimal(str(value))`，正负零相等，布尔严格独立），禁止把秘密、不可记录的输入或隐藏服务端 override 排除后仍声称请求等价；需要影响执行但不能持久化比较的字段应先发布为受控引用，或拒绝本协议请求。引用不能只比较调用者自报 digest，须经 Publisher 校验；不可读/不可授权时拒绝或返回可重试的无法验证，不猜同一。状态、结果、异步 job ID、轨迹及时间是创建后的观测，不参与比较。计划/评估快照中的 null 仅代表确定的“未提供”或可接受的未知；对于会影响执行却无法解析和比较的配置，不允许把两个 unknown 当作相等，须拒绝或保持待验证。

**原子性与错误：** 鉴权→校验/解析创建字段→短事务尝试 INSERT；唯一约束竞争仅一个成功。若冲突则回滚该语句/事务，在新事务读取已提交赢家并做上述比较；赢家未提交/回滚导致未读到则有界重试。相同返回原 ID 和当前状态（包括终态，不重新入队）；不同返回明确 `IDEMPOTENCY_CONFLICT`（HTTP 映射可为 409，不回显敏感字段）。不因无匹配行就吞掉其他完整性错误。已有键的重放先按 scope 找回、验证并比较原记录，即使 Experiment 已封存也返回相同记录；仅需要新建时才按 §6 串行锁住 Experiment，锁内再次检查键与计划未封存，再尝试 INSERT。此保证防重复记录，不保证跨 Dask/LLM 的 exactly-once。

**失败与重试：** 网络或客户端超时重放同一键；确实需要新的执行尝试时使用新 UUID 请求键、新 Run、原 Run 的 `retry_of_run_id` 并遵循终态/attempt/后续 Experiment 规则。相同键复用即使原 Run 已 FAILED 也只返回原 Run；重复评分的新 Evaluation 使用新的键。NAT 每条 item/rep 的键在创建 Run 前保存在上述受权客户端或受控批次持久清单中并在故障后复用；不要从问题内容或 `_repN` 字符串猜测。

## 20. Final Schema Review

最终权威字段清单为 §3 Pydantic 与 §4 五张表；ER 图是概念投影而非额外表。简化审查如下：

- **Dataset：** `manifest_ref` 是数据来源的唯一持久引用，源文件在 manifest 内单独拥有各自 ref；`dataset_id/name/version/schema_version` 各有不同身份/业务/格式意义。状态和 retired 时间保留生命周期。
- **Task：** `input/expected_output/evidence_refs` 承载真正评测数据，不另存 digest；dataset/source 只用于来源唯一性。交互 task 请求键为非空，数据集导入依赖来源键。
- **Experiment：** 六个计划 snapshot 与 Run 的有效 snapshot 生命周期不同，保留；`dataset_snapshot` 不复制外键身份/版本，只记选样规则。计划 ref、count、封存时间及计数是封存与聚合所必需；计数是可重算快照，`stats_version` 是并发令牌，不当作事件源。
- **Run：** `status`（业务）、`dispatch_status`（异步投递）和三种 Relay 观测状态互相独立，不合并；`job_id/thread_id/workflow_run_id/nat_trace_id` 是不同外部系统身份，允许缺失。`artifact_refs` 仅存额外附件，不重复 input_ref/output_ref。没有结果摘要列；`effective_snapshot` 保留可追溯差异。
- **Evaluation：** 评估参数仅在不可变 `evaluator_snapshot`，名称/版本/judge 为独立字段，不重复写入 snapshot；多个 MetricResult 有独立尺度/版本及判定；`result_ref` 可为空，只有有原始产物时引用。总分可空，不从 Run 复制 Task/Experiment FK。
- **版本与 JSON：** 保留真实兼容边界的 dataset schema、metric/scale、配置快照和 manifest 格式版本；删除每实体摘要版本。JSON 列只在结构化快照、Payload、结果及 ArtifactRef 有必要时使用；不引入通用 request envelope 或第六张业务表。`evolution_schema_migrations` 仅是 §16 所述技术元数据表。

## 21. P0-04 Final Implementation Contract

评审通过后按顺序实施，任何一项失败则不得声称整体完成：

1. **Schema 与迁移：** 实现 §3/§4 的五表、scope 复合键和独立 Migration Manager；在 PostgreSQL 和 SQLite FK-on 验证空库、并发、失败恢复、版本不兼容及跨 scope 插入，绝不改 NAT/Job/Checkpoint 表。
2. **统一 Publisher：** 实现 §18 发布/读取/对账；使用支持条件写与不可变版本的测试后端及生产能力探测，验证发布键在首次写前持久化、进程崩溃/响应丢失后从所属行或批次清单恢复；验证多对象键隔离、同槽并发、不同内容冲突、提交未知、不可恢复字节的 UNKNOWN、读回损坏、跨 scope 拒绝、Job 清理后保留。实现受控 retention 和不盲删孤儿。
3. **幂等与计划：** 实现 §19 唯一约束与类型化字段比较；测试不同键/相同键、并发唯一赢家、配置/输入微小变更冲突、无效引用、客户端超时、不同任务和 retry；实现 Dataset/Plan Manifest 发布、集合比对、非空封存与 1000 Run 混合终态统计。
4. **运行及 Relay：** 通过应用边界、ScopeHandle 与 subscriber 备援注入白名单 ID；验证多 worker 与乱序丢失，轨迹与导出状态分离；Graph 成功但发布或 Job 提交失败时禁止 Run 成功。
5. **Eval Runner：** 复用 NAT 1.8.0 的 SessionManager、DatasetHandler、Evaluator，不改 NAT、不 monkey patch；执行前 item/rep 绑定持久化，覆盖并发相同输入不同 item、复评不重跑、无总分成功、真实/异常零分，并验证 CLI parity/明确不支持项。
6. **安全和发布门禁：** 敏感摘要和引用鉴权、禁止秘密/临时 URL、对象不可变与保留、无 Job 清理依赖、迁移恢复、可观察性和版本兼容须通过；依赖兼容性另行处理。实际运行能力以实现和测试为准，本设计不授权自动进入 P0-04。
