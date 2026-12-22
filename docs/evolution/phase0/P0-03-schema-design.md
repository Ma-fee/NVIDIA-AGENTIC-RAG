<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# P0-03：Evolution 数据协议设计

**修订版本：P0-03-R1（架构评审修订，设计提案）**

变更摘要：Run 增加安全输入/输出引用与版本化结果哈希，成功必须以最终业务结果持久化为依据；Experiment 用 COMPLETED 表达协调完成并增加可重算统计；Evaluation 允许无总分及多维、分类和通过/不通过指标；明确实验计划快照与运行实际快照的差异及来源；将 Relay 根关联、事件完整性和 ATOF 导出分为独立观测。本次仅修订设计，未实现或执行迁移。

## 1. Architecture Overview

**状态：设计提案，待评审，不是现有实现。** 基线为本地 Linux 工作区 `develop` / `951a1a1114e9818073ddbe2a5fdbfa824751f4d3`。先读了 [P0-01](P0-01-audit.md)、[P0-02](P0-02-dataflow-audit.md) 和 [AGENTS.md](../../../AGENTS.md)，再按下文列出的入口复核源码。本地已安装 NAT core/eval 1.8.0、NeMo Relay 0.8.0、DeepAgents 0.7.7、LangGraph 1.2.11、Pydantic 2.13.4、SQLAlchemy 2.0.50；现有未提交根锁解析的 Pydantic 为 2.14.4，不将其当成已验证运行时。设计使用 Pydantic v2 和 SQLAlchemy Core 2.0 的已有接口，不新增依赖。

Evolution 只负责业务身份、状态、评分和外部结果引用。Agent 执行仍由现有 NAT/DeepAgents/LangChain/LangGraph 完成，Job 状态和输出仍归 NAT JobStore/API，原始 trace 仍归 Relay，原始评测批次输出仍归 NAT Eval。既不复制 `job_events`、Relay Event 或 checkpoint，也不修改这些表、NAT JobStore 或 API 契约。Artifact Store 优先复用已有读取和权限边界，不假定普通 PDF 上传已具备不可变 artifact。无 MLflow、Temporal、Alembic 或新任务调度框架。本文件只定义设计边界；大改动先评审，未来代码遵守 repo 范围、Ruff、最窄测试与 DCO 规范。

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

Evolution ID 在 Python 用 `UUID` 并验证 version=4；JSON、NAT 边界、Dask、Relay metadata 用 RFC 4122 风格小写带连字符的 36 字符串，拒绝非 canonical 的 wire 形式；无值用 JSON null，Relay 可选键省略。Postgres 原生 UUID；SQLite 使用 SQLAlchemy `Uuid(as_uuid=True)` 的 32 字符 hex 回退，读出 UUID，重新按相同 wire 序列化；不向调用方暴露数据库表示。`scope_id` 是可信鉴权域给出的不透明 UUID（不是业务实体）；`series_id` 复用首个 `run_id`，表示一条重试链。`request_key` 是作用域内的非敏感幂等键（建议随机 canonical UUID 字符串，不是认证凭证）。所有读取/关联均验证授权域，知道 ID 不等于有权限。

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

拟议模块 `src/deep_researcher_agent/evolution/schemas/{common,dataset,task,experiment,run,trajectory,evaluation}.py`，本阶段不创建。用 `BaseModel`、`ConfigDict(extra='forbid', frozen=True, allow_inf_nan=False)`、受限类型、`field_validator` / `model_validator(mode='after')`、`AwareDatetime`；以本地 `SP/pydantic/{config,types,functional_validators}.py` 为接口依据。冻结不等于深度不可变：容器入口复制，持久化前校验，状态更新走独立命令/SQL，不原地改对象。写入模型不接受服务端生成 ID、scope 或状态的任意客户端赋值；下列是经验证后的业务记录字段。`?` = 允许 null；集合默认空，非 null。UTC aware datetime；JSON 输出统一 RFC 3339 `Z`、微秒精度；拒绝 naive 外部时间。`Digest` 为小写 `sha256:<64 hex>`，算法版本独立字段。

| 模块 / 记录 | 字段（类型） |
|---|---|
| `dataset.py` — `Dataset` | `dataset_id: UUID`, `scope_id: UUID`, `name: str`, `version: str`, `content_hash: Digest`, `content_hash_version: str`, `schema_version: str`, `source_type: SourceType`, `source_uri: SafeURI`, `sample_count: int`, `metadata: SafeMetadata`, `provenance: DatasetProvenance?`, `status: DatasetStatus`, `created_at: UTC`, `retired_at: UTC?`。`SourceType = PDF / JSONL / CSV / JSON / FACTORY`（Factory 只记录来源，不要求运行该包）。 |
| `task.py` — `Task` | `task_id: UUID`, `scope_id: UUID`, `dataset_id: UUID?`, `source_item_id: str?`, `task_type: TaskType`, `input: Payload`, `expected_output: Payload?`, `evidence_refs: tuple[EvidenceRef, ...]`, `input_hash: Digest`, `input_hash_version: str`, `metadata: SafeMetadata`, `request_key: str?`, `request_hash: Digest?`, `created_at: UTC`。`TaskType = PDF_QA / QA / INTERACTIVE / OTHER`。dataset/source item 同空或同非空；交互 task 无 dataset 并有命令幂等键。 |
| `experiment.py` — `Experiment` | `experiment_id: UUID`, `scope_id: UUID`, `name: str`, `description: SafeText?`, `dataset_id: UUID?`, `agent_version: str?`, `git_commit: str?`, `dirty_tree: bool?`, `config_hash: Digest?`, `config_hash_version: str?`, `model_snapshot: ModelSnapshot?`, `prompt_snapshot: PromptSnapshot?`, `retrieval_snapshot: RetrievalSnapshot?`, `tool_snapshot: ToolSnapshot?`, `dataset_snapshot: DatasetSnapshot?`, `evaluator_snapshot: EvaluatorSnapshot?`, `request_key: str`, `request_hash: Digest`, `status: ExperimentStatus`, `planned_run_count: int?`, `plan_closed_at: UTC?`, `total_run_count: int`, `succeeded_run_count: int`, `failed_run_count: int`, `cancelled_run_count: int`, `timed_out_run_count: int`, `evaluation_completed_count: int`, `stats_version: int`, `created_at: UTC`, `started_at: UTC?`, `finished_at: UTC?`。这些 snapshot 是计划配置；计划封存及统计口径见 §6。无数据的实验只接收无数据集 Task；计划配置变更建新实验。 |
| `run.py` — `Run` | `run_id: UUID`, `scope_id: UUID`, `task_id: UUID`, `experiment_id: UUID?`, `series_id: UUID`, `retry_of_run_id: UUID?`, `attempt: int`, `request_key: str`, `request_hash: Digest`, `execution_mode: SYNC / ASYNC_JOB`, `job_system: str?`, `job_id: str?`, `thread_id: str?`, `workflow_run_id: str?`, `nat_trace_id: NatTraceID?`, `relay_root_uuid: str?`, `status: RunStatus`, `dispatch_status: DispatchStatus?`, `dispatch_updated_at: UTC?`, `version_counter: int`, `created_at: UTC`, `started_at: UTC?`, `finished_at: UTC?`, `error_type: str?`, `error_message: SafeText?`, `input_ref: ArtifactRef?`, `output_ref: ArtifactRef?`, `result_hash: Digest?`, `result_hash_version: str?`, `artifact_refs: tuple[ArtifactRef, ...]`, `effective_snapshot: EffectiveRunSnapshot?`, `trajectory: Trajectory`（投影；root UUID 同一列）。输入/输出只保存授权、不可变的安全引用，不复制正文；`SUCCEEDED` 必须有最终结果持久化证据，见下。 |
| `trajectory.py` — `Trajectory` | `run_id: UUID`, `trace_id: str?`, `relay_root_uuid: str?`, `trace_format: ATOF_JSONL / OTLP / null`, `trace_uri: SafeURI?`, `root_link_status: RootLinkStatus`, `event_completeness: EventCompleteness`, `atof_export_status: AtofExportStatus`, `event_count: int?`, `started_at: UTC?`, `finished_at: UTC?`, `exported_at: UTC?`。三种观测独立；时间是轨迹观察时间，不等于 Run 时间。 |
| `evaluation.py` — `Evaluation` | `evaluation_id: UUID`, `scope_id: UUID`, `run_id: UUID`, `evaluator_name: str`, `evaluator_version: str?`, `evaluator_config_hash: Digest`, `evaluator_config_hash_version: str`, `judge_model: ModelRef?`, `metric_details: tuple[MetricResult, ...]`, `overall_score: float?`, `passed: bool?`, `status: EvaluationStatus`, `reasoning: SafeText?`, `error_type: str?`, `error_message: SafeText?`, `evidence_refs: tuple[EvidenceRef, ...]`, `result_uri: SafeURI?`, `request_key: str`, `request_hash: Digest`, `created_at: UTC`, `started_at: UTC?`, `finished_at: UTC?`。Task/Dataset/Experiment 通过 `run_id` 关联读取，不重复存 FK。 |

`common.py` 定义 UUID/UTC/Digest、SafeURI、SafeMetadata、EvidenceRef、ArtifactRef、Payload 和共享限制。JSON 只允许有限深度、长度、条数/字节上限和有限浮点；解析拒绝 duplicate keys、NaN、Infinity、bytes 或任意 Python 对象。元数据为各对象的键/值类型白名单，例如语言、标签、生成方式；不接受随意 `dict[str, Any]` 透传、原始 cookie/headers、prompt、异常堆栈或 PII。`SafeText` 是经审核的截断文本/错误代码模板，不是对任意异常 `str()` 的承诺。`SafeURI` 只允许配置的内部 artifact/document/sink 定位符，不含凭据、临时签名、query/fragment；解析和鉴权在业务层，不接受任意 URL、路径穿越或自动下载。

- `Payload` 是判别联合 `{kind:'inline', value: JsonValue}`（只许有权持久化的受控内容）或 `{kind:'ref', uri: SafeURI, digest: Digest | null}`（私密输入优先，摘要仅用于允许的内容）。SQL NULL 表示未提供 expected output；JSON `value:null` 是明确的值。`EvidenceRef` 包含 `document_id: str`，可选 `document_version: str` / `artifact_ref: ArtifactRef`、`page_start/page_end: int?`（PDF 从 1 计、含尾，须有起始页才有结束页）、`locator`（可选 `{chunk_id?, char_start?, char_end?}`，半开区间且两偏移成对，绑定指定版本和提取阶段），禁止把完整 PDF/摘录当 locator。`ArtifactRef` 包含 `uri: SafeURI`, `artifact_id?: str`, `job_id?: str`, `immutable_version?: str`, `digest?: Digest`, `media_type?: str`, `content_encoding?: str`；已有 sandbox artifact 解析需同时核验 job 与 artifact。用于 Run 输入/输出时须由受控发布器证明不可变版本（`immutable_version` 或可验证的内容寻址 URI）及读取权限，输出编码明确；不能仅凭可变 URI 或 job_id 假定不可变。`DatasetProvenance` 保存 `factory_id?, generator_version?, source_manifest_hash?`，不依赖 Factory 包。
- `MetricResult`: `name: str`, `metric_version: str`, `scale: MetricScale`, `status: SCORED | SKIPPED | ERROR`, `value: MetricValue?`, `reasoning: SafeText?`, `error_type: str?`, `error_message: SafeText?`, `evidence_refs`；同一 Evaluation 内 `name` 唯一。`MetricValue` 是严格判别联合：`{kind: NUMERIC, score: finite float}`、`{kind: BOOLEAN, passed: bool}`、`{kind: CATEGORICAL, label: str}`；布尔值不是数值 0/1。每项 `MetricScale` 均含 `scale_id`, `scale_version`, `kind`，NUMERIC 另含可空 `minimum/maximum/unit`，BOOLEAN 定义 PASS/FAIL，CATEGORICAL 定义允许的 labels；结果 kind/值须与尺度匹配。`SCORED` 必须有恰一 value；`ERROR` 必须无 value 且有安全错误类型；`SKIPPED` 无 value。可用 result_uri 保存原始 evaluator 输出，不能将其错误中的伪 0 当有效分数。Evaluation `SUCCEEDED` 表示评估执行正常完成，`overall_score` 可为 null；若存在须有限。支持独立 metric 判定及可选整体 `passed`，且评分不触发 Agent 重跑。指标错误是否使整个 Evaluation 失败由版本化评估策略明确；无总分不是失败。
- Experiment 的 snapshot 是不可变**计划**；`Run.effective_snapshot` 是实际生效配置与来源及相对计划的差异，定义见 §11。缺失用 null；已确认空列表和未知有区别。Run 的业务 ID/状态/错误与轨迹字段分开验证；`relay_root_uuid` 只在首次确认后固定，不因 trace 回填重跑。初次 `attempt=1` 且 `series_id=run_id`，重试需父记录。配置意义和跨行校验不靠 Pydantic 单对象 validator。
- 成功证据契约：`SUCCEEDED` 时 `output_ref`, `result_hash`, `result_hash_version` 均非空；`output_ref` 指向已提交、可验证归属且不可变的最终业务结果，不是 graph 的临时返回值。`input_ref` 可空（旧入口无法安全取得引用时为 null），若存在也只指向受控不可变输入。结果摘要为 `sha256:<64小写hex>`，`result_hash_version = sha256-result-bytes-v1`：对最终持久化**逻辑结果明文**的精确字节按 `SHA256(b'deep-researcher.evolution.result.v1\\x00' + bytes)` 计算；编码/媒体类型及版本绑定在 output_ref，验证端使用同一版本读取字节。对非字节业务结果先由入口发布器按已记录的内容编码确定字节；加密或压缩存储时在授权边界解密/解压后校验逻辑字节，切勿对 NAT JobStore 的密文盲算。敏感/低熵结果的无密钥摘要存在字典猜测风险，应限制对摘要和引用的访问；若策略禁止摘要或无法取得可验证的不可变引用，则此版本不得标记 SUCCEEDED。

## 4. Database Schema

五张表共用独立 `MetaData`，命名约定 `pk_` / `fk_` / `uq_` / `ix_` / `ck_`，不绑定现有 ORM/metadata。依据：`API/jobs/event_store.py:325–395` 与 `A/deep_researcher/sandbox/artifacts/store.py:165–194` 现有 Core `Table/Column/Index`；本机 `SP/sqlalchemy/sql/sqltypes.py:739–805,2238–2298,3619–3731`、`SP/sqlalchemy/sql/type_api.py:651–695`、`SP/sqlalchemy/dialects/postgresql/json.py:235–264` 提供下列类型/变体。设计用 SQLAlchemy `Table`, `Column`, `ForeignKey`, `ForeignKeyConstraint`, `CheckConstraint`, `UniqueConstraint`, `Index`；不要求新增 ORM 或 SQL-only 生产分支。

| 表中缩写 | PostgreSQL / SQLAlchemy Core |
|---|---|
| `U` | `UUID` / `Uuid(as_uuid=True)`。 |
| `V(n)`、`TXT` | `VARCHAR(n)` / `String(n)`；`TEXT` / `Text()`。SQLite 不依赖声明长度强制执行，应用层统一校验。幂等键只用受限 ASCII，源样本 ID 经验证保留原值并区分大小写。 |
| `I`、`L`、`B`、`F` | `INTEGER` / `Integer()`、`BIGINT` / `BigInteger()`、`BOOLEAN` / `Boolean()`、`DOUBLE PRECISION` / `Double()`；总分 finite 在业务层验证。 |
| `T` | `TIMESTAMP WITH TIME ZONE` / Core `DateTime(timezone=True)` 加 UTC TypeDecorator（SQLite 见 §12）。时间和 UUID 初值由服务端命令赋值；无隐式 DB `now()` 默认，方便并发同一时钟与跨方言测试。 |
| `J` | `JSONB` / `JSON(none_as_null=True).with_variant(JSONB(none_as_null=True), 'postgresql')`。对象/列表结构由 Pydantic 校验；完整替换或 CAS，勿假设原地改 dict 会持久化。非 null 的 JSON 列由命令显式写入 `{}` / `[]`，不用 SQL NULL 替代空对象；可空 JSON 未提供时用 SQL NULL。无 JSON GIN、JSON path 或方言专用默认值是业务前提。 |
| `H` | `VARCHAR(71)` / `String(71)`；散列格式在服务验证。 |

下表 `N` = NOT NULL，`Y` = nullable；逗号并列的列采用完全相同的类型/nullable。**除明确标出的 PK、FK、UQ 外，所有列不唯一也不引用外表**。所有内部 FK `ON DELETE RESTRICT ON UPDATE RESTRICT`（不依赖 cascade）；所有表的 `scope_id` 为业务鉴权域，不 FK 到既有身份数据库。`scope_id`、Task/Dataset/Experiment 归属、Run 重试身份均写入后不可变；跨表同域和 dataset 一致性由受控 repository 在事务内读取并验证，不宣称仅靠 FK 可保证，禁止旁路生产写入。

| 表 | 完整列定义（列：类型，nullable；键） |
|---|---|
| `evolution_datasets` | `dataset_id: U N PK`; `scope_id: U N`; `name, version: V(128) N`; `content_hash: H N`; `content_hash_version, schema_version: V(32) N`; `source_type: V(24) N`; `source_uri: V(2048) N`; `sample_count: L N`; `metadata: J N`; `provenance: J Y`; `status: V(24) N`; `created_at: T N`; `retired_at: T Y`. |
| `evolution_tasks` | `task_id: U N PK`; `scope_id: U N`; `dataset_id: U Y FK → evolution_datasets.dataset_id`; `source_item_id: V(512) Y`; `task_type: V(32) N`; `input: J N`; `expected_output: J Y`; `evidence_refs: J N`; `input_hash: H N`; `input_hash_version: V(32) N`; `metadata: J N`; `request_key: V(128) Y`; `request_hash: H Y`; `created_at: T N`. |
| `evolution_experiments` | `experiment_id: U N PK`; `scope_id: U N`; `name: V(128) N`; `description: TXT Y`; `dataset_id: U Y FK → evolution_datasets.dataset_id`; `agent_version, git_commit: V(128) Y`; `dirty_tree: B Y`; `config_hash: H Y`; `config_hash_version: V(32) Y`; `model_snapshot, prompt_snapshot, retrieval_snapshot, tool_snapshot, dataset_snapshot, evaluator_snapshot: J Y`; `request_key: V(128) N`; `request_hash: H N`; `status: V(24) N`; `planned_run_count: L Y`; `plan_closed_at: T Y`; `total_run_count, succeeded_run_count, failed_run_count, cancelled_run_count, timed_out_run_count, evaluation_completed_count, stats_version: L N`; `created_at: T N`; `started_at, finished_at: T Y`. |
| `evolution_runs` | `run_id: U N PK`; `scope_id: U N`; `task_id: U N FK → evolution_tasks.task_id`; `experiment_id: U Y FK → evolution_experiments.experiment_id`; `series_id: U N`; `retry_of_run_id: U Y`（复合自 FK，见下）；`attempt: I N`; `request_key: V(128) N`; `request_hash: H N`; `execution_mode: V(24) N`; `job_system: V(64) Y`; `job_id, thread_id, workflow_run_id, relay_root_uuid: V(512) Y`; `nat_trace_id: V(32) Y`; `status, dispatch_status: V(24)`（前 N 后 Y）；`dispatch_updated_at: T Y`; `version_counter: L N`; `created_at: T N`; `started_at, finished_at: T Y`; `error_type: V(128) Y`; `error_message: TXT Y`; `input_ref, output_ref: J Y`; `result_hash: H Y`; `result_hash_version: V(32) Y`; `artifact_refs: J N`; `effective_snapshot: J Y`; `trace_id: V(512) Y`; `trace_format: V(24) Y`; `trace_uri: V(2048) Y`; `root_link_status, event_completeness, atof_export_status: V(24) N`; `event_count: L Y`; `trace_started_at, trace_finished_at, trace_exported_at: T Y`. |
| `evolution_evaluations` | `evaluation_id: U N PK`; `scope_id: U N`; `run_id: U N FK → evolution_runs.run_id`; `evaluator_name, evaluator_version: V(128)`（前 N 后 Y）；`evaluator_config_hash: H N`; `evaluator_config_hash_version: V(32) N`; `judge_model, metric_details: J`（前 Y 后 N）；`overall_score: F Y`; `passed: B Y`; `status: V(24) N`; `reasoning: TXT Y`; `error_type: V(128) Y`; `error_message: TXT Y`; `evidence_refs: J N`; `result_uri: V(2048) Y`; `request_key: V(128) N`; `request_hash: H N`; `created_at: T N`; `started_at, finished_at: T Y`. |

| 表 | UQ、非唯一 Index（不重复 PK/UQ 隐式索引）与 CHECK |
|---|---|
| datasets | UQ `(scope_id,name,version)`；索引 `(scope_id,status,created_at)`；CHECK `sample_count >= 0`、状态/来源枚举、`retired_at` 仅在 RETIRED 且该状态必填。名称/version 冲突不修改旧版本，比较内容及不可变 manifest；不把全库 `content_hash` 设为唯一。 |
| tasks | UQ `(dataset_id,source_item_id)`、`(scope_id,request_key)`（对于数据集导入命令键为 SQL NULL，可有多行）；索引 `(scope_id,created_at)`；CHECK dataset/source item 同空，且 dataset 非空时两个请求字段为空，dataset 为空时二者必填；`request_key` 与 `request_hash` 同空或同非空；task type 枚举。 |
| experiments | UQ `(scope_id,request_key)`；索引 `(dataset_id)`、`(scope_id,status,created_at)`；CHECK 状态枚举；六个计数和 `stats_version` 非负，四类终态计数之和 `<= total_run_count`；`planned_run_count` 与 `plan_closed_at` 同空或同非空，非空时 count 非负，COMPLETED 必须已封存且 `total_run_count=planned_run_count`、四类 Run 终态数之和等于总数；终态时间和时间顺序见下。统计与来源一致性及计划封存通过事务保证，不声称 CHECK 单独能做到。 |
| runs | UQ `(scope_id,request_key)`、`(series_id,attempt)`、`(run_id,series_id)`（后者作为可移植复合 FK 目标）；复合 FK `(retry_of_run_id,series_id)` → 自表 `(run_id,series_id)`。索引 `(retry_of_run_id,series_id)`、`(task_id,created_at)`、`(experiment_id,status,created_at)`、`(scope_id,job_system,job_id)`、`(scope_id,relay_root_uuid)`、`(status,dispatch_status,dispatch_updated_at)`。CHECK 首次 `attempt=1 AND retry_of_run_id IS NULL AND series_id=run_id`，否则 `attempt>1 AND retry_of_run_id IS NOT NULL AND retry_of_run_id<>run_id`；`version_counter>=0`、`event_count IS NULL OR event_count>=0`、状态/dispatch/format 及三种轨迹观测枚举；`result_hash` 与 `result_hash_version` 同空或同非空；`status <> 'SUCCEEDED' OR (output_ref IS NOT NULL AND result_hash IS NOT NULL AND result_hash_version IS NOT NULL)`。该 CHECK 只确保列非空，引用形状、结果真实提交、归属及 hash 匹配必须在受控服务验证。同步要求 `dispatch_status/dispatch_updated_at` 为空，异步要求 `dispatch_status` 与 `dispatch_updated_at` 必填；`job_system` 在确认异步绑定后必填，`job_id` 在尚未获分配时允许为空，二者同空或以后逐步补齐，不要求 job_id 在初始 Run 就存在。`relay_root_uuid` 可空且非唯一，不依赖外部 ID 的全局唯一性。 |
| evaluations | UQ `(run_id,request_key)`；索引 `(run_id,evaluator_name,evaluator_version)`、`(scope_id,status,created_at)`；CHECK 状态枚举；仅 SUCCEEDED 可有非空 `overall_score`/`passed`，但 SUCCEEDED 的两者**均可为 NULL**；FAILED 要求 `error_type`。`metric_details` 的尺度/版本与联合类型由 Pydantic 校验。不对 `(run_id,evaluator_name,evaluator_version)` 唯一。 |

Experiment 还要求 `config_hash` 与 `config_hash_version` 同为空或同非空；无法取得配置时用 null，不编造可复制配置的哈希，已取得配置时二者必填。

适用于实验/Run/Evaluation 的 CHECK：`started_at` 若有则 `>= created_at`；RUNNING、Run/Evaluation 的 SUCCEEDED 及 Experiment 的 COMPLETED 必有 `started_at`，待开始状态不得有 `started_at`；`finished_at` 当且仅当该对象业务终态必填，且 `>= coalesce(started_at,created_at)`。Run FAILED/TIMED_OUT 要有 `error_type`。轨迹 `root_link_status=LINKED` 必须有 root UUID；`UNKNOWN` 必须无 root UUID，`CONFLICT` 保留已有 root UUID；`atof_export_status=EXPORTED` 仅当 format 为 ATOF_JSONL 且 URI、root UUID、exported_at 非空；导出成功**不证明事件完整**，不要求 event_count。轨迹时间只在两端都有时检查顺序。约束以显式 `IS NULL` / `IS NOT NULL` 写，避免 SQL UNKNOWN 绕过必填条件。

Core 建模示意（表字段/约束以上面清单为准，非要落地的代码）：

```python
from sqlalchemy import (JSON, Column, ForeignKey, ForeignKeyConstraint, Integer,
                        MetaData, Table, UniqueConstraint, Uuid)
from sqlalchemy.dialects.postgresql import JSONB

md = MetaData()  # 实施时配置上文命名约定
uuid_type = Uuid(as_uuid=True)
json_type = JSON(none_as_null=True).with_variant(JSONB(none_as_null=True), "postgresql")
run_identity_excerpt = Table(
    "evolution_runs", md,
    Column("run_id", uuid_type, primary_key=True),
    Column("task_id", uuid_type, ForeignKey("evolution_tasks.task_id", ondelete="RESTRICT",
                                           onupdate="RESTRICT"), nullable=False),
    Column("series_id", uuid_type, nullable=False),
    Column("retry_of_run_id", uuid_type, nullable=True),
    Column("attempt", Integer, nullable=False),
    Column("artifact_refs", json_type, nullable=False),
    UniqueConstraint("run_id", "series_id", name="uq_evo_runs_identity_series"),
    UniqueConstraint("series_id", "attempt", name="uq_evo_runs_series_attempt"),
    ForeignKeyConstraint(["retry_of_run_id", "series_id"],
                         ["evolution_runs.run_id", "evolution_runs.series_id"],
                         name="fk_evo_runs_retry_series", ondelete="RESTRICT", onupdate="RESTRICT"),
)
```

复合自 FK 只能证实同一 series 的有效父记录；事务里还要校验父为已提交的可重试终态、同 scope/task、目标实验与任务 dataset 一致、`new.attempt=parent.attempt+1`。计划未封存时可在原实验重试，封存后可关联新实验，父子 experiment_id 允许不同；因此无跨任务重试、无向未来或循环引用；同一父并发创建重试仅一个可成功（`series_id,attempt`）。重复评测样本的 rep 独立建 series，不当成失败重试。Run 若属于 Experiment，任务 dataset 必须与实验 dataset 完全一致（含 null 对 null）；历史关联允许读 RETIRED 数据集，禁止开新试验。索引与事务均不依赖 JobStore DB 和 Evolution DB 同库。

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
        string result_hash
        string result_hash_version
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

业务状态采用持久化 CAS；不是“写入某状态”即可绕过前置。不同实体有独立状态，且 Dataset 生命周期不改变 Task 历史。重复事件应幂等返回，相同 `run_id` 对应不同非空 `request_hash` 是冲突，不是创建新 Run。

| 对象 | 枚举与合法迁移 |
|---|---|
| Dataset | `ACTIVE → RETIRED`；初始 ACTIVE；RETIRED 是保留终态，不删除或改旧行以“重新激活”。新内容/恢复后可用新版本。 |
| Experiment | `DRAFT → RUNNING → COMPLETED / FAILED / CANCELLED / TIMED_OUT`；也允许 `DRAFT → CANCELLED`。`COMPLETED` 表示计划已封存、所有计划 Run 已到终态且协调完成，**不代表所有 Run 成功**；单个或多个 Run 失败不直接触发 Experiment FAILED。FAILED 专指协调/实验基础设施不可恢复错误，CANCELLED/TIMED_OUT 专指实验层取消/超时。终态不可重开。 |
| Run | `PENDING → RUNNING → SUCCEEDED / FAILED / CANCELLED / TIMED_OUT`；显式取消/超时可允许 `PENDING → CANCELLED / TIMED_OUT`。只有启动成功才进入 RUNNING；worker 预检查/排队失败可 PENDING→FAILED 并保留直接失败原因，不能伪造已运行。 |
| Evaluation | `PENDING → RUNNING → SUCCEEDED / FAILED / CANCELLED / TIMED_OUT`；执行前可 `PENDING → FAILED / CANCELLED / TIMED_OUT`。SUCCEEDED 仅表示评估执行完成，不要求总分或全部 metric 通过；非关键分项 ERROR 是否可共存由版本化评估策略决定。不存在 PARTIAL_SUCCESS；失败与 0 分分开表示。 |

**计划封存与统计快照。** 实验从 DRAFT 开始；在 DRAFT/RUNNING 期间可登记计划 Run 和需重试的独立 Run。协调器完成计划登记后显式封存：在同一事务验证每个计划执行均已有唯一 Run 行，设置 `plan_closed_at` 和 `planned_run_count` 为封存时的 Run 行数。封存后不得再添加该 Experiment 的 Run（包括重试）；需要新的重试/补跑时创建新 Experiment。这样五表无需额外计划明细表，但尚未登记的预期任务无法由计数发现：协调器必须先验证其受控计划清单并拒绝不完整封存。实验取消/超时会请求子 Run 停止，但不直接宣称子 Run 已退出或已终态；子 Run 依据自身执行/退出证据分别更新。实验自身取消/超时进入对应终态，不伪装 COMPLETED。只有计划封存、所有已登记 Run 达终态且协调器确认无遗漏时才 CAS 为 COMPLETED；空计划是否允许仍待确认。

统计快照在同一 Experiment 作用域内按**行**重算，不做事件增量：`total_run_count` 为已登记 Run 行数（含 PENDING/RUNNING、每次 retry/rep 均单独计数）；`succeeded_run_count`、`failed_run_count`、`cancelled_run_count`、`timed_out_run_count` 分别统计对应业务终态行。`evaluation_completed_count` 统计这些 Run 关联的 `status=SUCCEEDED` Evaluation **记录数**，同一 Run 多次成功评价分别计数；FAILED/CANCELLED/TIMED_OUT 评价不计入，评估是否通过、总分是否为空均不影响该数。Run 结束与评估完成时间不同，`evaluation_completed_count` 可在 Experiment COMPLETED 后继续增长，实验业务状态和 `finished_at` 不变；实验完成不等待评估完成。所有写入含创建 Run、终态变化、创建/终结 Evaluation、封存计划与统计重算都必须先在同一 DB 事务获得同一 Experiment 行的串行写入权：跨方言以条件 `UPDATE ... SET stats_version = stats_version + 1 WHERE experiment_id = :id AND stats_version = :expected` 获取写锁，冲突/SQLite busy 回滚重试后重新读取；随后执行子行变更，并在同一事务以一致视图 `COUNT` 重算并替换六个统计值，最后一起提交；纯重算只执行 COUNT 和替换。封存与 Run 创建使用同一锁并重新检查 `plan_closed_at IS NULL`；COMPLETED 前在锁内重算、核对所有 Run 终态，避免并发漏计。`stats_version` 为并发令牌，不是事件数；重算同一结果不会重复加计，重放只重算/返回原结果。不得只用未串行化的异步 COUNT 覆盖较新的快照；外部组件无法参与时，该保证尚未实现，须先完成接入测试。

同步 Run 的 `dispatch_status` 为 `NULL`；异步 Run 的非业务投递枚举为 `PENDING → ENQUEUED | NOT_APPLIED`：`PENDING` 表示已登记但入队未确认，`ENQUEUED` 表示已有调度接收证据并保留，`NOT_APPLIED` 表示已确认未入队。它不能把 `NOT_APPLIED` 当作业务终态，也不能把 `ENQUEUED` 当 Started；未知入队结果保持 PENDING 并对账。只有受权执行器收到可核验启动证据才写 RUNNING；调用 API 的 202/提交成功不是 Run 成功。同步执行器可直接按执行租约完成 PENDING→RUNNING。

- 允许显式有原因/鉴权的人工补偿，但不在正常 API 直接把终态改回 RUNNING；凡需要重新执行都用新 Run，设置 `retry_of_run_id`、继承 series 和 attempt。重试只从 FAILED / TIMED_OUT / CANCELLED（包含确认没有启动过的 cancelled）派生。SUCCEEDED 的相同任务复评用新 Run 与新的逻辑请求键，不标记成故障重试；真从成功副本启动须另立键。让取消中的任务进入终态须 worker 确认退出；取消请求本身不是退出证据。
- 每个业务写入携带 `(from_status, to_status, version_counter)`，同一事务用条件 `WHERE run_id=? AND status=? AND version_counter=?` 更新且影响 1 行才成功，随后递增版本并写状态时间。从 RUNNING 转为终态必须保留原来 `started_at` 并写 `finished_at`；业务终态仅保持终态或同值重放；先到终态后再到 RUNNING/其他终态是冲突/迟到 info，不覆盖。异常和取消需要执行结果/退出证据；DB 写入冲突通过重读处理，不当作 Agent 失败。
- Trajectory 有三个**正交**的观测：`root_link_status = UNKNOWN | LINKED | CONFLICT`；`event_completeness = UNKNOWN | PARTIAL | COMPLETE`；`atof_export_status = NOT_CONFIGURED | UNKNOWN | PENDING | EXPORTED | FAILED`。初始分别 UNKNOWN、UNKNOWN、按配置 NOT_CONFIGURED 或 UNKNOWN；仅可信 root 绑定得 LINKED，冲突保留原 root 并标 CONFLICT；只有具备受定义采集边界和完整性证据才可标 COMPLETE，start/end 或计数不能单独证明；只有 ATOF sink 的可信确认才能标 EXPORTED，不能从 subscriber 见过事件推断。OTLP 可有 trace_format/URI，但 ATOF 状态仍按 ATOF 实际配置/观测，不代替 OTLP 导出状态。迟到的可靠证据可改善未知/部分状态；重复与过时更新不抹除已确认事实，冲突/修复须审计。任何轨迹更新均不得修改 Run 业务状态。
- 幂等终止写：先确认外部业务结果提交，再在 Evolution 单库事务同时写入不可变 `output_ref`、`result_hash`、版本和 Run 成功状态；外部提交与该事务不假装原子。随后 best-effort 回填轨迹引用；回调在后台重试，不阻塞 subscriber。重复 trace 或两不同 root 争抢一个 Run 时保留第一个可信关联、标冲突并告警（仅标识/安全错误摘要），禁止覆盖抢绑；旧值修复需受审计命令。

## 7. NAT Adapter Interface

以下为**拟议** `deep_researcher_agent.evolution.adapters.nat.NatEvolutionAdapter` 类型签名，不创建真实实现；建议以 `typing.Protocol`, `dataclass(frozen=True, slots=True)`, `collections.abc`、异步方法为主，避免依赖 NAT 内部私有对象。持久端口 `EvolutionStore` 后续用 Core 实现，下列对象是协议，不是输出代码。Pydantic 模型是 API 边界；请求上下文是只含已授权 canonical ID 的可序列化对象。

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
    execution_mode: Literal["sync", "async_job"]
    retry_of_run_id: UUID | None = None
    request_key: str | None = None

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
    input_ref: ArtifactRef | None = None
    output_ref: ArtifactRef | None = None
    result_hash: str | None = None
    result_hash_version: str | None = None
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

`handoff_to_dask` 显式复制/校验 ID 为普通 JSON 可序列化字段，随原 `job_args` 或独立可选参数传递，**不使用 ContextVar 作为跨界载体、不修改 NAT JobStore 对象或从全局读 Run**。worker 在业务执行前调用 `record_run`/受控执行租约建立 ENQUEUED→RUNNING 的证据，再注入 metadata。调用前落库/后 enqueue 不能原子：先提交 create，再入队；入队明确失败则记录 NOT_APPLIED，结果不明则 reconciler 查原 job/dispatch 证据，不可盲目再创建/再执行。`request_key` 只是幂等 lookup；未知 job ID 需有幂等 dispatch token 或安全补偿，不能把所有 5xx 当未送达。worker 取消、超时、会话续写、`workflow_run_id=job_id`、Dask ContextVar 的既有缺口由调用/观测明确，不重写它们的 ID 或 checkpoint；业务输入输出、Job 状态/输出与 `job_events` 仍归原系统。保持 `run_id` 与 Job ID 异名异义、允许 `job_id=NULL`。

C 的边界补充：NAT 数据集可注册 dataset loader，执行运行时对本地/远程执行没有通用 per-item before hook。`SP/nat/plugins/eval/runtime/evaluate.py:214–250` 在 `run_one` 读 `item` 后仅调用 `session.run(item.input_obj)`，故**分配 per-item Task/Run 和注入的时点必须在 Agent workflow 调用之前**。建议自有小型 Eval runner adapter 在传入或准备数据集时建立 Dataset/Task 映射，在 `run_one` 等价层为每个待运行 entry 生成 Run 并显式经上下文传递给 workflow；仅使用现有 NAT CLI/Evaluator 无法从评分器事后补该 ID。不因需要前置映射就替换 Evaluator/NAT 结果协议或修改其核心。具体受支持的集成点、是否以包装的 workflow 完成单条执行作为 `EvalInputItem` 的输入需 P0-04 经测试验证，不能在设计中假定 NAT 会自动合并 `full_dataset_entry` 到 Agent 输入或自动给 Relay 传 metadata。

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
    evaluator_config_hash: str
    request_key: str  # 一次批量评估尝试的幂等键；各条目由服务派生独立幂等键

@dataclass(frozen=True, slots=True)
class EvaluationBinding:
    eval_item_id: str
    run_id: UUID
    request_key: str  # 候选条目幂等键，合法后才入库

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

**映射单位为 item：** NAT `EvalInput` 可包含多个 Run 的 items；适配器 `evaluate` 返回每个条目的独立 Evaluation，不把整批评分冒充一个 Run 的分数。`bindings` 必须与本次 EvalInput 的 item IDs 一一一致（NAT 故意保留重复 ID 时不隐式覆盖，要求 prepared ID 稳定唯一）；`record` 接受已有 EvalOutputLike 的各 item 结果并允许原始聚合对象/文件放安全结果引用。批量级开始/结束元数据在适配器自建结果文件或审计记录引用，原始 `<evaluator>_output.json` 按权限归档，不写入 Evolution 表已有字段之外的新列。`evaluate_item` 只评已存在的 Run；若该 Run 未由前置 NAT Adapter 登记，拒绝并记录缺失关联，不能自动建已成功执行。若评估器是逐项调用，可按该项调用原 evaluator 或构造单条 EvalInput，不改变它的计分规则；聚合 rerun 时仅登记新增评分 ID。evaluator 异常或取消，逐项保留已知结果并给未完成项状态 ERROR/CANCELLED（不编造 0 分）；只有服务可确认的终态才标 SUCCEEDED，无法确认的异常不得猜测退出。失败/取消后同一请求的重评使用新 Evaluation IDs/幂等键并记录版本，不覆盖失败旧记录。

`evaluate` 先检查请求、评估器身份与输入绑定，再在 DB CAS 建 PENDING/记 RUNNING（适当时复用已提交请求）。它调用原 evaluator 并返回/转换原协议，不改输出 id/分数/聚合规则；不重跑 Agent，也不能附加缺失的 Relay metadata。在 `EvalOutputLike` 是模型或 protocol 时用本地已安装的字段/getter 读取，不假定具体 class。run_id 永不从 full_dataset_entry 或评分器上下文拿。

**错误区分（必须）：** FreshQA `B/freshqa/src/evaluator.py:695–696,718–719,742–743`、DeepSearchQA `B/deepsearch_qa/src/register.py:608–629,676` 有把“缺输出/评估器异常/LLM 异常”编码为 `score=0.0` 和 reasoning 中 `error` 字符串的既有路径，故无法单从 score 判断真零。适配器不能把所有 reasoning.error 一概改 FAILED（有的 evaluator reasoning 正常带字段），优先观察显式异常/受控失败分类器、NAT known field `EvalOutputItem.error` 有值时对应 `metric_details`/评估 ERROR（不能把真实评零与错误混淆）；如果旧 evaluator 仅给 `reasoning.error` 且分数为 0，保留原始结果引用，标约定 SKIPPED/FAILED 需与 evaluator 定义确认，不能伪造成功。对 `EvalOutputItem.error` 有值同时给 numeric score 时只在受控原始结果引用保留该原值，标准化 metric 标 ERROR 且 value 为 null，不产生可信总分；缺失答案未检出期望证据是正常 0 还是 invalid 由 evaluator 决定。必要变更只通过独立 adapter/evaluator 的版本化输出，不批量改旧 evaluator。

`record` 支持原始 `EvalOutput` 配合 `bindings` 补录/重放（带受控错误状态），不是构造未知 Run 或改写输出来源；每个评估项按一 Evaluation 入库，批量聚合仅作其 `result_uri`/版本化原始文件引用，不把多 Run 批次均值作为每条 Evaluation 的 `overall_score`。`result_uri` 由安全输出存储的定位器生成，不是覆盖写 NAT output_dir 的猜测。Evaluation 使用 `evaluation_id` 唯一、可按 `run_id+request_key` 幂等，相同 Final 不重复入库，相同键不同 payload 拒绝；两个不同 evaluator/版本或有意重评是不同 ID；评估失败不会有分数或返真零。

## 10. Persistence Strategy

**最小写入流程。** 所有持久化由领域 service/repository 使用 SQLAlchemy Core `engine.begin()`（短事务），不借 `EventStore`、`SummaryStore` 或 `SqlArtifactStore` 的独立 session/commit API 拼“大事务”。单次调用可跨多个短事务，但不能宣称整体原子；每个事务只做本库变更。

| 操作 | 顺序、事务和幂等 |
|---|---|
| Dataset Version | 上传/解析先在外部（受控暂存/对象存储）生成不可变文件与 manifest/hash，再一事务校验并 INSERT dataset；不能修改旧内容或改 hash。`dataset_id` 新建，`(scope,name,version)` 冲突先查已有：内容/hash 一致则相同结果，不一致拒绝而非覆盖。读取/产生字节与 DB 写入不在一事务，失败文件成为未引用对象，可延后安全清理。 |
| 创建 Task、Experiment 与 Run | 数据集条目导入按 dataset + source item 幂等插入，同键同用户语义输入重复返回原 Task，不同内容拒绝。Experiment 在新事务登记依赖已有 dataset/id 快照并状态 DRAFT 或计划 RUNNING；Run 建表事务读 Task/Experiment、算 canonical hashes，INSERT `PENDING`、`dispatch_status=PENDING`（异步）及幂等键。`(scope,request_key)` 冲突时相同规范化 payload 重放返回之前的 ID（包括已经终态，不能重启），不同 payload 返回冲突。依赖或版本不可获取与暂不存在的区别在快照标明。 |
| Async submit + Dask | 提交前已提交 Evolution Run 绑定 request key。复用现有 NAT JobStore `submit_agent_job` 路径，预先确定 job_id 或拿到其返回后事务写 `job_system/job_id`；不把 JobStore 行复制到 Evolution。Adapter 在现有入队成功证据后 CAS/dispatch 标记 ENQUEUED；worker 在真正启动前声明/租用并写 RUNNING 证据。DB 入队前/后崩溃在 PENDING 可恢复，不自动新建 Run。 |
| Run 结果与状态 | 先提交最终业务结果到受控不可变存储，拿到已验证授权和版本的 `output_ref`，对持久化的逻辑字节计算 `result_hash/result_hash_version`；只有得到提交证据、校验引用与 hash 后，才在 Evolution 事务内一起 CAS 写入三字段和 SUCCEEDED。现有 `API/jobs/runner.py:994–1038` 的 JobStore 成功 CAS 是业务提交证据之一，但不保证生成 ArtifactRef：必须另有可验证、不可变的结果发布/引用机制，不能把可变 job_id 凑成 ArtifactRef。跨 DB/对象存储不原子：提交成功而 Evolution 更新失败可由具备同一结果版本与授权证据的 reconciler 补写，不重跑 Agent；图返回成功但发布失败/提交结果未知时不得 SUCCEEDED。失败/取消/超时须依据相应证据；错误仅安全摘要。 |
| Evaluation | Evaluator 结束得到各项结果后，与对应 Run 绑定验证后按条目/幂等键在短事务 INSERT PENDING→最终状态。若当次启动未登记可先提前登记（随后调用），否则在完整输入可验证后幂等 upsert CAS；结果文件和 DB 不是原子，先持久化不可变的原始结果/错误片段，再提交各 Evaluation 指向它，再重试关联，失败记录不伪成功。已有评估重放只读/幂等，新增 evaluator 或版本重新评估另建 ID。 |
| Relay Trace 回填 | subscriber/worker 在别的事务 CAS 更新 Run 的 `relay_root_uuid`/trace 列；短事务失败重试，与业务终态互不等待。Root UUID 首写胜出、Null 可回填、同值幂等，未关联/冲突作为待查而非假完整。不把事件写入表，只有根引用、导出状态、计数等最小元数据。计数在终态导出后由具体 sink 更新。 |
| Experiment 汇总 | 按 §6 使用同一 Experiment 行事务串行化计划封存、子行变更及 COUNT 快照；无重复增量计数。协调器显式确认计划完整并封存后，仅所有已登记 Run 终态才可 COMPLETED；失败 Run 不导致 Experiment FAILED。Evaluation 可在完成后新增，统计仍按锁内重算更新，不改变终态/完成时间。 |

`RecordScope` 由已验证 principal 给出，不接受请求 body 任意 UUID 越权；先用现有 auth/owner/准入约束取得可授权标识，再进入 adapter。`scope_id` 可来自稳定系统命名空间，不直接使用未文档化的主体身份字段。Task 输入在授权下读取，metadata 的白名单/过滤先于 hash 和入库。数据库隔离的用户授权与错误持久化分开：禁止将秘密塞入请求/hash 输出。保留错误只限枚举和不会回显密钥/正文的摘要，未清洗的异常留在受权日志。

**幂等分层。** 不只是数据库唯一键：API/JobStore/Dask 重试 + adapter/worker 重试可能重复调用；同幂等键相同语义 payload 返回同资源，冲突拒绝，CAS 终态只允许同值/无操作；不要以“更新成功”掩盖第二次已无用。数据库保证的是**唯一键和 CAS 写一次**，不能凭空保证外部 Agent/LLM/tool 的单次执行。上层的重试策略和取消重发继续归现有系统，Evolution 不自行再执行失败 Agent。

**非原子补偿。** PG 自身事务可涵盖本公司相关表，但不能涵盖文件、S3、Artifact Store、Relay 导出、NAT JobStore/Dask 或 Eval 子进程。对 Dask：先记录 PENDING intent，后 enqueue；明确未接收可标 NOT_APPLIED 再按原 API 允许的重试语义处理（不自动复用“失败”请求直接再交给 Dask）；结果未知保持 PENDING 由对账查同一 job ID、任务状态/未来和交付证据；确认已消费转 ENQUEUED；若 Dask 丢失或 worker 失联，不从调度层猜测 Agent 是否做事，使用 fencing/幂等、显式业务失败或授权重试（新 Run）。无新增 dispatch 表时，以 Run 自身状态/版本/原 job ID 做最小补偿；若需要多 attempt 投递审计且五表不够，作为新增表评审项，不在本设计偷偷扩表。Dask 不保证跨进程 ContextVar、不保证 exactly-once；worker fencing 和所有权继续使用现有 admission/JobStore，不在 Evolution 重做它。

**删除、外键、存储边界。**

- Job 到期/删除发生在 `job_info` / `job_events` / `job_access` 等原库，Evolution 不 FK 它们；`job_id/workflow_run_id/thread_id` 是保留的引用字符串，清理后仍可读历史但需标“原 Job 可能已清理”，不承诺从已清理的 JobStore 取回报告/事件。`thread_id` 或 checkpoint 删除只影响会话恢复。`job_system` 命名未来 MCP 等不同 job 来源，不能仅一个 `job_id` 混为全局外键。
- Dataset 默认 RETIRED，不物理删历史；`evolution_tasks` 和 `experiments` FK RESTRICT，避免有引用时删 version。任务内容可能含敏感输入，删除/匿名化和法律保留属于显式受权流程。现有五表无完整删除审计/擦除模型：若必须删除含数据 Task 或原字节，不能靠改不可变行或依赖级联；标记未可读状态、撤回 URI 权限、清理受管 blob，并另设计所需的脱敏墓志/操作记录。`retired_at` 不等于已删字节，旧实验与审计继续可见须符合权限和保留政策。同内容新版本仍是新 dataset_id/version，不覆盖旧行。
- Artifact/trace/dataset/result URI 是配置的引用，不把字节或完整文件正文塞进 DB；metadata 记录安全定位、digest、类型和必要权限域。写入内容必须是不可变对象（或经支持的版本指针）并先验证归属；对 `job_id+artifact_id` owner 读取沿用现有 guardrails（`API/routes/jobs.py:1297–1326`、`A/deep_researcher/sandbox/artifacts/store.py:64–98`）。元数据可先存在而 blob 暂缺/被保留期回收，需表现不可读，不能自动重建。Evolution 的五表事务并不使 Artifact Store 的 SQL 与对象存储事务原子；如无内容版本/授权接口，可通过独立自有发布器写版本化对象并只存安全引用，不假定普通 PDF 上传现在就是 artifact。禁止将临时签名 URL 落库。

## 11. Reproducibility Strategy

**快照规则。** Experiment Snapshot 是脱敏、不可变的**计划配置**，不是对运行时事实的承诺，也不是重放代理所需的秘密或代码副本；部分字段不收集时用 null/unknown。`Run.effective_snapshot` 是每次执行实际可观测配置、差异及其来源，如数据源筛选/工具集、model 端点版本；二者分开保存、按字段比较。不得把未知值替换为全局默认后声称已验证；当前默认配置可以记为配置意图，运行时版本需有实际观测证据。已有 config YAML/环境变量中的密钥在读取前排除，不进入 hash 的材料。

| Snapshot 项 | 可取得来源与失败处理 |
|---|---|
| Git Commit / Dirty Tree / Agent Version | 在可信构建/部署记录 commit、dirty 状态（Nix/容器不保证 `.git` 可读，则 null）；`agent_version` 可用已安装包元数据（当前 2.2.0，P0-01）或发布版本，不把它等同 commit；部署可变/dirty 要显式标真。 |
| Model IDs | 按角色记录 provider `model_id`、可选 deployment/revision、来源配置/运行时观测；`A/deep_researcher/register.py:222–242` 的模型引用和 Relay 可见请求模型可作线索；provider 内部版本仍可能未知，别把模型名当不可变权重版本。 |
| Prompt Hash | 对已解析角色模板字节取 SHA-256，保存各角色 key/摘要和算法版本，不渲染用户消息、不把提示词全文/秘密写 DB；模板来源 `A/deep_researcher/agent.py:185–193` → `common/prompt_utils.py:37–55`。缺失模板不产生空串成功 hash。 |
| Tool Set | 保存本次生效工具名称的有序集合/摘要、来源包 revision（可取得时）与配置 hash 版本。来源：`A/deep_researcher/register.py:193–210,259–270` 与 `data_source_registry.py:148–155,193–253`；无统一工具谱系时 revision=未知。 |
| Retrieval Config / Embedding / Reranker | 保存配置中可观测 backend、filter/top_k、集合/index scope、模型名和版本或 unknown；不能把 Foundational RAG 外部 reranker 模型猜成已知（`sources/knowledge_layer/src/register.py:100–128,220–270,363–475,605–635`；`foundational_rag/adapter.py:308–339`；`llamaindex/adapter.py:540–548`；`nemo_retriever/_local_client.py:390–395,440–445`）。 |
| Dataset Version | 记录 dataset_id/version/content_hash/schema 与来源 manifest hash；同名/同 path 不能代替数据集版本。`Experiments` 保存明确的 pinned Dataset ID，任务源条目与导入版一致。 |
| Evaluator Version / Judge | 保存 evaluator 注册名、代码/包版本（未知则 null）、config hash/版本、judge provider/model/deployment；现有两个注册入口证据 `B/freshqa/src/evaluator.py:465–470,804–829`、`B/deepsearch_qa/src/register.py:488–499,720–735`。不把 judge 同配置别名的未知后端版本伪造出来。 |

建议 typed snapshot:
`ModelSnapshot = {roles: {role: ModelRef | unknown}, extra?: tagged}`；`ModelRef = {provider?, model_id, deployment?, revision?}`；`PromptSnapshot = {algorithm_version, entries: [role, source_id, hash]}`；`ToolSnapshot = {names: list[str] | null, versions_by_name: {...} | null, config_hash?}`；`RetrievalSnapshot = {backend?, config: JsonValue-Safe | null, embedding: ModelRef | null, reranker: ModelRef | null, index_version?}`；`DatasetSnapshot = {dataset_id?, version?, content_hash?}`；`EvaluatorSnapshot = {entries: [{name, version?, config_hash, judge: ModelRef?}] | null}`。空列表是确认“没有 evaluator”，null 是未知；无法确认角色/工具完整集合时用 null 而非空。全部 Pydantic forbid extra、限制集合/长度。`EffectiveRunSnapshot` 保存 `{snapshot_version, observed_at, fields, differences}`：`fields` 按 model/prompt/tool/retrieval 分别记录 `value | null`、`evidence_source: CONFIG_RESOLUTION | RUNTIME_OBSERVATION | UNKNOWN`、`source_ref?`（受控安全定位）和 `observed_at?`；`differences` 对每个可比较字段记录 `path, planned_value, effective_value, comparison: SAME | DIFFERENT | UNKNOWN, reason?, source`。计划与实际值均脱敏；未知不可假设相等。完整记录实际可观测项和变化，禁止将用户正文、secret 或临时 URL 放入；实际不一致并不自动修改计划快照或宣告错误。写入 RUNNING 前尽可能捕获已解析配置，运行时发现新事实后在终态前按 CAS 补充，终态后只允许带来源与审计的追加观测修正；不声称现有源码已暴露所有运行事实。

**规范化 Hash v1。** 定义为 `sha256-canonical-json-v1`（与对象值 hash 版本分开，算法为 SHA-256 + 确定性字节编码，不新增 JCS/canonicaljson 库）。做法：先按字段白名单/敏感值过滤/规范化（键排序、整数不做浮点转换、拒绝 NaN/Infinity、限制深度/长度、不把 dict/set 迭代顺序混入）；UTC 时间统一微秒 `Z`，UUID 统一 canonical 小写，文本 Unicode 按原码点 UTF-8（不隐式 NFKC），缺失与显式 null 区分并在 snapshot 表示 unknown；编码为无多余空白、非 ASCII Unicode 按 UTF-8 原码点、只转义必要引号/反斜杠/控制字符、对象成员按键 UTF-16 code unit 字典序排序的 JSON；算法在编码前加域前缀 `deep-researcher.evolution.<type>.v1`，hex 后加 `sha256:`。与 RFC JCS 仅符号/码点细节不同，此 v1 是本协议自己的确定性约定，不宣称是 RFC JCS 实现。Dataset 的 `content_hash` 是对不可变版本 manifest 的排序字节/条目摘要（含源条目身份、payload 摘要、PDF 文档版本/证据引用位置与量），算法版本单独存；原始文件字节需保存自己的校验摘要。Hash 不含凭据、临时的 request/job 或当前时间等非语义字段；字段脱敏意味着更换同语义凭据不改变 config hash，应另有部署标识而非对 secret 做 hash。相同业务语义内容 hash 相同；schema/normalizer/prompt 模板或模型变更须反映在相关快照/hash 版本，不能重用旧版本假称旧 hash。

## 12. SQLite Compatibility

业务实现以同一 Core 类型与 repository 为路径，PostgreSQL 和 SQLite 的差异集中在编译类型/连接设置，不维护两套 schema、SQL writer 或 SQLite-only 逻辑。

- **已确认 API（本机 SQLAlchemy 2.0.50）：** `Uuid(as_uuid=True)` 默认对支持 native UUID 的 Postgres 使用 UUID，对 SQLite 的 fallback 使用 CHAR(32) 并转换 Python UUID（`SP/sqlalchemy/sql/sqltypes.py:3619–3713`）；`JSON` 可用 `.with_variant(JSONB, 'postgresql')`（`type_api.py:651–695`、`postgresql/json.py:235–264`）；DateTime `timezone=True` 不等于 SQLite 保存了时区（`sqltypes.py:739–805`）。不用 PostgreSQL-only UUID, ARRAY, INET、GIN、`ON CONFLICT`、`ILIKE`、`gen_random_uuid()`、server-generated timestamps 或部分索引作为唯一正确性路径。
- **类型细节：** 采用 §4 `json_type`；`none_as_null=True` 防 JSON null 混淆 SQL NULL。`DateTime(timezone=True)` 加 UTC `TypeDecorator`，写入规范化 UTC 微秒无 aware 转换偏差，读取恢复 tz-aware UTC；时间比较与 ordering 要在 SQLite/Postgres 相同，不依赖字符串排序偶然一致。`Double`、`BigInteger`、Boolean 有 SQLite 等价类型；JSON 序列化必须是等价 canonical JSON 且反序列化后通过 Pydantic；SQLite JSON 不用于必要查询，若今后 JSON query 需新工程决策。`Uuid` 数据库格式不能被外部当成协议格式。
- **约束/并发：** SQLite 需要每个连接启用 `PRAGMA foreign_keys=ON`（SQLAlchemy connect/pool checkout 事件）；不依赖 SQLite 默认关闭外键。用普通 `UniqueConstraint`/FK/CHECK、短 `BEGIN` 事务和条件 UPDATE CAS；不能依赖 `FOR UPDATE`。按数据库忙碌/SQLAlchemy 可重试异常重置事务/有界重试；避免持事务等待外部调用。若 WAL/busy_timeout 成为选型，这是连接配置，不是业务分叉，需联调验证。SQLite 单写锁适合开发/低并发，不是多 worker 生产并发或高可用保证；Dask 多进程共享 SQLite 并非推荐组合。
- **迁移和测试：** 本仓库没有统一 migration 框架。P0-03 不创建表/迁移；未来实施在评审后以固定版本的 Core MetaData DDL 或独立可审计初始化策略管理，并检查持久化 schema 版本；不修改 NAT/JobStore/Checkpoint SQL。SQLite 测试须实际启用 FK 后验证复合外键、唯一键、CHECK、rollback、CAS 重试和 datetime/null 行为；PostgreSQL CI 是生产约束验收，不能只以 SQLite 测试通过声称一致。SQLite 不保证事务跨 ATTACH 库、网络/S3 或 Dask；同一事务边界原则仍适用。

## 13. Test Requirements

**本阶段不编写、不运行测试**；下面是 P0-04 实现接受标准后的最小覆盖。测试路径未来可放 `tests/deep_researcher_agent/evolution/`（新目录不在 P0-03 创建）；遵守 `pyproject.toml:127–148` 的 pytest importlib/async auto，外部 PostgreSQL 标 integration，既有 CI 需含这些用例。适配器可复用 Relay 现有 tmp-file 隔离方式和 SQLite/Postgres 测试模式，不调用真模型、网络或线上库。

1. **Pydantic/ID：** 版本 UUID 验证、canonical serialization、naive 时间/重复 JSON key/NaN/超额深度长度/extra 字段拒绝；元数据白名单拒绝 secrets 字段/不合格 URI；null 和空集合未混淆；稳定 ID 和 NAT `_repN`/真实源 ID 冲突；hash v1 与已知向量稳定性（对象键顺序无关、语义字段变化必变、秘密变化不生成可恢复指纹）。
2. **表与状态：** 在 SQLite（FK on）和 PostgreSQL 验证 PK/FK/UQ/CHECK、dataset/source 唯一、复合 retry FK、一 Task 多 Run/一 Experiment 多 Run/一 Run 多 Evaluation、不同 evaluator 同 run 重评、终态不回 RUNNING、重复 CAS 幂等、并发同 request key 只一成功、payload 冲突拒绝、终态重放不改时间/分数；同 scope/task/experiment/dataset 及 session/dataset 跨表验证；Job/Checkpoint/Events 表不被新建或写入。Run 延迟 Relay start/end 和重复回填不改业务状态；乱序 parent、缺事件、多个 root 抢绑、计数 partial 均覆盖。
3. **Adapter/NAT：** 原 Agent 输入输出、tool 执行、错误传播和 Job 行为回归不变；sync 和 Dask 序列化传 Evolution ID 不依赖 ContextVar；worker 重启/提交异常/入队成功但 DB 未确认时 `PENDING` 不自动重做 Agent；Job 成功但 Run 持久化失败可补写；清理 Job/Checkpoint 后 Evolution 行仍可读且没有失效 FK；Job 入队失败与取消/超时/中断状态证据；agent graph 返回后外层校验/产物失败仍不得 SUCCEEDED。
4. **Relay：** 实际注册/注销 `nemo_relay.subscribers.register`、只注入白名单且不覆盖内置 metadata；root UUID 可从可信 scope handle 或 subscriber 确认；不读正文不写完整 event；慢 DB 下 callback 有界/不阻塞、shutdown drain/丢失/排队满行为；parent_uuid 重建、ATOF 部分行/追加多 run/OTLP 缺失、轨迹未导出不改业务终态；清理后 subscriber 不再泄漏；隐私测试覆盖事件正文/metadata 和错误信息。
5. **Eval：** 在 `run_one`/对应操作之前构造 bindings，缺失 run 映射宁可阻断被跟踪执行也不能评分后补造；NAT EvalInput/EvalOutput 两方向转换保持原 item score/id/reasoning，多个 Run items 不混总分；真实 0 分、skipped、`EvalOutputItem.error`、异常+0、timeout/cancel 区分；重复评分/版本不同的新记录；原始结果文件不覆盖、不可读 URL、不假定 evaluator 收到 Relay metadata；已有 FreshQA/DeepSearchQA 语义不因 adapter 改变（仅新增测试或不改旧源码）。
6. **Reproducibility/兼容：** commit 缺失/不可读 Git/脏树未知正确为 null/true/dirty，不伪造当前模型版本；快照与 hash 脱敏不漏 API Key/Token/密码/环境主机；Snapshots 空列表 vs 未知；SQLite-only 行为与 Postgres 差异测试、无 PG-only SQL 的返回/排序/并发限制；测试不连接真实外部服务，生产错误消息不泄漏敏感原值。

**P0-03-R1 必须新增的具体验收场景：**

1. 计划清单含 1000 个 Run，部分 SUCCEEDED、部分 FAILED/CANCELLED/TIMED_OUT：封存后终态齐备时 Experiment 为 COMPLETED 而非 FAILED；各计数精确、重放/并发重算不双计。测试失败重试在封存前计入总数，封存后拒绝加入旧实验；模拟漏登记的计划清单时拒绝封存。
2. Evaluation 的 `overall_score=null`，多个带尺度和版本的数值/布尔/分类 MetricResult 正常完成时可 SUCCEEDED；验证 scale 不匹配被拒绝、空总分不转失败。
3. 真正得分 0.0 以 SCORED/NUMERIC 保存；evaluator 明确报错但输出 0.0 时以 ERROR/无标准化数值保存，原值仅保存在安全原始结果引用；旧 evaluator 信息不足时不得猜测成功。
4. Experiment 计划模型、Prompt hash、Tool Set、Retrieval 与 Run 实际值不一致时，四项差异、各自来源和观测时间均可追溯；缺失实际值为 UNKNOWN 而非 SAME，计划 snapshot 不被覆盖。
5. 模拟 Agent Graph 成功返回，但结果发布、读取、hash 验证或 JobStore 最终提交失败/结果未知：Run 不得 SUCCEEDED；之后真实持久化完成且安全引用/版本化 hash 验证成功才可 CAS 成功。校验 `input_ref/output_ref` 非正文、拒绝跨 owner 或可变/过期引用。
6. 同一 Run 多 evaluator、多版本和同 evaluator 有意重复评估均生成独立 Evaluation；相同幂等键重放不覆盖历史，新的成功评价在 Experiment 已完成后仅增加正确的 evaluation 统计，不改变完成状态/时间。
7. 分别模拟 root 已关联但事件缺失、事件已记录但 ATOF 未导出、ATOF 已导出但完整性未知，确保三轴独立且任意迟到/重放事件不改变 Run 状态；同步覆盖 PostgreSQL 与启用 FK 的 SQLite。

## 14. Open Questions

1. **同步发现边界与结果持久化：** 普通 NAT serve/CLI 的 per-request 包装落点是受支持的 NAT 扩展/既有权衡还是仅由 API adapter 包装；Chat/Deep 注册函数与 runtime 之间存在 NAT 内部边界。当前 JobStore 结果不自动提供不可变 ArtifactRef，需评审同步和异步路径的结果发布器、授权与不可变版本来源、hash 使用的逻辑字节编码、跨存储失败补偿；在这些证据可用前不能声称能将 Run 标为 SUCCEEDED。取消/断线超时退出证据及一个 turn 与 `thread_id` 的关系仍需验证。
2. **Evaluation 的粒度与批量协调：** 本设计一 EvalInput item 对应一 Evaluation（NAT 批次聚合可放结果文件）。若业务实际把一个 Run 的多指标视为单次 Evaluation，需评审 `metric_details` 的划分与批量状态表示；独立批量记录表超出五表。另需确认真实 Eval 集成落点（包装 workflow 返回结果还是另建执行协调层），不能靠 monkey-patch NAT 私有局部函数。
3. **实验协调实现：** 本版确定计划封存且已登记 Run 全终态后才可 COMPLETED，Run 失败不等于实验失败，封存后重试要新实验。仍需决定计划清单可信来源、如何证明没有遗漏、是否允许空计划及何种不可恢复协调错误属于 Experiment FAILED；统计串行化成本和终态后评价统计更新的权限/保留策略需联调。
4. **Trace 可观察性：** ATOF 文件/对象存储 vs OTLP 的 `trace_uri` 规范、哪些 exporter 能事后生成稳定 OTLP trace ID、root subscriber 与 Relay plugin 启动/关闭次序、多 worker 汇总、缺失/冲突恢复与保留期。若目前订阅/导出接口无法观测真实 flush/文件完整性，需要独立受权 sink 引用或离线索引，而非假定可用。
5. **删除与多租户：** 授权域如何落到 `scope_id`、跨用户协作/管理员能力和数据保留；是否要求删除输入/评测内容的可审计合规流程，以及内容被删除后保留哪些 ID/哈希；当前五表取消物理级联，Dataset RETIRED 不是字节删除。Artifact/document 发布器、访问策略和 URI 权限需与现有上传/artifact 分开定界。
6. **Repro 完整性：** 实际部署提供哪些 commit/config/tool/index/evaluator 证据，远端 provider 版本无法确切获取时在 UI/查询层如何表达 unknown；计划配置变更须新 Experiment，实际配置偏差记 Run 快照，但差异达到什么程度需要阻止执行仍待决策；以及在不把 secret 写盘前提下如何区分凭据/部署政策变化。
7. **范围/数据迁移：** 后续是否纳入 MCP Job、离线导入的旧 NAT eval 文件、原生非评测的独立 Deep workflow；谁负责任务调度重试与 reconciliation（不在 Evolution 内实现 Temporal 式调度）；五表初始 DDL 的管理/版本记录放在何处，是否需要新的生产 DB URL 或复用，以及在正式实现前对 Postgres 权限/备份/迁移做设计评审。

---

**设计结论/交接：** 六个 Pydantic 业务 Schema 位于 §3（公共类型 common、dataset/task/experiment/run/trajectory/evaluation），五张 SQLAlchemy Core 表完整字段在 §4，Trajectory 仅为 Run 引用投影；ID 与三个 Adapter 是拟议协议，非已实现代码。需要 P0-04 前确认 §14，特别是同步入口、per-item eval 注入、状态退出证据和 trace 完整性；不创建代码目录、不运行测试或数据库操作。交付完成后不进入下一阶段。
