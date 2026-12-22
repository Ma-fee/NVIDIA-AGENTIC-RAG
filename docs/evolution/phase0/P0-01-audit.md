# P0-01 本地仓库审计报告

审计基线：当前本地仓库及当前 `.venv` 已安装内容。未修改源码，未安装/升级依赖，未运行应用、数据库迁移、测试、格式化或修复。以下结论不包含其他分支、线上服务或仓库外版本。读取 Git 元数据时设置 `GIT_OPTIONAL_LOCKS=0`。核心导入检查使用 `.venv/bin/python -B` / `python3 -B` 与 Python audit hook，拦截文件写入、子进程、网络和 SQLite 副作用。本报告是除审计前已有修改外的唯一新增文件。

## 1. 环境信息

| 项目 | 实测结果 |
| --- | --- |
| 操作系统 | Ubuntu 24.04.5 LTS (Noble Numbat)，`/etc/os-release` |
| Python | PATH 中只有 `python3`，为 `/usr/bin/python3`，3.12.3；`.venv/bin/python` 指向 uv 管理的 CPython 3.13.18；`python` 命令不存在 |
| uv | 0.14.0，`/home/mafee/.local/bin/uv`（aarch64 Linux 构建） |
| Git | 2.43.0 |
| 当前目录 | `/home/mafee/Downloads/NVIDIA-AI/deep-researcher-agent` |
| 分支 / commit | `develop`；`951a1a1114e9818073ddbe2a5fdbfa824751f4d3` |
| 跟踪父分支 | `origin/develop` |
| 工作区 | 审计开始前已有 `pyproject.toml`、`uv.lock` 两处未提交修改；除本报告外未新增其他文件 |
| `.venv` | 存在，Python 3.13.18；不能仅凭它推断锁定依赖均已同步 |

核心导入结果（未执行真实业务调用）：

| 包 | `.venv` 元数据版本 | `.venv` 导入 | 系统 Python 3.12 |
| --- | --- | --- | --- |
| nvidia-nat-core | 1.8.0 | `nat`：OK | 不可导入 |
| nvidia-nat | 1.8.0 | `nat.plugins.langchain`：OK | 不可导入 |
| nvidia-nat-eval | 1.8.0 | `nat.plugins.eval.data_models.evaluator_io`：OK | 不可导入 |
| nemo-relay | 0.8.0 | `nemo_relay`：OK | 不可导入 |
| deepagents | 0.7.7 | OK | 不可导入 |
| langchain | 1.3.15 | OK | 不可导入 |
| langchain-core | 1.5.6 | OK | 不可导入 |
| langgraph | 1.2.11 | `langgraph.graph`：OK | 不可导入 |
| pydantic | **2.13.4** | OK | 不可导入 |
| sqlalchemy | 2.0.50 | OK | 不可导入 |
| psycopg | 3.3.4 | OK | 不可导入 |
| asyncpg | 0.31.0 | OK | 不可导入 |
| redis | 4.6.0 | OK | 不可导入 |
| deep-researcher-agent | 2.2.0 | `deep_researcher_agent`：OK | 缺失 |
| deep-researcher-api | 0.1.0 | `deep_researcher_api`：OK | 缺失 |
| data-designer | 未安装 | `data_designer`：缺失 | 缺失 |
| nemo-fabric | 未安装 | `nemo_fabric`：缺失 | 缺失 |
| ragas | 未安装 | `ragas`：缺失 | 缺失 |

**同步差异：** 当前工作区 `pyproject.toml` 与 `uv.lock` 已有未提交依赖变化，锁定 `pydantic==2.14.4`，但 `.venv` 仍安装 2.13.4；新加入的 `data-designer`、`nemo-fabric`、`ragas` 在 lock 中存在而未安装。禁止安装，因此没有验证这些包实际可运行。未执行网络或数据库探活，数据库可达性未知。

## 2. 项目依赖

### 2.1 声明入口与独立项目

根 [`pyproject.toml`](../../../pyproject.toml) 使用 setuptools，要求 Python `>=3.11,<3.14`；uv workspace 包含 `sources/*`、`frontends/deep_researcher_api`、`frontends/cli`、`frontends/debug`、`frontends/benchmarks/freshqa`、`frontends/benchmarks/deepsearch_qa`，**排除 `mcp`**。`deepresearch_bench` 没有独立 `pyproject.toml`，走根包配置。`environments/nemo_retriever_local` 是单独解析的嵌入环境。

| 项目文件 | 依赖声明 |
| --- | --- |
| 根 `pyproject.toml` | 核心：精确 NAT 1.8.0 系列、NAT eval/profiler/redis/security；`nemo-relay[deepagents,langchain,langgraph]>=0.8,<0.9`；`deepagents>=0.7.4,<0.8`；Postgres/SQLite checkpoint、psycopg[binary]、asyncpg、aiosqlite、Modal、aiofiles、knowledge-layer[all]。已有未提交增量：`data-designer>=1.2.0`、`nemo-fabric>=0.9.0a20261221`、`ragas>=0.4.4`。可选 extras：`pii`、`s3`、`sandboxed-python-test`、`dev`、`docs`、`viz`；另定义 `dependency-groups.dev`（含 workspace 包）。 |
| `uv.lock` | 根/workspace 锁定文件，`requires-python >=3.11,<3.14`，带按 Python 版本分流 resolution markers；当前 dirty lock 已含新增三包，HEAD lock 不含。 |
| `mcp/pyproject.toml` + `mcp/uv.lock` | 独立 resolution；根 agent `>=2.0,<3`、nvidia-nat-core 1.8.0、asyncpg、msgpack、MCP 1.28.1、Tavily 等；extra `dev`。没有 pydantic/sqlalchemy/langchain 直接声明，上述经依赖传递安装。 |
| `frontends/deep_researcher_api/pyproject.toml` | 直接依赖根 agent、FastAPI、Dask、SQLAlchemy、aiosqlite、asyncpg、pydantic、langchain-core、multipart、JWT、hvac；extra `postgres` 增加 psycopg[binary]，extra `dev` 增加 pytest 等。 |
| `frontends/cli/pyproject.toml` | 根 agent、rich、dotenv、httpx、pydantic、prompt_toolkit；没有 pytest extra。 |
| `frontends/debug/pyproject.toml` | FastAPI；extra `dev` 为 pytest。 |
| `frontends/benchmarks/freshqa/pyproject.toml` | nvidia-nat-eval==1.8.0、pytz、pydantic；注册 `nat.plugins` entry point。 |
| `frontends/benchmarks/deepsearch_qa/pyproject.toml` | nvidia-nat-eval==1.8.0、httpx、pydantic；注册 `nat.plugins` entry point。 |
| `sources/*/pyproject.toml` | 各自独立包：knowledge-layer 基础为 httpx/pydantic/dotenv，extras `llamaindex`、`foundational_rag`、`opensearch`、`azure_ai_search`、`all`；Tavily/Exa/Nimble/You.com 依赖 httpx/pydantic 与各自 langchain 集成；Google Scholar 依赖 aiohttp/pydantic；GSF 依赖 httpx、NAT core、pydantic；DuckDuckGo 依赖 ddgs/pydantic；Polymarket 依赖 httpx/pydantic。 |
| `environments/nemo_retriever_local/pyproject.toml` | Python `>=3.12,<3.13`，根 agent、API、knowledge-layer、nemo-retriever、Tavily、filelock；`dependency-groups.test`。 |
| 独立 `frontends/ui` | Node/npm 前端，不是 Python 包；有自有关联与 lock（本次未做前端依赖图）。 |

### 2.2 指定包的实际锁定版本

“直接”按每个声明项目的 `[project].dependencies` / extras 判断，不把 workspace 父子关系等同于依赖方向。

| 包 | 当前根 `uv.lock` | HEAD `uv.lock` | MCP lock | NRL 独立 lock | 性质 |
| --- | --- | --- | --- | --- | --- |
| nvidia-nat-core | 1.8.0 | 1.8.0 | 1.8.0 | 1.8.0 | 根、MCP、GSF **直接**；其他 NAT 包与插件传递 |
| nvidia-nat | 1.8.0 | 1.8.0 | 1.8.0 | 1.8.0 | 根**直接带 extras**；随 core/集成传递 |
| nvidia-nat-eval | 1.8.0 | 1.8.0 | 1.8.0 | 1.8.0 | 根及两个 benchmark 项目**直接**；另经 NAT 集成传递 |
| nemo-relay | 0.8.0 | 0.8.0 | 0.8.0 | 0.8.0 | 根**直接带 extras**；其他包传递 |
| deepagents | 0.7.7 | 0.7.7 | 0.7.7 | 0.7.8 | 根**直接**；Modal/langchain 等传递 |
| langchain | 1.3.15 | 1.3.15 | 1.3.15 | 1.3.15 | 根为**间接**，经 deepagents、RAG/依赖等；NAT LangChain 集成等亦依赖它 |
| langchain-core | 1.5.6 | 1.5.6 | 1.5.6 | 1.6.0 | API、MCP **直接**；根和多数其他项目为**间接** |
| langgraph | 1.2.11 | 1.2.11 | 1.2.11 | 1.2.11 | 根/MCP 基础依赖为间接；MCP extra dev 是直接；API 的声明为通过 langchain-core 传递（未声明为根直接） |
| pydantic | 2.14.4 | 2.13.4 | 2.13.4 | 2.14.0b1 | 根为**间接**；API/CLI/sources/evaluator 为直接；本次未提交解析发生变化 |
| sqlalchemy | 2.0.50 | 2.0.50 | 2.0.50 | 2.1.0b3 | API 直接；根经 NAT async-endpoints 和依赖间接；NRL lock 预发布版本 |
| psycopg | 3.3.4 | 3.3.4 | 3.3.4 | 3.3.4 | 根直接 `[binary]`；API 的 `postgres`/`dev` extra 直接；其他传递 |
| asyncpg | 0.31.0 | 0.31.0 | 0.31.0 | 0.31.0 | 根、API、MCP **直接**；Postgres checkpoint 集成亦使用 |
| redis | 4.6.0 | 4.6.0 | 4.6.0 | 4.6.0 | 经 `nvidia-nat-redis` 传递，非上述项目的直接依赖 |

补充：`cryptography` 根 lock 为 46.0.7，MCP lock 为 50.0.0；CI/README 对其隔离区间有说明。根 workspace lock 不能替代 `mcp/uv.lock` 或 NRL lock。当前 `.venv` 是已安装快照，不等于任一 lock 的完整安装。

## 3. Agent 执行架构

| 能力 | 真实入口与关键符号 |
| --- | --- |
| Deep Researcher 创建 | [`register.py`](../../../src/deep_researcher_agent/agents/deep_researcher/register.py)：`DeepResearchAgentConfig` / `deep_research_agent()`；构造类为 [`agent.py`](../../../src/deep_researcher_agent/agents/deep_researcher/agent.py) 的 `DeepResearcherAgent`。独立 benchmark NAT 函数是 `deep_research_workflow()`。 |
| Deep graph 装配 | [`factory.py`](../../../src/deep_researcher_agent/agents/deep_researcher/factory.py)：`DeepResearchGraphContext`、`build_deep_research_tool_set()`、`build_deep_research_middleware_set()`、`build_deep_research_subagents()`、`build_deep_research_graph()`。graph 使用 `create_deep_agent(...)`，worker 使用 `build_researcher_runnable()` → `create_agent(...)`。 |
| Chat Researcher 创建 | [`register.py`](../../../src/deep_researcher_agent/agents/chat_researcher/register.py)：`ChatDeepResearcherConfig(name="chat_deepresearcher_agent")` / `chat_deepresearcher_agent()`；构造器 [`agent.py`](../../../src/deep_researcher_agent/agents/chat_researcher/agent.py)：`ChatResearcherAgent`。compose 通过注入的 `intent_classifier_fn`、`shallow_research_fn`、`deep_research_fn`、`clarifier_fn` 调用 NAT 函数。 |
| Agent 执行入口 | Chat graph：`ChatResearcherAgent._build_graph()`（`StateGraph` 节点 `intent_classifier`、`shallow_research`、`clarifier`、`deep_research`、`report_ask`、`report_edit`、`hybrid_research`）和 `run(state, thread_id)` → `self._graph.ainvoke`。Deep：`DeepResearcherAgent.run(state)` → orchestrator `agent.ainvoke`。Web 路径调用 Chat 绑定的 `_run_impl` → `agent.run`；异步任务 [`jobs/runner.py`](../../../frontends/deep_researcher_api/src/deep_researcher_api/jobs/runner.py) 调用 `_run_agent`、`run_relay_workflow`；HTTP 路由与 job store 属于 API 层。 |
| 状态定义 | [`chat_researcher/models/state.py`](../../../src/deep_researcher_agent/agents/chat_researcher/models/state.py)：`ChatResearcherState`；字段包括 `messages`（`add_messages`）、`user_info`、`data_sources`、`database_name`、`user_intent`、`depth_decision`、`final_report`、`shallow_result`、`clarifier_result`、`original_query`、`available_documents`、`skip_clarifier`、`active_report_job_id`、`catalog_context`、`catalog_request_id`、`last_report_markdown`、`workflow_outcome`。Deep：[`models/state.py`](../../../src/deep_researcher_agent/agents/deep_researcher/models/state.py)：`DeepResearchAgentState`，含 `messages`、`data_sources`、`user_info`、`tools_info`、`todos`、`files`（合并 reducer）、`subagents`、`rubric`、`clarifier_result`、`available_documents`。共享虚拟文件系统及 runtime 在 [`deepagents_runtime.py`](../../../src/deep_researcher_agent/agents/deep_researcher/deepagents_runtime.py) `DeepAgentsRuntime`。 |
| Middleware 注册 | Deep 在 [`factory.py`](../../../src/deep_researcher_agent/agents/deep_researcher/factory.py)：`build_common_middleware`、`build_orchestrator_middleware`、`build_source_router_middleware`、`build_deep_research_middleware_set`、`runtime_visibility_middleware`、各角色 `_subagent_spec` / graph 的 `middleware=`；类位于 [`custom_middleware.py`](../../../src/deep_researcher_agent/agents/deep_researcher/custom_middleware.py)，例如 `StructuredResponseTextFallbackMiddleware`、`ResearcherFinalizationMiddleware`、`SourceRegistryMiddleware`、`ArtifactHarvestMiddleware`、`FinalReportCommitMiddleware`、`ToolVisibilityMiddleware`、`ToolRetryMiddleware`、`ToolResultPruningMiddleware`。`merge_langchain_middleware`（Relay runtime）注入 `NemoRelayMiddleware`；factory 构建 researcher 时调用。 |
| LangGraph Checkpoint 配置 | [`configs/config_cli_default.yml`](../../../configs/config_cli_default.yml) 及 web 配置有 `workflow.checkpoint_db: ${DEEP_RESEARCHER_CHECKPOINT_DB:-./checkpoints.db}`。`ChatDeepResearcherConfig.checkpoint_db` 在 Chat `register.py` 中解析；`get_checkpointer()` 位于 [`common/__init__.py`](../../../src/deep_researcher_agent/common/__init__.py)，SQLite `aiosqlite` / Postgres `AsyncPostgresSaver` 分支并缓存；`chat_deepresearcher_agent` 调用它传给 `ChatResearcherAgent(checkpointer=...)`，`_build_graph()` 最终 `graph.compile(checkpointer=self.checkpointer)`。Conversation thread 用 `thread_id`；异步 job runner 创建独立的 `workflow_run_id` 等上下文，不等同于图 checkpoint thread。 |
| 工具注册机制 | NAT `@register_function(config_type=..., framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])` + `FunctionBaseConfig` + `FunctionInfo.from_fn`，由根 `[project.entry-points."nat.plugins"]` 加载插件。例：chat/deep `register.py`、各 source `src/register.py`（GSF 为 `@register_function_group`）。`DataSourceRegistryConfig` / `data_source_registry_fn` 在 [`common/data_source_registry.py`](../../../src/deep_researcher_agent/common/data_source_registry.py)，提供 `get_all_tool_refs`、`get_source_id_for_tool`、`populate_from_config` 等按请求筛选；Deep `factory.py` 组装工具集合，`run_research_batch` 在 [`tools/research.py`](../../../src/deep_researcher_agent/agents/deep_researcher/tools/research.py)。 |

## 4. Relay 轨迹

| 审计项 | 证据与判断 |
| --- | --- |
| 配置与初始化 | [`relay/config.py`](../../../src/deep_researcher_agent/relay/config.py)：`RelayConfig`、`RelayObservabilityConfig`、`RelayAtofConfig`、`RelayOpenTelemetryConfig`、`RelayRedactionConfig`、`RelayPricingConfig`、`to_plugin_config()`。Chat/Deep `register.py` 的 `relay` 字段加 `await _ensure_relay_started(config.relay)`；bootstrap [`relay/bootstrap.py`](../../../src/deep_researcher_agent/relay/bootstrap.py) 的 `ensure_started()`；API job runner 的 `_ensure_relay_started_for_job()` 调用同一入口。CLI 默认配置的 relay 主要被注释为可选，web 配置可写 `general.telemetry` 下 relay，默认启用 logging、ATOF 输出。 |
| Agent / 工作流采集 | [`relay/runtime.py`](../../../src/deep_researcher_agent/relay/runtime.py)：`run_agent()`、`agent_scope()`、`run_workflow()`、`workflow_scope()`、`_semantic_scope()`、`_run_at_request_boundary()`；通过 `nemo_relay.scope.push/pop` 建立父子语义 scope、`create_scope_stack()` 隔离单请求，标记 `deep-researcher.component.name/type`、`session_id`。Chat `agent.run` 的 `run_agent`；Deep orchestrator 调用 `run_agent`；API job runner 用 `run_workflow("async_..._job", ..., metadata=...)`；DeepAgents 使用 `deepagents_kwargs()` → `add_nemo_relay_integration` 与 `NemoRelayDeepAgentsCallbackHandler`。 |
| LLM 采集 | `ainvoke_with_relay()` 通过 `NemoRelayMiddleware().awrap_model_call(ModelRequest, invoke)` 包装 LangChain 调用，兼容模型命名、绑定、异常不重试已开始调用且采集失败不破坏执行。应用于 clarifier、shallow researcher、intent classifier、report rewriter、report ask、API 部分直接调用；由 NAT 构建的 agent 同时接 `NemoRelayMiddleware`。 |
| Tool 采集 | `awrap_tool_call_with_relay()` 包装 `ToolCallRequest` 和 `handler`，`ainvoke_tool_with_relay()` 直接调用工具；agent 内中间件捕获工具边界。 |
| Event 数据结构 | 本地已安装 `nemo_relay` 0.8.0 的 `_native.pyi`：`ScopeEvent(kind="scope", scope_category="start"/"end")` 和 `MarkEvent(kind="mark")`，包含 `uuid`、`parent_uuid`、`timestamp`、`name`、`data`、`metadata`、`attributes`、`category`、`category_profile`、`data_schema`、`atof_version`，Scope 另有 `annotated_request`/`annotated_response`、`to_dict()`、`to_json()`。`EventSanitizeFields` 为脱敏字段契约。 |
| Event ID / Parent ID | Event 自身主键字段为 **`uuid`**，上级是 **`parent_uuid`**（两者可空关系图；scope stack 产生嵌套）。日志 [`relay/logging.py`](../../../src/deep_researcher_agent/relay/logging.py) 用 `parent_uuid` 计算深度，tokenomics [`atof_adapter.py`](../../../src/deep_researcher_agent/tokenomics/atof_adapter.py) 的 `_event_uuid` / `_root_uuid` 建树。不是名为 `event_id` 的业务任务 ID。 |
| 导出格式 | ATOF：Relay 插件 observability v3 + 文件 sink，JSONL，默认 `./relay/deep-researcher-relay.atof.jsonl`，append/overwrite；OTLP：可选 `RelayOpenTelemetryConfig` 多 endpoint，支持 `full` / `gen_ai` / `openinference` protobuf/binary 或 gRPC，导出 tracing；本地 console/结构化日志通过 `register_logging_subscriber()`。NAT 同时有 Observability/OTEL 导出和中间步骤，不应混同 Relay scope 树。 |
| 脱敏机制 | [`relay/privacy.py`](../../../src/deep_researcher_agent/relay/privacy.py)：`request_privacy_context`、`request_privacy_from_tags`、`_redact_event_fields`、`register_privacy_sanitizers` 注册 scope/LLM/tool 请求响应 sanitizer；默认检测邮箱、电话、API key、Bearer、JWT、信用卡、各类云 key。配置 `RelayRedactionConfig` 还生成 `pii_redaction` 插件，`to_plugin_config()` 优先生效在日志订阅、ATOF、OTEL 前；文档明确不是数据治理替代品。`enable_full_payloads` 是另一个捕获范围开关。 |
| Task ID / Experiment ID 关联 | **结论：现有轨迹不能原生可靠关联通用 Task ID / Experiment ID。** 与业务 job 的关联已经存在：API async trace 的 Relay workflow metadata 带 `deep-researcher.job.id=job_id`、`deep-researcher.execution.mode=async`、`deep-researcher.agent.type`、submission trace/span ID，job NAT span metadata 也带 `workflow_run_id=job_id`、conversation_id、agent、submission 信息；`session_id` 支持 chat session 分组。但仓库中没有统一 `task_id` / `experiment_id` 字段或 Eval item-to-trace 注入链；benchmark 的 task 数据和路线也没有自动关联到 Relay trace。可按 `job_id`/自定义 metadata 扩展，当前不能说已有完整 Task/Experiment 关联。 |

## 5. Evaluation

### 5.1 注册、现有 evaluator、Schema

- NAT eval 的注册机制是 `@register_evaluator(config_type=...)`（从 `nat.cli.register_workflow` 导入），config 继承 `nat.data_models.evaluator.EvaluatorBaseConfig`，再加插件 `[project.entry-points."nat.plugins"]`。
- 根包注册的是工作流和 data source 插件，不是第三方自定义 evaluator。仓库内可见的自定义 evaluator 位于两个 benchmark 项目：
  - [`freshqa/src/evaluator.py`](../../../frontends/benchmarks/freshqa/src/evaluator.py)：`FreshQAConfig(EvaluatorBaseConfig, name="freshqa_evaluator")`、`FreshQAEvaluator(BaseEvaluator)`、`FreshQAEvalOutput(EvalOutput)`，`@register_evaluator(config_type=FreshQAConfig)` → `register_freshqa_evaluator(config, builder)`；实现 `evaluate(EvalInput)`、`evaluate_item(EvalInputItem)`，LLM judge，按 accuracy 及 split/fact type/premise/hop/year 等细分。entry point `freshqa_eval = freshqa_eval.register`（包名 `freshqa-eval`，lazy 导入 `freshqa_eval.register`，本地源文件为 `evaluator.py`）。
  - [`deepsearch_qa/src/register.py`](../../../frontends/benchmarks/deepsearch_qa/src/register.py)：`DeepSearchQAEvaluatorConfig(... name="deepsearchqa_evaluator")`、`DeepSearchQAEvaluator(BaseEvaluator)`、`DeepSearchQAEvalOutput(EvalOutput)`，同名注册函数；LLM judge 对答案正确性/过量答案等打分并聚合 precision/recall/F1 等 `ProjectRating`，逐项分数写入 `EvalOutputItem.reasoning`。entry point `deepsearch_qa_evaluator = deepsearch_qa_evaluator.register`。
  - 其余内置 evaluator 由已安装 NAT/LangChain 插件提供（如本地 site-packages 中 tunable RAG / trajectory / LangSmith），不是本仓库实现；本阶段未逐个审计其可用性。仓库配置未显式使用 RAGAS evaluator；根 dirty 声明 `ragas>=0.4.4`，本地未安装。
- 已安装 NAT 1.8.0 的 schema 位于 `site-packages/nat/data_models/evaluator.py` 和 `nat/plugins/eval/data_models/evaluator_io.py`。`EvalInput` 包含 `eval_input_items: list[EvalInputItem]`；item 有 **`id`、`input_obj`、`expected_output_obj`、`output_obj`（默认空，评估前回填）、`expected_trajectory`、`trajectory`、`full_dataset_entry`**，并有 `copy_with_updates`。`EvalOutput` 为 `average_score` + `eval_output_items`；`EvalOutputItem` 为 `id`、`score`、`reasoning`、`error=None`，默认排除 None；协议 `EvalOutputLike` / `EvalOutputItemLike` 可用于返回兼容结构。`EvaluatorLLMConfig` 提供 LLM judge 的 `llm_name`，两个本地 evaluator 都配置 judge LLM。

### 5.2 数据集和工作流入口

- FreshQA：`configs/config_full_workflow.yml` / `config_shallow_research_only.yml`，`eval.general.dataset._type: json`、`file_path: freshqa/data/FreshQA_v112425.json`、`question_key: question`、`answer_key: expected_output`、`generated_answer_key`；`output_dir` 为本地 `results`，`evaluators.freshqa._type: freshqa_evaluator`，`llm_name: judge_llm`。repo 也没有在 `git ls-files` 中看到这些 `data/*.json` 文件（只有引用），运行需另备数据集；本审计未下载。
- DeepSearch QA：`configs/config_deepsearch_qa.yml` 用 `_type: csv`、`problem` / `answer` / `generated_answer` 映射，`deepsearchqa_evaluator` 加 `max_retries: 5`，输出到 `results`。其源码有 `load_deepsearchqa_dataset(csv_path, max_samples)`。
- DeepResearch Bench：`configs/config_deep_research_bench.yml` 用 `_type: json`、`question` / `expected_output` / `generated_answer`，`workflow._type: deep_research_workflow`，**没有定义 evaluated evaluator 配置**；仓库提供 `download_drb_dataset.py` 和 `export_drb_jsonl.py` 脚本，README 明确结果导出用于后续评估，不代表 NAT eval 自动产出 RACE/FACT。Profiling 配置是另一个输入。
- 执行入口：文档/配置面向 **`nat eval --config_file ...`**（通常 `dotenv -f deploy/.env run nat eval`），NAT 解析 `general.dataset`、`evaluators` 和 `workflow`。本地也有 `frontends/benchmarks/freshqa` / `deepsearch_qa` README 实际命令。没有执行任何 eval。

### 5.3 结果存储与 PDF RAG 可行性

- 已安装 NAT 1.8.0 的 eval 运行时 `nat/plugins/eval/runtime/evaluate.py` 与 `exporters/file_eval_callback.py` 将通用结果写至 `eval.general.output_dir` 的 **`workflow_output.json`** 和每个 evaluator 的 **`<evaluator_name>_output.json`**；仓库配置 `output_dir` 均指向各自 benchmark 的 `results`。CLI 还有 `_output.json` 兼容发现。结果是本地文件，不是仓库的数据库表。MCP/API job event store 是另一条运行时持久化路径，并非 NAT eval 结果存储。
- **自定义 Evaluator 实现 PDF RAG 评估是源码上可行的**：现有两个 `@register_evaluator` 已证明可以自定义 config、输入管理、调用 LLM judge、产出 `EvalOutputItem.score/reasoning` 和聚合 `EvalOutput`，并支持并行 `evaluate` 实现和 NAT eval 文件导出。可将 PDF QA 的预期答案、参考页码/证据、检索文档和相关文档标注放进数据集条目；评估时读取 `item.output_obj`、`item.trajectory`、`item.full_dataset_entry`，调用自己的 PDF 指标/检索器或 judge。**但目前没有现成 PDF RAG evaluator、PDF 证据金标准数据集、自动任务↔trace/检索 span 映射或检索指标协议；需要 Phase 0 新增。** 这并不需要改根 agent，只需独立 workspace/package evaluator + YAML + dataset；若要复用 RAGAS 则先需确认该 dirty 依赖与当前模式且需另行安装（本审计禁止安装），不能视为已可用。且读取站点内置 LangChain/NAT evaluator 只能作为依赖行为依据，不影响是否自研可行性。

## 6. 数据持久化

| 能力 | 当前实现 / 证据 |
| --- | --- |
| PostgreSQL 使用位置 | NAT async jobs 的 job store：配置 `NAT_JOB_STORE_DB_URL`（默认 SQLite+aiosqlite），NAT `JobStore`/`JobInfo` 存 `job_info`；API [`jobs/event_store.py`](../../../frontends/deep_researcher_api/src/deep_researcher_api/jobs/event_store.py) `EventStore`/`BatchingEventStore` 存 `job_events`（同步/异步 engine，支持 SQLite/Postgres，Postgres LISTEN/NOTIFY）；API `jobs/access.py` 存 `job_access`；`jobs/admission.py` 存并发预留 `deep_research_admission`；[`knowledge/summary_store.py`](../../../src/deep_researcher_agent/knowledge/summary_store.py) `SummaryStore` 存 `summaries`；`common/__init__.py` `get_checkpointer` 用 Postgres `AsyncPostgresSaver`；artifact SQL 存储可复用 DB URL；MCP `job_store.py` / `checkpoint_todos.py` 直接 asyncpg 管 `mcp_jobs`、`mcp_schema_migrations`、checkpoint todos，独立 MCP DB 配置。 |
| SQLAlchemy Models | 根项目没有自建 `DeclarativeBase`/`Mapped` ORM model；核心表应用 SQLAlchemy **Core `Table`/metadata** 和原生 SQL：`EventStore` 的 `job_events`、`SummaryStore.summaries`、`SqlArtifactStore` 的 artifact 元数据等。NAT 安装依赖 `nat/front_ends/fastapi/async_jobs/job_store.py` 定义 `Base(DeclarativeBase)` 与 `JobInfo`（`job_info`），由 API 复用/`create_all` 管理。`job_access` / admission 使用 SQLAlchemy connection/文本 SQL 和 `_ensure_*`。API 中 `JobInfo.metadata.create_all(checkfirst=True)` 见 `routes/jobs.py`。 |
| 数据库连接配置 | API job event store 从 DB URL 规范化 `postgresql+psycopg` 同步 / `postgresql+asyncpg` 异步、SQLite+aiosqlite；连接池 cache 与 stale engine 清理；`SummaryStore` 同样规范化同步/异步；`SqlArtifactStore` 用同步 SQLAlchemy；checkpoint 用 SQLite path 或 Postgres DSN；config web `NAT_JOB_STORE_DB_URL`、`DEEP_RESEARCHER_CHECKPOINT_DB`、`DEEP_RESEARCHER_SUMMARY_DB`；Compose/Helm 有指向 Postgres 的默认 DSN。MCP `ServerSettings` 要求 `DEEP_RESEARCHER_CHECKPOINT_DB` 为 Postgres DSN。本审计未连接或验证配置可用性。 |
| Migration | **没有 Alembic、无应用 `migrations/` 版本目录**（`git ls-files` 仅见 `deploy/compose/init-db.sql`、Helm 同 `init-db.sql`、`mcp/deploy/init-mcp-db.sql`）。普通表用初始 SQL `CREATE TABLE IF NOT EXISTS`、一些运行期 `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` / `_ensure_*` + `metadata.create_all` 自举；LangGraph native checkpoint 有自己的 `checkpoint_migrations`、`checkpoints`、`checkpoint_blobs`、`checkpoint_writes`。MCP 有 `mcp_schema_migrations` 的 component/version 2 步自管迁移。因此尚无统一 schema 版本/回滚/逐步升级机制。 |
| LangGraph Checkpoint 存储 | `get_checkpointer(db_url)`：Postgres DSN（`is_postgres_dsn`）创建 `AsyncConnectionPool` / `AsyncPostgresSaver`，SQLite 创建 `aiosqlite` saver，进程内缓存；Chat graph `graph.compile(checkpointer=...)`，`thread_id` 保存会话图状态。deploy init-db 显式包含 checkpoint 表。MCP `checkpoint_todos.py` 另用 asyncpg 操作 todo checkpoint 表。 |
| PDF / Artifact | 通过 `/v1/knowledge/...`/documents 路由上传 PDF，`upload_security.save_validated_upload` 做 count/size/type/zip 安全校验并写临时文件；`KnowledgeRetriever` 的 ingestor/retriever 支持 PDF 解析及 Chroma/Foundational RAG/OpenSearch/Azure AI Search 后端，上传本身不是持久 artifact store。已有 **可选 sandbox artifact 捕获**：[`sandbox/artifacts/manager.py`](../../../src/deep_researcher_agent/agents/deep_researcher/sandbox/artifacts/manager.py) `ArtifactManager` + manifest 捕获 sandbox 生成文件（PDF magic 类型识别），[`store.py`](../../../src/deep_researcher_agent/agents/deep_researcher/sandbox/artifacts/store.py) `ArtifactStore` / `SqlArtifactStore`、[`blob_store.py`](../../../src/deep_researcher_agent/agents/deep_researcher/sandbox/artifacts/blob_store.py) `SqlArtifactBlobStore` / `S3ArtifactBlobStore`；元数据与内容分离，按 `job_id`/`artifact_id` 取回，API 提供 artifact content 路由、事件流捕获；默认惰性且需开启 artifact capture，依赖 extra S3 等。上传后的通用 PDF 文档字节、不可变版本与 eval 数据集并未统一存入 artifact store。 |
| 已有 / 尚未实现 | **已有**：多条数据库用途、SQL/SQLite/Postgres 支持连接管理、NAT job model、运行期 pattern 建表、Postgres checkpoint、上传 PDF 摄取和 RAG 检索、可选 sandbox artifact 的 SQL/S3 bytes 与清理/配额、artifact 事件接口。**尚未有**：统一 schema migration 工具/版本回滚；通用 PDF 文件存储/版本/检索 provenance 与评测条目关联；完整评测结果数据库落库；实验、任务、评测、artifact 的统一 ID 关系表；普通上传 PDF 与 artifact 对象统一管理；不能确认生产 Postgres 当前 schema 是否和 init SQL 一致（未连接）。 |

## 7. 测试体系

- **pytest 配置**：根 `pyproject.toml` `[tool.pytest.ini_options]`：`testpaths = ["tests", "sources/**/tests"]`、`--import-mode=importlib`、`asyncio_mode=auto`、session fixture loop scope、自定义 markers `aws`、`integration`、`opensearch_serverless`；根 `dev` group 含 pytest、pytest-asyncio、pytest-cov、pytest-env。API、MCP、环境有各自声明但根 pytest testpaths 不自动包含它们。
- **测试目录结构**：`tests/deep_researcher_agent/`（按 agent、auth、common、fastapi_extensions、guardrails、jobs、async_api、knowledge 组织），`tests/knowledge_layer_tests/`、`tests/scripts/`、`tests/tokenomics/`、`tests/deploy/`、`tests/frontends/`；`sources/*/tests/`；独立 `mcp/tests/`（含 Postgres job store、checkpoint todos、client session 集成等）；`frontends/deep_researcher_api/tests/` 29 个文件、Conftest、加密/重跑/access 等；UI 的 npm unit tests 另见工作流；benchmark 目录未发现独立 evaluator 单元测试文件。
- **Agent 单元测试**：有 chat/deep/shallow/clarifier/data_science/report_rewriter agent 测试，Deep 的 `test_factory.py`、runtime、resource limits、source routing/batching、chart artifact contract，Chat `test_register_helpers.py`；API jobs/runner、异步路由与 WebSocket 在 API tests。
- **Middleware**：`tests/deep_researcher_agent/agents/deep_researcher/test_custom_middleware.py`、`test_researcher_finalization.py`；另有 guardrails middleware 相关 interface/registration 测试。
- **Relay**：`tests/test_relay_runtime.py` 约二十余个用例，覆盖 DeepAgents 集成、LangChain middleware、模型/工具 fallback、callback 去重、并发 researcher scope 隔离、日志、配置校验、ATOF 脱敏导出、request privacy、错误描述脱敏、两轮 trace/session、取消/超时清理、OTEL protobuf 导出（使用 tmp_path 隔离）。
- **Evaluator**：未发现针对两个自定义 evaluator 的独立测试路径；可确认依赖包有内置 evaluator（并不等同项目测试覆盖）。FreshQA/DeepSearch QA 注册和数据加载逻辑没有在本次通过测试验证。
- **Integration**：marker 标识外部服务；knowledge layer 有 Opensearch/Azure/NRL adapter/集成测试及 `live`/serverless 测试；MCP 有 `test_postgres_job_store.py`、`test_client_session_integration.py`、`test_preclassification_integration.py`；根测试包含 relay tmp 文件集成、API encrypted/sqlite 等。未运行，不能判断需要哪些环境变量或服务是否可用。
- **CI**：[`ci.yml`](../../../.github/workflows/ci.yml) push 分支触发，pre-commit job 做 ruff、format、其余 hooks；test job 起 Postgres 16 service，对 MCP 使用独立 venv + `pytest mcp/tests --cov=... --cov-fail-under=90` 并强制 skipped=0，根 `pytest tests/ sources/` 覆盖率门槛 65%；另有 NRL 独立安装/测试 job、Helm lint、`test-scripts`。另有 `ui.yml` 执行 npm lint/type-check/test:ci/build，`skills-eval.yml` 生成/评测技能。`.pre-commit-config.yaml` 也有 root pytest 65% 与 mcp 90%。注意根 CI pytest 路径未包含 `frontends/deep_researcher_api/tests` 和 `frontends/benchmarks` 测试，需确认是否由其他 lane/手工执行。

## 审计结论清单

### 已有能力清单

1. NAT 1.8.0 + LangGraph + DeepAgents 的路由、浅层、澄清、深层并行研究者、写作、报告追问/改写链路。
2. 明确的 NAT 注册入口、data source registry 按请求筛选、各角色 middleware、SQLite/Postgres checkpoint 和上下文隔离。
3. Relay 0.8.0 scope 树/ATOF JSONL/OTLP、LLM 和 tool 捕获、默认敏感信息脱敏、request privacy、按 job id/submission 与 session 的关联字段。
4. 两个可注册的自定义 benchmark evaluator（JSON/CSV 数据），LLM judge、分项/聚合指标，NAT eval 文件输出。
5. SQLAlchemy Core/原生 SQL 多存储表、NAT `JobInfo`、Postgres 异步 connection pool、日志/加密/权限等 API 支撑、运行期初始化。
6. PDF 上传摄取/检索与多知识后端；可选 sandbox artifact manifest、SQL/S3 blob、事件和清理。
7. pytest/覆盖率/CI/多环境隔离、Relay 和 middleware 的较细单元测试。

### 缺失能力清单

1. 仓库原生统一 `task_id` / `experiment_id` 贯穿 Relay、Eval item、API job 的协议与落库；benchmark ↔ trace ↔ artifact 的自动关联。
2. 可重复、版本化的统一数据库 migration/降级机制；只在 SQL 文件和运行期 `_ensure_`/`create_all` 中维护 schema。
3. PDF RAG 专用自定义 evaluator、PDF QA 金标准/证据字段、检索/引用/per-page 指标及相应测试、配置和结果标准。
4. 通用上传 PDF 到不可变 artifact store 的存储/版本/元数据；目前只有上传→摄取与 sandbox 生成文件捕获两条路径。
5. 统一评测结果持久化/实验管理（NAT eval 只写文件）；评测与线上轨迹没有闭环。
6. 依赖声明与实际 venv 的同步验证（`ragas`/`nemo-fabric`/`data-designer` 及 pydantic 版本差异）；本地没有验证 RAGAS 实际可导入/工作。
7. API tests、benchmarks tests 自动进入根 CI 的证据；自定义 evaluator 的本地测试和完整集成校验路径。

### 潜在版本兼容风险

- 当前 dirty 根 `uv.lock` 解析 Pydantic **2.14.4**，`.venv` 仍 2.13.4，HEAD lock 为 2.13.4；在遵守禁止安装约束下只能报告不一致，不能声称运行时与声明匹配。
- 三份主要解析：根 workspace、MCP（cryptography 50 vs 根 46；MCP 独立依赖）、NRL 环境（Python 3.12，deepagents 0.7.8、langchain-core 1.6.0、SQLAlchemy 2.1.0b3、Pydantic 2.14.0b1），不可把一份 lock 当成所有运行模式。
- 根 `[tool.uv] prerelease = "allow"` 与新 `nemo-fabric>=0.9.0a20261221` 预发布、`ragas>=0.4.4` 依赖可能与现有 NAT/LangChain/Pydantic 解析产生变化；未安装实际验证。
- NAT core/eval/profiler/redis/security 精确钉 1.8.0、nemo-relay 0.8.x、deepagents 0.7.x、API langchain-core `<2`；升级必须一起验证 Relay 集成、LangChain middleware、eval API、artifact 与 checkpoint schema。
- CI 固定 uv 0.11.26，本地 0.14.0；lock 解析、workspace 行为和预发布处理一致性未在本审计实测。
- Postgres asyncpg/psycopg 两种驱动并存（数据库 URL 在 store/API/checkpoint 分别规范化）；NAT job、artifact、checkpoint 和 MCP 迁移不是同一个 schema 版本源，部署初始 SQL 与运行期自举存在漂移风险。
- DeepAgents/LangGraph/NAT 的 middleware 和 checkpointer 接口是关键耦合点；自定义 middleware 与 Relay 通过适配层注入，升级可能影响调用接口或捕获边界。未联网/实跑验证任何兼容性。

### Phase 0 可以直接复用的代码

- `src/deep_researcher_agent/relay/{config,runtime,bootstrap,privacy,logging}.py`：Relay 配置、scope、LLM/tool 捕获、脱敏、导出；`tests/test_relay_runtime.py` 的隔离 tmp 测试模式。
- `src/deep_researcher_agent/common/__init__.py` 的 `get_checkpointer`；`agents/chat_researcher/{agent,register}.py` 与 `agents/deep_researcher/{agent,factory,register,models/state}.py` 的创建/状态/工具装配骨架。
- `frontends/benchmarks/{freshqa,deepsearch_qa}` 的 `@register_evaluator`、config、`EvalInput/EvalOutput` 使用范例及 NAT eval YAML 格式；NAT `EvaluatorBaseConfig` / schema 作为基类。
- `knowledge_layer` 的 PDF 上传验证与摄取/检索接口、`SummaryStore`、`EventStore` 的 URL/lifecycle 模式；artifact `Manifest`/`ArtifactManager`/`SqlArtifactStore`/`SqlArtifactBlobStore` 的 bytes/元数据抽象和 API 路由模式（均按权限和运行模式评估后再复用）。
- `jobs/runner.py` 的 async job metadata（`deep-researcher.job.id`、submission/session metadata）与 `auth/request_trace.py` 的请求 trace tag 注入方式；根 pytest fixtures/config、workspace/NAT plugin entry point 约定。

### Phase 0 必须新增的代码

- 独立的 PDF RAG evaluator 包/注册（config、`evaluate/evaluate_item`、检索与引用指标、PDF/页码/证据金标准适配、错误处理）及 NAT eval YAML、示例数据集格式和单测；若采用 RAGAS，新增可选依赖门控/缺依赖安全降级，不能要求当前未同步的 dirty 依赖直接可运行。
- Task/Experiment/Run 标识的最小关联契约：向 eval 或 API 请求注入 experiment_id/task_id，并写入 Relay root scope metadata、job/eval 记录（新增字段/表或明确的 artifact 旁路），不改动已有 job id 的兼容语义；涵盖 trace、结果文件的追溯。
- 若目标包含可靠生产持久化：补齐版本化 migration 工具/策略及 schema 校验测试、评测结果持久化与实验管理；统一或显式记录 checkpoint/artifact/summary/event 表 schema 来源。
- 通用上传 PDF 的 artifact 存储/版本管理与评估数据关联（按目标和权限最小实现）；明确的依赖同步验证/CI 覆盖补充（不得把当前版本差异归因于修改前代码）。
- Phase 0 新能力的单测、NAT eval 集成测试、trace 关联测试、Postgres/SQLite 兼容测试，纳入正确 CI lane。

### 尚不能确定、需要进一步检查的问题

1. 当前 dirty `pyproject.toml`/`uv.lock` 是否获准作为目标基线、新增三包是否为最终依赖；为什么不与 `.venv` 同步。需要项目负责人确认依赖变更策略。
2. RAGAS 0.4.4 在此 NAT/LangChain/LangGraph/Pydantic 组合中是否实际可运行，以及其 evaluator 与 NAT Eval schema/LLM judge 的适配方式；本审计禁止安装。
3. PDF RAG 的期望范围：做题回答质量、证据召回/精确率、页码引用、端到端生成质量还是知识库上传→检索→回答闭环？对应金标准、评分和数据集 permission 尚未定义。
4. Eval 的 task 到线上 trace/artifact 的主键语义：采用 eval workflow，还是 API async job 作评测执行器？需要统一 Task/Experiment ID 设计，不能猜测。
5. 生产数据库现网 schema/migration 状态、SQLite 是否只限开发、S3/artifact 捕获是否开启及保留策略。
6. 是否要求所有 benchmark/API 测试进入根 CI，或另有外部 CI；覆盖率未运行，真实失败/跳过和外部服务需求未知。
7. 未实际验证数据库连接、LLM/搜索凭据、网络和任何 `.env`；未运行测试，故不能把导入 OK 当作功能兼容证明。审计报告新增后工作区只应比初始多该未跟踪文件；初始已有两文件差异未由本审计造成。

## 审计后 Git 状态与交付

- **Git diff**：`git diff --stat`（审计前基线）为 `pyproject.toml | 3 +`、`uv.lock | 1923 +++++++++++++++++++++++++++++++++++-------------------`；`pyproject.toml` 增量仅为在 dependencies 增加 `data-designer>=1.2.0`、`nemo-fabric>=0.9.0a20261221`、`ragas>=0.4.4`；`uv.lock` 产生 1270 insertions / 653 deletions。这些修改在审计开始前已存在。审计未修改跟踪文件、未运行任何生成命令；报告是唯一新增文件（未跟踪），因此标准 `git diff` 不会列出它。
- **修改文件清单**：审计前已有修改 `pyproject.toml`、`uv.lock`；本次新增并保存 `docs/evolution/phase0/P0-01-audit.md`；无源码修改。
- **审计报告路径**：`docs/evolution/phase0/P0-01-audit.md`。
