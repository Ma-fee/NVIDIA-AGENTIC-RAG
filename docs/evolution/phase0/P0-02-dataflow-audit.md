# P0-02：Deep Researcher Agent 执行链路与数据流审计

基线：`develop` / `951a1a1114e9818073ddbe2a5fdbfa824751f4d3`，以当前工作区为准；延续 [P0-01](P0-01-audit.md)。静态检查仓库和项目 `.venv` 已安装的 NAT 1.8.0、Relay 0.8.0、DeepAgents 0.7.7 的接口/源码；未运行 Agent、评测、数据库、外部服务或迁移，未读取运行时凭据，未修改源码或依赖。以下设计是建议，不是已实现能力。

**证据路径约定：** `A/` = `src/deep_researcher_agent/agents/`；`R/` = `src/deep_researcher_agent/relay/`；`API/` = `frontends/deep_researcher_api/src/deep_researcher_api/`；`B/` = `frontends/benchmarks/`；`SP/` = `.venv/lib/python3.13/site-packages/`（本机已安装代码，非本仓库跟踪源码）。行号引用对应本次本地快照。

## A. Agent 执行链路

### 表 1：Agent 执行入口

| 文件及范围 | 类 / 函数 | 输入 | 输出 / 下一跳 |
|---|---|---|---|
| `A/deep_researcher/register.py:192–317` | `DeepResearchAgentConfig` / `deep_research_agent` / `_run` | NAT config + `Builder`；调用时 `DeepResearchAgentState` | NAT `FunctionInfo.from_fn(_run)`；选择有效 tool 后 `active_agent.run(state)` |
| `A/deep_researcher/agent.py:74–220,270–338,342–439` | `DeepResearcherAgent.__init__`, `_build_orchestrator_agent`, `run` | 角色化 `LLMProvider`、工具、runtime 选项；运行时 `DeepResearchAgentState` | 构造 graph、调用 orchestrator，再返回 `DeepResearchAgentState.model_validate(result)` |
| `A/deep_researcher/factory.py:377–415,418–555,558–693` | `build_researcher_runnable`, `_subagent_spec`, `build_deep_research_subagents`, `build_deep_research_graph` | role 模型、工具、提示词、状态、middleware、runtime/backend、预算/报告 tracker | graph 的应用层标注为 `Any`；返回 `agent.with_config({"recursion_limit": 2000})`（绑定了配置的 runnable，不是研究结果） |
| `A/deep_researcher/register.py:323–354` | `DeepResearchWorkflowConfig` / `deep_research_workflow` / `_run` | NAT config + `Builder`；调用时 `query: str` | `DeepResearchAgentState` → 已注册 `deep_research_agent.ainvoke` → 取最后消息 → `ChatResponse`；空来源走公开回应 |
| `A/chat_researcher/register.py:335–366,674–695,696–869` | `ChatDeepResearcherConfig` / `chat_deepresearcher_agent` / `_run`, `_run_impl` | config + `Builder`；调用时 `query: object`，NAT conversation context | checkpoint saver 与 NAT 函数注入 `ChatResearcherAgent`；`run_workflow` 包住 `_run_impl`，返回 `ChatResearcherResponse` |
| `A/chat_researcher/agent.py:115–179,179–559,564–728` | `ChatResearcherAgent.__init__`, `_build_graph`, `run` | 注入的调用函数/可选 job submitter/checkpointer；运行时 state 或 dict、`thread_id` | `StateGraph(ChatResearcherState)` → `graph.compile(checkpointer=...)` → `_graph.ainvoke`；`run` 原样返回 graph 结果，虽标注 `ChatResearcherState`，其 `_invoke_graph` 标注 dict，未在此强制重新验证 |
| `API/jobs/runner.py:618–636,929–981,1219–1348,1351–1451,1498–1523` | `run_agent_job`, `_create_agent_instance`, `_run_agent`, `_extract_result` | 调度参数、job ID、输入、配置与权限上下文 | worker 直接构造 agent 并执行；从结果提取最终报告后独立持久化，不等同于调用 Deep NAT 注册闭包 |

**Deep 装配与委派。** `deep_research_agent` 在 `register.py:193–257` 解析 skills/sandbox、从 Builder 获取或从 registry 继承工具、排除工具、构造按 role 分配的 provider 和默认 agent；`_run:259–315` 做请求级工具过滤，有 sandbox 或过滤改变工具集时构造请求自身的 agent，并在 `finally` finalize。默认实例构造时也生成 fallback `job_id`（`agent.py:122–138`）；所以该字段不保证每次调用都新建。`DeepResearcherAgent.run:270–334` 校验来源及输入预算、准备共享文件、建 per-run ledger/tracker，并在超时保护下用 `run_agent` 与 DeepAgents callback 调 `ainvoke(state, config={"callbacks": ...})`。

`build_deep_research_graph:558–693` 装配角色提示词、可见性限制、权限、backend、`InMemoryStore` 和 Relay middleware；`create_deep_agent` 的本地实现最终调用 `create_agent`（`SP/deepagents/graph.py:268–310,922–940`）。source-router（可选）、planner、writer 通过 `subagents=` 注册为 DeepAgents task 子代理；不是 LangGraph 源码中固定逐步调用它们。researcher 单独用 `create_agent(... response_format=ResearchNotes)`，由 orchestrator 的 `run_research_batch` 工具启动。`A/deep_researcher/tools/research.py:95–163,214–248,252–362` 从 `ToolRuntime` 取 parent state/config，传 messages/共享 files、保留 callbacks 但移除 `run_id` 和 `configurable`，并发运行后校验 `structured_response` 并写 `/shared/` 研究笔记。writer 提交最终 Markdown；`agent.py:222–238,342–439` 以 commit tracker 为准，缺报告/来源可失败，随后验证引用、清理报告、可选收集 artifacts、替换最后消息。**内层 Relay Agent scope 只包 graph 调用**，因此 graph 成功不代表最终报告/作业成功；完整 Run 应以外层执行与结果持久化状态为准。

**Chat 状态流。** `A/chat_researcher/agent.py:179–559,564–655` 节点接收 `ChatResearcherState`，返回局部更新，`messages` 由 `add_messages` 合并；`last_report_markdown` 有保留旧值的 reducer（`A/chat_researcher/models/state.py:35–94`）。intent 决定结束/clarifier/shallow/report ask/edit/hybrid；浅层升级经 clarifier，deep 节点可转异步 job 或调用 Deep 函数；graph 用 `configurable.thread_id` 读写 checkpoint。`A/chat_researcher/register.py:106–133,751–869` 提取请求数据和文档、定位跟进报告，创建 turn state、运行 graph，再把最终消息和 outcome 渲染为 API response。

**Context、请求 ID 和 metadata。**

- NAT 正常执行：`SP/nat/runtime/session.py:135–173,226–227,478–504,632–677,707–725` 的 `Session` / `SessionManager` 绑定请求会话字段及 metadata，`SP/nat/builder/workflow.py:100–116` 建 `Runner`；`SP/nat/runtime/runner.py:84–85,118–137,174–255,268–352` 构造 `Context`、绑定事件流/活动函数，运行时沿用或生成 workflow run/trace ID，结束恢复。`SP/nat/builder/context.py:67–139,168–238,420–462` 用 `ContextVar` 保存、`Context.get()` 读取；不是由 Chat 或 Deep State 创建。自定义 async job REST 路由并不保证存在这个上下文（`API/jobs/submit.py:109–125,163–165`）；worker 自己在 `runner.py:795–895` 重建相关 Context。
- LangGraph Runtime 是另一层：Chat 仅传 `RunnableConfig.configurable.thread_id`，Deep 明确传 callbacks 并把业务 backend 放在图构造参数中，worker 在 `ToolRuntime` 注入点取运行状态；未见 Chat/Deep 公共 `run` 接口接受任意 `metadata` 或显式向 graph 传自定义 `context=`。Chat 读取 NAT `Context.metadata` 用于已知字段，如数据库范围，不意味着任意输入都会传至 Relay。`run_workflow(metadata=...)` 是当前已存在的 Relay 注入接口。
- `ChatResearcherState.catalog_request_id` 是可选 catalog 响应关联字段，由 `A/chat_researcher/nodes/context_aware_intent_router.py:335–344` 写入，`ChatResearcherAgent.run:669–692` 每轮重置；`active_report_job_id` 指报告，Deep state（`A/deep_researcher/models/state.py:39–69`）无通用 request ID。NAT `user_message_id` 在 context，不是统一 Run ID。**存在 NAT execution ID，但不存在跨 Chat/Deep、Dask、Relay、Evaluator 的统一 execution ID。**

## B. Relay 数据流

入口 `R/bootstrap.py:36–52` 的 `ensure_started` 将 `RelayConfig.to_plugin_config` 序列化，进程级 asyncio 锁下去重、验证及初始化 plugin，并注册 privacy 和 logging subscriber；配置相同不重复初始化。`R/config.py:35–76,78–110,121–185` 配置 ATOF 文件 sink、可选 OTLP、内建 PII redaction 和 pricing。`R/runtime.py:103–117` 装 DeepAgents/LangChain middleware；`:119–215` 的 `ainvoke_with_relay` 使用 `NemoRelayMiddleware.awrap_model_call`；`:217–260` 的 `awrap_tool_call_with_relay`、`ainvoke_tool_with_relay` 包装工具。middleware 尚未开始执行调用时捕获失败可回退，调用已经开始后不会自动重试业务调用。

### 表 3：Relay Metadata 传递链

| 环节 | 具体路径与当前行为 | 对 Evolution ID 的含义 |
|---|---|---|
| Root / workflow | `R/runtime.py:334–350,371–405` 的 `run_workflow` → `workflow_scope`，本次任务最外层通过独立 asyncio task 和 scope stack 执行。`:263–318` 的 `_semantic_scope` 构建 `scope_metadata`，先写 component/name/framework，再 `update(metadata or {})`，最后写 session_id；`nemo_relay.scope.push` 创建 scope。 | 已有公共参数 `metadata` 可在根写 `evolution.task_id/run_id/experiment_id/dataset_id`，无需将这些字段放进业务消息；禁止调用方覆盖内置键，允许值类型/长度需限制。 |
| 子 scope | `R/runtime.py:321–332,353–368` 的 `agent_scope` / `run_agent` 仅接 `session_id,input_value`，未接任意 metadata；`A/deep_researcher/tools/research.py:117–160,214–242` 在 forked Relay context 内建并行 researcher scope。 | **只有父子关系传播有本地证据，不保证 root metadata 自动复制到每个子 event。** 应按 `parent_uuid` 向上关联，而不是假定每个子 scope 的 metadata 均有 Evolution ID。 |
| Event | `SP/nemo_relay/_native.pyi:340–380,777–853,856–910` 的 `ScopeHandle.uuid`、`ScopeEvent`、`MarkEvent` 含 `uuid`、`parent_uuid`、metadata、data、timestamp；`R/runtime.py:285–315` 保存 handle 到内部 `_AgentScopeLifecycle`，但 `run_workflow` 返回的是业务结果而非 handle。 | 可在应用内 `workflow_scope` 的 context manager 取 `lifecycle.handle.uuid`（push 可失败时为 None），或订阅 root start event；不要把 Relay uuid 与 NAT workflow_run_id 当同一 ID。 |
| Subscriber / ATOF | `R/logging.py:156–183` 用 `nemo_relay.subscribers.register` 收 event；`SP/nemo_relay/subscribers.py:141–187` 也是公共订阅接口；`R/config.py:129–164` 设置 ATOF sink。`src/deep_researcher_agent/tokenomics/atof_adapter.py:91–105,124–138,271–320` 读取 JSONL 并沿 parent 链求 root。 | 可独立消费经脱敏后的 event 或读取 ATOF；以 root uuid 建树，再把 root metadata 中的 run_id 关联 run。start/end 配对、乱序、并发、丢失、root 未记录和导出中断必须处理。 |

`R/runtime.py:263–318` 对 root metadata 的投影和状态敏感字段脱敏；`R/privacy.py:34–112` 注册 event、LLM 和 tool sanitizer。trace 中依然可能有业务内容：默认 `enable_full_payloads=True`（`R/config.py:70–74`），不能把已脱敏视为完全无敏感信息。

**并发与完整性：** 应用层 `_run_at_request_boundary` 用 `ContextVar` 判断是否嵌套，顶层新 task 新 stack；researcher 用 `nemo_relay.fork_asyncio_context()` 分支，`tests/test_relay_runtime.py:439–501,653–793` 针对并发树和 session 做验证；没有证据说明新加可变 metadata 会自动隔离，推荐不可变副本与显式 reset；Dask 跨进程要显式序列化 metadata，不能依赖 ContextVar。`ensure_started` 的配置是进程级，也不能当 request-local。ATOF 默认 append，可能包含多次运行；root ID + parent 链可关联已成功导出的单次 trace，但无法保证进程崩溃、采集失败、截断或未 flush 时完整（`R/runtime.py:288–315,395–405` 采集失败允许业务继续）。异步 job 是独立 root，不会自动成为提交请求 root 的 child；需要显式关联。

**最小注入建议：** async job 在 `API/jobs/runner.py:969–980` 已有 `run_relay_workflow(metadata=...)` 字典，传入已授权/校验的结构化 Evolution IDs；经 `API/jobs/submit.py:109–125,280–302,414–437` 的可序列化相关对象跨 Dask。Chat 在 `A/chat_researcher/register.py:853–867` 的现有 `run_workflow` 增加相同根 metadata；Eval 的 `deep_research_workflow._run`（`A/deep_researcher/register.py:337–354`）目前没有 `run_workflow` root，需在 Eval adapter 的每条执行边界包一次，并保证 item IDs 真的传入该边界，不能只修改 evaluator。均为设计建议，不要求修改底层 Relay 插件，也不要输出敏感业务正文。

## C. Evaluation 数据流

### 表 4：Evaluation 数据传递链

| 环节 | 代码和行为 | 关联及限制 |
|---|---|---|
| Dataset 配置 | `B/freshqa/configs/config_full_workflow.yml:112–131` JSON question/expected_output，`B/deepsearch_qa/configs/config_deepsearch_qa.yml:62–80` CSV problem/answer；`SP/nat/data_models/dataset_handler.py:58–86` 的 `EvalDatasetBaseConfig.id_key` 默认 `id`。 | `dataset_id` 和稳定 `task_id` 需以额外列或独立 manifest 给出，当前配置未定义 Evolution ID。 |
| Dataset → EvalInputItem | `SP/nat/plugins/eval/dataset_handler/dataset_handler.py:88–116,118–127,190–238` 的 `DatasetHandler` 将 row 的 id_key 赋给 `EvalInputItem.id`；未提供时 `row.get(..., "")`，**不会在此生成 UUID**；若列存在先去重；`reps>1` 会把 ID 加 `_repN`，调整数据大小也可能产生副本。原 row 作为 `full_dataset_entry=row.to_dict()`。 | dataset_id/task_id/run_id 可以作为原始列被 evaluator 读取，但静态 dataset 中 run_id 不能自然代表每次新执行；必须在 per-item 执行前创建或赋值并贯穿实际调用，另保留原 ID 和 rep/attempt。 |
| Workflow | `SP/nat/plugins/eval/runtime/evaluate.py:199–305` `EvaluationRun.run_workflow_local` 的 `run_one(item)` 调 `session.run(item.input_obj)`；回填 `item.output_obj` 和 NAT `item.trajectory`。并发通过 `asyncio.gather`（`:307–324`）。 | 默认只把 `input_obj` 交给 workflow，`full_dataset_entry` 不自动传播；Evaluator 事后知道 item 不等于在执行前能把 item.id 注入 Relay。`trajectory` 是 NAT IntermediateStep，**不是 Relay ATOF event**。 |
| evaluator 注册和构建 | `B/freshqa/src/evaluator.py:465–470,541–555,804–829`：`FreshQAConfig`、`FreshQAEvaluator`、`register_freshqa_evaluator`；`B/deepsearch_qa/src/register.py:488–514,720–735`：`DeepSearchQAEvaluatorConfig`、`DeepSearchQAEvaluator`、`register_deepsearchqa_evaluator`。`@register_evaluator` 构造 `EvaluatorInfo(evaluate_fn=evaluator.evaluate)`；`SP/nat/plugins/eval/runtime/builder.py:64–94,189–218` 依据 config 创建。 | 两者各用 `builder.get_llm` 获取 judge；FreshQA 若传 CSV，会在 evaluator 构造期转换文件（故本审计不执行）。 |
| EvalInput → EvalOutput | `SP/nat/data_models/evaluator.py:44–72` 定义 `id,input_obj,expected_output_obj,output_obj,expected_trajectory,trajectory,full_dataset_entry`；`SP/nat/plugins/eval/data_models/evaluator_io.py:26–43` 定义每项 `id,score,reasoning,error` 及汇总 `average_score,eval_output_items`。本地 `FreshQAEvaluator.evaluate/evaluate_item` 在 `B/freshqa/src/evaluator.py:666–802`；`DeepSearchQAEvaluator` 在 `B/deepsearch_qa/src/register.py:586–718`。NAT `SP/nat/plugins/eval/runtime/evaluate.py:575–626` 调 `EvaluatorInfo.evaluate_fn(self.eval_input)`。 | 额外字段不会自动复制到 `EvalOutputItem`；需 adapter 明确携带或持久化映射。两套现有 evaluator 返回的是原 item id，部分异常转为 0 分并把错误放 reasoning，要区分错误和真实零分。 |
| 文件输出 | `SP/nat/plugins/eval/cli/evaluate.py:234–239` 注册 `FileEvalCallback`；`SP/nat/plugins/eval/exporters/file_eval_callback.py:38–68,70–178` 在 `on_eval_complete` 输出 `workflow_output.json`、各 `<evaluator>_output.json`、`config_original.yml`、`config_effective.yml`、`config_metadata.json`，ATIF 输出取决于配置。`SP/nat/plugins/eval/runtime/evaluate.py:682–710` 装 `EvalResult`。 | 固定文件名 `open(...,"w")`，同目录再次运行可覆盖，不能单凭现有 output_dir 安全做版本比较；`config_metadata` 包含运行时间和 override 等，但不是可靠的版本化对象或 secret-safe 快照，输出前需审查。 |

**是否需要 Evaluation Adapter？** NAT 已支持自定义 evaluator，因此为了“算 PDF RAG 指标”不必修改/替代 NAT；但若要实现这次要求的跨项 ID、多个 evaluator 结果与单次执行关联、完整持久化/重试语义，建议独立小型 adapter 包装 `EvaluatorInfo.evaluate_fn(EvalInput) -> Awaitable[EvalOutput]`，按 `item.id + run_id` 建映射和记录结果。**单靠该 adapter 不足以连接 Relay**：需在 `run_one(item)` 之前或用支持结构化输入的自定义 NAT workflow/执行适配层把独立 run_id、item ID带入每次 workflow，再由 Relay root subscriber 记录 uuid；不得假设 `ContextVar` 能穿越 Dask 或根据用户问题字符串匹配。

## D. API Job 数据流

`POST /v1/jobs/async/submit` 的 `API/routes/jobs.py:884–1064` `submit_job` 完成 agent 配置、principal、资源/数据源等校验，然后调用 `submit_authorized_job`（它在 `:703` 实为 `jobs.submit.submit_agent_job`）；请求的 `job_id` 可选、header `conversation-id` 显式传递。`API/jobs/submit.py:128–302` 从 NAT `JobStore.ensure_job_id` 获取 ID；`SP/nat/front_ends/fastapi/async_jobs/job_store.py:204–219` 对 None 生成 UUID4，有值原样返回。`submit.py:280–350,414–469` 创建 admission/access reservation，再将 ID、correlation 和 job_args 交给 NAT `JobStore.submit_job`。`SP/.../job_store.py:221–303` 先写 `job_info` 再送 Dask（Dask key 为 job-id 派生值），不是跨 DB/Dask 原子事务。

worker `API/jobs/runner.py:618–835` 检查 fencing、状态并加载配置、设置 context；`:850–895` 将 `workflow_run_id=job_id`、创建独立 `workflow_trace_id=uuid.uuid4().int`，手动构造 NAT `Context` / exporter；`:900–980` 创建 `EventStore` + `AgentEventCallback`，在 Relay workflow root metadata 带 `deep-researcher.job.id` 等字段，调用 `_run_agent`；`:994–1038` 提取报告、按状态条件写最终结果；`:1040–1138` 处理失败/取消、flush、teardown。最终状态和报告见 `API/routes/jobs.py:1167–1184,1365–1406`，事件通过 `:1189–1215` SSE 读取。

### 表 2：ID 生命周期

| ID | 产生 | 传递 | 持久化 / 限制 |
|---|---|---|---|
| `job_id` | `API/jobs/submit.py:280` 调 NAT `JobStore.ensure_job_id`（`SP/nat/front_ends/fastapi/async_jobs/job_store.py:204–219`）：调用方提供或 UUID4 | 入 reservation、Dask 参数、`run_agent_job`、`EventStore`、Relay root metadata | `job_info.job_id`、`job_access.job_id`、`deep_research_admission.job_id`、`job_events.job_id` 及可选 artifacts；job 可能到期清理，非永久实验 ID。 |
| `thread_id` | `A/chat_researcher/register.py:853–860`：正常复用 `Context.conversation_id`，缺省或 CLI `--input` 新 UUID4 | `:862–866,824–834` 传给 `ChatResearcherAgent.run`，`A/chat_researcher/agent.py:657–705` 成为 `configurable.thread_id` | LangGraph checkpoint saver 对应 thread；同一 conversation 可跨多 turn 共用，不是一次 run；Dask deep job 自身不等于 Chat thread。 |
| `workflow_run_id` | NAT `Runner` 读取现有或创建（`SP/nat/runtime/runner.py:174–190,268–281`）；本项目 worker 明确 `context_state.workflow_run_id.set(job_id)`（`API/jobs/runner.py:859–864`） | NAT Context/IntermediateStep metadata；Deep 注册函数有时从 `Context.get().workflow_run_id` 得 sandbox job id（`A/deep_researcher/register.py:267–285`） | 对 API async job **值等于 job_id**；NAT 常规 run 不是该保证。telemetry 可导出；job 表没有独立 workflow_run_id 列。 |
| Relay `uuid` | Relay native 在 scope push 创建；`SP/nemo_relay/_native.pyi:340–380,777–810` | `parent_uuid` 嵌套；scope handle / subscriber event | 开启时写 ATOF/OTLP；不是 `job_events.id`，不同于 NAT trace ID；应用没有现成稳定 job→root_uuid 数据库列。 |
| `submission_trace_id` | `API/jobs/submit.py:109–125` 从当前 NAT `ContextState.workflow_trace_id` 转 32 位十六进制；无 trace 时 None | `JobTraceCorrelation` → Dask `run_agent_job` → NAT trace metadata / Relay root `deep-researcher.submission.trace_id` | 若 telemetry 导出可在其中看到；不是 job 自身新 trace，也不是认证凭据；REST 自定义路由可能没有活跃 NAT context，不能假定总存在；未见 job_info 专用列。 |

`conversation_id` 可用于提交的 session 关联（`API/jobs/submit.py:299–302`、`runner.py:803`），Chat 路径才将其作为 checkpoint thread；不能把 job ID 一概当 conversation/thread。LangChain callback 还有不同的 per-chain `run_id/parent_run_id`（`API/jobs/callbacks.py:211–223,256–258,580–620`），与未来 Evolution run_id 不同；data-science 还有本地 analysis run_id（`A/data_science/utils/analysis_runtime.py:20–28,60–69`），也不通用。

**Job Event vs Relay Event。** `API/jobs/callbacks.py:96–110,211–261,580–620,650–715` LangChain callback 产生 UI/job 事件，`EventStore.store` 在 `job_events` 使用自增整数 `id`；Relay `ScopeEvent` 有 UUID/parent_uuid，由另一个 subscriber/ATOF/OTLP 通道记录。二者可经 job_id 关联但目前没有 event 级一一映射，不能以时间或 ID 名称断言同一事件。可在不破坏现有 REST 响应的前提下，优先以独立的 `evolution_runs.job_id` 关联及向现有 Relay metadata 加命名空间字段实现；跨 worker 还需显式传递。新增可选请求字段仍需 schema、安全校验和兼容测试，不能绕过现有 owner/admission/auth/加密。

## E. 数据持久化

### 表 5：现有存储复用矩阵

| 存储 / 路径 | 可复用 | 不应复用 / 新建原因 | 事务、幂等与边界 |
|---|---|---|---|
| NAT `job_info`；`SP/nat/front_ends/fastapi/async_jobs/job_store.py:85–135,190–202,221–303` | 作为 async job 状态、已有报告输出、expiry 的**只读关联目标**；以 job_id 关联 Run | 不把每个评测 sample 或跨多次运行的 Task/Experiment 塞进 JobInfo；其生命周期和 job cleanup 相同 | job row 写入使用 SQLAlchemy session transaction；`job_id` PK 冲突失败（`API/jobs/submit.py:454–464`），不是重复提交返回原结果。创建 DB row 与 Dask enqueue 非单事务。 |
| `job_access` / `deep_research_admission`；`API/jobs/access.py:118–172,370–395,455–511`；`API/jobs/admission.py:254–331,362–456` | 保留已有 owner、配额、reservation 和 fencing；读取时必须通过现有授权 | 不将其当实验归属或直接存新实体，不绕过 auth | access/admission 各自 commit，lease token + 条件更新防串单；失败/取消补偿，非总体原子。 |
| `job_events`；`API/jobs/event_store.py:325–395,397–522,585–648` | 通过 `job_id` 复用已有 UI 事件读取、SSE、持久化和排序 cursor | **不重复写入**等价 job UI 事件；不将其当 Relay event 或完整 trajectory；扩展关联单独存 ID/指针 | `store` 一事件一 commit；`store_batch` 单批 transaction/notify；表 id 自增，无 event 唯一键证据，重投可能重复；失败是否抛错取决于 `_fail_closed`。 |
| `summaries`；`src/deep_researcher_agent/knowledge/summary_store.py:165–230,236–271` | 保留以 `(collection, filename)` 查询/更新摘要 | 不作 dataset/task/实验版本仓库；摘要不是原始 PDF 和评测证据 | `register` 可 `ON CONFLICT` 更新/忽略并 commit；文件同名的身份语义需与实际后端核对。 |
| `artifacts` + SQL / S3 blob；`A/deep_researcher/sandbox/artifacts/store.py:151–194,198–278,304–317`、`blob_store.py:19–82,86–160` | 复用已生成 artifact 的 `artifact_id`、`job_id`、内容读取机制；版本/URI 有权限校验 | 不把所有上传 PDF/实验数据直接混同于 sandbox artifacts；不重复存完整文件内容、不得绕过 job-owner 校验 | `put` 先按 `(job_id,sha256)` 查询去重、再写入；该索引非唯一，不能保证并发幂等；S3 blob 与 SQL metadata 非同一个 ACID 事务。 |
| LangGraph `checkpoints/checkpoint_blobs/checkpoint_writes/checkpoint_migrations`；`src/deep_researcher_agent/common/__init__.py:135–171`，`deploy/compose/init-db.sql:128–164` | 仅供 checkpoint 恢复/按 thread 查询 | 不把 checkpoint 当标准化评测历史，也不要自行写这些表 | saver 有自身 setup/migration 和事务语义；不等同演进业务表的 migration 或跨存储原子性。 |
| Relay ATOF / OTLP；`R/config.py:35–76,129–164` | 保存经脱敏的轨迹正文，Evolution 数据只引用 root UUID、文件或 endpoint 的安全定位信息 | 不把整条 trace 复制到多张业务表；不能依赖 JSONL 一定完整 | ATOF 文件追加不与数据库/OTLP 事务原子；先记录状态、允许延迟关联并补偿。 |
| NAT Eval 文件；`SP/nat/plugins/eval/exporters/file_eval_callback.py:50–68,151–178` | 可保留原始 JSON/配置文件供审计；按单次 run 使用独立 output_dir | 非仅文件存储：job 状态/摘要/artifact/checkpoint 已可存库；但当前 NAT eval 结果和 Relay ATOF 默认是文件，不自动存 Evolution DB | 固定文件名写入会覆盖；确保输出目录独立、权限与脱敏、结束标记和故障恢复。 |
| Evolution tables（建议，当前不存在） | 引用上面的 job_id、Relay root UUID、外部不可变 dataset/eval 文件 URI | 需要独立表保存 Experiment / Dataset 版本 / Task / Run / Evaluation 的关系及版本快照 | PostgreSQL 使用 PK、明确唯一约束、事务写状态与业务关系；小型 schema，外键/保留期设计不能让已有 job cleanup 失败。 |

**统一 migration：** 当前受版本追踪的数据库初始化是 `deploy/compose/init-db.sql`、Helm 的同类脚本和 `mcp/deploy/init-mcp-db.sql`；应用另有 `create_all` / `ALTER`、MCP 自管版本与 LangGraph checkpoint migration（见 P0-01）。没有证据表明存在一套跨这些存储的统一版本化 schema migration。任何新表在后续实施前需独立制定迁移和回滚策略，不在本审计执行。

## F. 版本和可复现性

| 信息 | 当前情况 | Phase 0 建议 |
|---|---|---|
| Agent Git Commit | **可直接从本地 Git 获取**，当前 commit 在本报告基线；runtime/deploy 不保证有 `.git`，dirty tree 也无法由 commit 表示（`git status` 有已有改动） | 增加 release/build commit、dirty 标志或不可变镜像 digest 字段；缺值标 unknown，勿假装完整复现。 |
| Agent Configuration Hash | **未见统一 run 级 hash**。`SP/nat/plugins/eval/exporters/file_eval_callback.py:70–148` 可写原配置与 effective config，但不等于哈希/安全快照 | 新增白名单化规范序列化与 hash、算法和版本；环境变量/secret 先过滤，不能把原始凭证或可猜 secret 的直接 hash 存库。 |
| Prompt Version | **可直接取得文件，不自动记录版本**。`A/deep_researcher/agent.py:185–193` `DeepResearcherAgent._load_prompts` → `src/deep_researcher_agent/common/prompt_utils.py:37–55` `load_prompt`，模板位于 `A/deep_researcher/prompts/` | 记录模板版本/构建时安全内容 hash，分别记录角色，不记录包含用户信息的渲染结果；处理运行时模板更改。 |
| Model Identifier | **部分已有/可直接获取**：角色与模型配置在 `configs/config_cli_default.yml:14–66,118–153` 和 `A/deep_researcher/register.py:222–242`；`R/runtime.py:135–155` 检测 model/model_name/model_id/deployment_name，Relay 也可含请求/响应模型 | 保存各角色实际模型标识与 provider/config；别把配置别名误认为提供商版本、部署不可变 revision；缺失为 unknown。 |
| Embedding Model | **可从部分配置或运行时获取**：`sources/knowledge_layer/src/llamaindex/adapter.py:540–548,1640–1647`、`sources/knowledge_layer/src/nemo_retriever/_local_client.py:390–395,440–445`；不同后端管理不同 | 记录 backend、模型 ID/revision 和 embedding index 版本；外部服务内部版本本仓库不能保证知道。 |
| Reranker Model | **部分启用方式可见但模型名不一定可得**：`sources/knowledge_layer/src/foundational_rag/adapter.py:308–339` 发出 enable_reranker、reranker_top_k；服务端选择的模型可能不可见 | 记录可观测的服务配置或明示 unknown，不推测外部 RAG 内部模型版本。 |
| Retrieval Configuration | **可从配置获得部分**：`sources/knowledge_layer/src/register.py:100–128,220–270,363–475,605–635` 定义 backend/top_k/部分 chunk 和 embedding 参数，运行时会映射 backend config | 保存脱敏后的有效 backend、top_k、index/collection scope、过滤规则和模型配置 snapshot/hash；远端 RAG/index 实际版本需额外获取。 |
| Tool Set Version | `A/deep_researcher/register.py:193–210,259–270` 解析并按数据源过滤 tools；`src/deep_researcher_agent/common/data_source_registry.py:148–155,193–225,233–253` 管映射 | **可取得本次有效工具名称**，但没有统一不可变版本；新增 names + 来源包/构建 revision + 配置 hash，并排除密钥/用户凭据。 |
| Dataset Version | `SP/nat/data_models/dataset_handler.py:71–86` 与 benchmark YAML 只描述 dataset loader/路径及结构；`FileEvalCallback` 有配置快照 | 新增 dataset_id + 不可变 version/content digest、schema、来源和访问控制；同名文件不代表同版本。 |
| Evaluator Version | `B/freshqa/src/evaluator.py:465–470,804–829`、`B/deepsearch_qa/src/register.py:488–499,720–735` 提供注册名、配置与代码 | 新增 evaluator 代码/build revision、metric 配置 hash、judge model/version；不同 judge 或不同尺度不可直接比较。 |

## 最终设计建议（最小增量，不实施）

### 表 6：Evolution ID 注入设计

| 执行入口 | 何时创建/读取 | 注入与传递 | 期望持久化 |
|---|---|---|---|
| Chat NAT `chat_deepresearcher_agent._run`，`A/chat_researcher/register.py:853–867` | 外层可信 adapter 为一次用户业务任务分配 `task_id`、为本次执行分配新的 `run_id`；无实验/数据集可为 None | 在现有 `run_workflow(... metadata=...)` 传白名单 IDs；保留原会话 `thread_id`，不改输入/输出兼容契约；不能把仅在 state 新增的字段当成自动传播 | Run 记录 `task_id`、可选 experiment/dataset、session/thread；Relay root uuid 稍后关联。 |
| API async `submit_agent_job` → `run_agent_job`，`API/jobs/submit.py:280–302,414–437`、`runner.py:969–980` | 提交边界验证/建立 Task 和 Run；job_id 由现有 NAT 机制分配，Run 与 job 映射而不默认同义 | 通过可序列化的关联 payload 跨 Dask，worker 的现有 root metadata 添加 IDs；重复提交、取消、失败与权限仍走原路径 | 先持久化已授权 Task/Run-job 映射，再跟踪状态；Relay subscriber 回填 root uuid，缺失时保留 NULL。 |
| NAT Eval per-item，`SP/nat/plugins/eval/runtime/evaluate.py:214–245` | dataset manifest 确定 `dataset_id`/version、每条原始 entry 映射稳定 `task_id`；每个 sample/rep/attempt 创建独立 run_id；按一次批次建立 `experiment_id` | 适配 per-item workflow 调用，把已生成 IDs 显式带到 `run_workflow` root；仅给 evaluator 的 `full_dataset_entry` 加字段不能解决运行阶段关联；不要覆盖现有 `EvalInputItem.id` 重复后缀 | Dataset/Task/Run/Experiment 关系、原始 item ID、rep/attempt；产出 eval 结果与关联 root。 |
| Deep NAT 独立 workflow，`A/deep_researcher/register.py:337–354` | 封装调用时创建/接收 Task/Run；实验/数据集可空 | 在每次业务调用最外层由 adapter 建 `run_workflow`；未嵌套时成为 root，已嵌套须避免额外 root 重复计数 | Run 及可选 trace root；既不复用 agent 构造期 fallback `job_id`，也不把内部 subagent 当顶层 Run。 |
| MCP 独立服务，`mcp/src/deep_researcher_mcp/workflow_runner.py:36–52,94–142` | 后续若纳入范围，在 MCP job 提交和 `WorkflowRunner.run_query` 显式映射；其 job/生命周期是独立实现 | 使用同样的 ID 语义和显式序列化；不能假设 API job 的 Dask 路径会执行 | 可选 `external_job_system` + external job id，避免与 API job ID 命名空间碰撞；具体边界待 P0-03 决策。 |

1. **最小 ID：** `dataset_id` 标识不可变数据集版本（或 dataset + version 复合身份）；`task_id` 稳定标识输入/目标与来源；`experiment_id` 标识一批配置和数据的执行；`run_id` 标识 Task 的一次尝试，每个 retry 生成新 run 并记录 attempt/parent（是否原地重试须统一政策）；`evaluation_id` 标识一次对某 run 的某评估器版本的评分；`trajectory` 在最小方案为 `run_id → relay_root_uuid + sink` 的引用和可选导出状态，不必新增独立正文表。Chat 非评测可没有 dataset/experiment，Task 可有多 Runs、Experiment 可含多个 Runs，Evaluation 可多次针对同一 Run。所有 ID 使用服务端生成且不含用户内容；不要把 LangChain、NAT、job、thread 和 Relay ID 改名强行等同。
2. **metadata 方式：** request-local 不可变 ID 对象 + 白名单字符串键，传入 `run_workflow(metadata=...)`；Dask 通过明确数据结构序列化，不用模块全局或用户自由字典；有认证边界时校验归属并限制长度。子事件通过 parent chain 关联，NAT context、LangGraph configurable 和 Relay metadata 为不同通道，需明确桥接；不改变模型 prompt 或将 secret/原文放 metadata。
3. **NAT Adapter 包装：** 对交互/正常 NAT，首选包装 workflow 每次调用入口 `chat_deepresearcher_agent._run` / `deep_research_workflow._run`（而非每个子 agent）；Eval 特别需要在 `EvaluationRun.run_workflow_local.run_one(item)` 同等的**每条执行前边界**拿到完整 item 并注入后调用 `session.run(item.input_obj)`。这是现有 NAT 内部局部函数，不是可直接 monkey-patch 的稳定 API；优先用自有执行适配器/受支持扩展，验证不丢 `item.id`；独立 async job 还需上述 Dask 注入，不能仅包 NAT workflow。
4. **Relay Adapter：** 订阅 `nemo_relay.subscribers.register` 的已脱敏 `ScopeEvent/MarkEvent` 或离线读取 ATOF；至少监听 root start/end 的 `uuid,parent_uuid,metadata,status,timestamp`、以 `run_id` 定位，必要时维护 parent→root；要处理乱序、导出缺失、重启、去重和回填。不要从 stdout 解析日志或假设 scope metadata 下传。高吞吐时不要阻塞 subscriber；不存未经授权原文。
5. **Evaluation Adapter：** 包装 `EvaluatorInfo.evaluate_fn(EvalInput) → Awaitable[EvalOutput]`，在 NAT evaluator 前后建立 run 映射、保存每项 `id/score/reasoning/error` 与版本；也可为 PDF RAG 注册新的 `@register_evaluator`。它只负责评分映射，per-item Run/trace 关联必须在执行之前另建；支持 NAT 当前 ATIF lane 时还需明确 `evaluate_atif_fn` 适配（`SP/nat/plugins/eval/runtime/evaluate.py:561–625`）。
6. **PostgreSQL 最小新增表：** `evolution_datasets`（dataset_id、version/digest、schema/安全 URI），`evolution_tasks`（task_id、可选 dataset_id + 原始 item ID），`evolution_experiments`（experiment_id、配置/版本快照），`evolution_runs`（run_id、task_id、可选 experiment_id、job external ID、NAT/Relay ID、状态、时间、attempt），`evolution_evaluations`（evaluation_id、run_id、evaluator version/config hash、score/status、结果安全引用）；轨迹正文留在 Relay sink，root/sink/status 字段放 runs 即可，不预设必须新建 trajectory event 表。若数据集含大量 item 或多版本共享 task，可后续评审引入 dataset membership 表；现阶段不预设大规模重构。
7. **不应修改/直接写入的现有部分：** 不改 `.venv` / NAT / Relay / DeepAgents 已安装源码，不重写 `job_info`、LangGraph checkpoint 内部表、`job_events` 语义，不复用或削弱 `API/jobs/access.py`、`admission.py`、鉴权、加密与 owner guardrails，不覆盖 `pyproject.toml`/`uv.lock` 来规避现有版本约束。应用层现有适配点如果未来设计获批可做最小、向后兼容的改动；本条不意味着物理上永久禁止所有应用文件修改。
8. **P0-03 约束：** 明确 ID 命名空间与 UUID/字符串类型、任务和 dataset 版本归属、多租户授权、job 清理后的外键策略（可空引用/安全 tombstone）、创建和状态变更的事务边界、唯一键与重复事件幂等、Dask enqueue 与 DB 非原子产生的补偿、乱序/延迟/缺失轨迹、失败/取消/重试与多评分、时区/时间精度、版本快照的 secret 脱敏、写入权限和保留删除。应覆盖一 Task 多 Run、一 Experiment 多 Task、无 experiment 的交互任务和无 trace 的失败；schema 设计需同时考虑 SQLite 开发环境与 Postgres 生产环境，不依赖跨数据库/S3/ATOF 的全局事务。

## 不确定项与验证边界

- 没有运行 Agent、Evaluator、服务、数据库或测试，因此本报告证明的是静态代码路径，不证明部署配置、数据和导出链实际可用；LangGraph graph 返回对象的运行时具体 wrapper 子类需在允许执行的阶段确认，不能从 `-> Any` 推断精确类型。
- 本地代码可看到 forked Relay context 和测试用例，但 Evolution metadata 并发传播、subscriber backpressure、终止 flush 和 Dask 进程边界需要专门测试；切勿以现有子 scope 父子关系代替 metadata 继承证明。
- Eval 数据集中 `id` 列是否真实存在、外部检索后端是否提供模型 revision、运行期 NAT context 是否在所有 REST 入口可用、最终输出目录是否可能被 cleanup，需使用授权环境和测试数据进一步核对；当前无足够证据作保证。
- 报告为建议，不改变 API/数据库。现有根 `pyproject.toml` 和 `uv.lock` 的修改、已有 P0-01 报告均在本任务前存在并予保留。
