<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Coding Meta Harness 配置

运行架构、权限边界和启动命令见 [Coding Agent Harness](robotics-meta-research.md)。
规范配置是 `configs/config_cli_meta_harness.yml`；旧 `agents`、`default_budget`、
`reviewed_datasets`、`approved_trial_versions`、RSI `max_rounds` / L1–L4 字段均已删除，
不提供兼容转发。配置包含未知字段会失败，而不是静默忽略。

| 字段 | 含义 |
| --- | --- |
| `llm` | Meta 的独立 NAT 模型别名；不继承 Target 模型或 Thinking 参数。 |
| `seed_path` | 默认 `seeds/robotics_rag`；独立纯净 Target 种子工程目录，确定性打包为初始基线（绝不带入宿主框架代码、`.git` 或环境变量）。 |
| `repository` / `baseline_ref` | 可选外部独立 Target Git 仓库及提交（仅在 `seed_path: null` 时启用）。 |
| `sessions_root` | 宿主私有会话目录（`SessionStore` 根目录），不挂载到候选容器；其只读衍生索引 `index/` 通过虚拟后端挂载为 Meta 视角的 `/history/`。不要使用存有敏感文件的共享目录。 |
| `recursion_limit` | 默认 10000，LangGraph 递归上限，不是优化轮次。 |
| `prewarm_baseline` | 默认 `true`；新会话首轮自动执行 Genesis（`gen-0`）基线开发评测，将基线指标与逐题 `failure_stage` 预热到 `/history/baseline/` 与 `/history/frontier.json`。 |
| `enable_experience` | 默认 `true`；挂载跨会话经验目录 `/experience/`。设为 `false` 可在迁移对照实验中彻底卸载跨会话记忆。 |
| `sandbox.service_socket` | 常驻沙箱服务的私有 Unix socket；默认 `/tmp/robotics-sandbox-<uid>/control.sock`，可用 `META_SANDBOX_SOCKET` 覆盖。客户端不直接控制 Docker。 |
| `sandbox.command_timeout` / `snapshot_timeout` | 默认分别为 1800 秒；客户端超时须与宿主池上限协调。不是整个任务超时。 |
| `sandbox.max_snapshot_bytes` | 客户端接收快照上限；总磁盘配额须由专用 worker 文件系统实施。 |
| `target.model` | 固定 Target 部署版本；网关拒绝更换模型。不能把可漂移的别名当作不可变版本。 |
| `target.base_url` / `api_key` | OpenAI-compatible Target 服务。凭据使用 `SecretStr`，仅宿主持有。 |
| `target.retrieval_url` / `request_timeout` | 可选只读文档服务（仅 coding，不供评测）及上游请求超时。 |
| `target.model_resources` | 宿主控制的别名到模型、endpoint、SecretStr 和允许端点的映射，支持 `embeddings` / `rerank`。 |
| `target.max_request_bytes` / `max_connections` | 网关输入字节与并发连接限制；需与 Bridge 池策略协调。 |
| `evaluation.corpus_snapshot` | 默认读取 `META_CORPUS_SNAPSHOT`；正式评测必须配置，并与发布清单及服务只读挂载的冻结语料一致。 |
| `evaluation.development_dataset` / `holdout_dataset` / `gate_dataset` | 宿主独立的发布题集路径（支持 `development` + `holdout` 两层及可选 `gate` 三层隔离）；必须与 `benchmark_manifest` 中的 split digest 一致。 |
| `evaluation.benchmark_manifest` | 默认读取 `META_BENCHMARK_MANIFEST`；指向发布器的 `manifest.json`，由 `FrozenBenchmark` 一次性完成语料与全部分区完整性校验及会话级冻结。digest 只证明内容完整性，不是数字签名或人工专家批准。 |
| `evaluation.judge_llm` | 无工具的独立 Judge 模型别名。 |
| `evaluation.command` | 宿主选定的 Target 进程协议（默认 `bash run_candidate.sh`）；stdin 只有 question，stdout 是 answer/citations JSON。实际实现来自 `seeds/robotics_rag/` 候选代码。 |
| `evaluation.case_timeout` / `max_concurrency` | 每题进程超时保护（默认 1800 秒）与单轮评测并发 worker 数上限（默认 1，可按 evaluation worker 池容量调大）。 |
| `evaluation.primary_metric` / `direction` / `minimum_improvement` | 宿主选定目标指标、方向及最小变化，不固定要求引用召回提升。 |
| `evaluation.non_regression_metrics` | 指标到 `maximize` / `minimize` 的守护规则；未知或不可用指标使评测无效。 |
| `evaluation.replication_count` | 独立 Development 复验次数，默认 3（范围 1–20）。每轮重新执行 baseline 与候选，不使用缓存分数；失败/未完成轮次明确记录。 |
| `evaluation.noise_band_sigma` | 默认 `1.0`；基于基线复验标准差自动计算 RRSI 噪声带 $\delta = \sigma \cdot \mathrm{sd}(\hat S_{\text{baseline}})$，有效提升须超越 $\max(\text{minimum\_improvement}, \delta)$（设为 `0.0` 可关闭）。 |
| `evaluation.max_relative_cost_growth` / `cost_gain_slope` | 默认开启的 RRSI 推理成本正则（默认 `0.25` / `2.0`）；约束候选 Token 或调用次数相对增幅不超过 `max_relative_cost_growth + cost_gain_slope * max(0, delta)`（设为 `null` 可关闭）。 |
| `evaluation.max_stable_pass_regressions` | 默认开启的 DarwinX 稳定解零回退保护（默认 `0`：严格禁止基线复验确认的 `stable_pass` 题目发生回退；设为 `null` 可关闭）。 |
| `skills` / `memory` | Deep Agents 原生路径，位于候选沙箱内；不扩大权限。 |

常驻服务和 Docker worker 池使用独立的 `deploy/sandbox/service.yml`：`image`、`coding_workers`、
`evaluation_workers`、`corpus_snapshot`、`embedding_model`、`cpus`、`memory_mb`、`max_processes`、
`max_file_bytes`、`max_output_bytes`、`max_workspace_bytes`、`max_snapshot_bytes`、`max_snapshot_seconds`、
`max_gateway_request_bytes`、`max_gateway_connections`、`max_command_seconds`、`proxy_timeout`、`tmpfs_mb`、`root`。这些是宿主外部保护和池容量，不是 Agent
业务预算。服务启动时一次性创建 worker；普通命令和评估题不创建或重启容器。

Meta 模型、Judge 模型通过 `llms` 配置任意已安装的 NAT/LangChain 适配器。
模板要求显式设置 `META_MODEL`、`JUDGE_MODEL` 和 `TARGET_MODEL`，不猜测模型 ID。
原生 `reasoning_effort`、Responses API、Thinking 等参数按服务实际能力配置；宿主不模拟思维过程。
当前候选网关支持 OpenAI-compatible wire protocol；其他 wire protocol 需先实现并审查网关适配器。

没有工具调用/模型调用/实验次数/优化轮数的默认业务配额。资源统计与外部安全保护分离。
`seeds/robotics_rag/` 是独立扁平、进程内直连 SQLite/Chroma 离线语料的纯净 Target 种子包，无 NAT YAML 或每题 Uvicorn 子进程嵌套，并在容器初始化时自动建立干净的本地 Git `baseline` 标签。

请求协议只有 `session_id` 和可选 `task`。同一 session ID 保留候选 Git 和 checkpoint；省略 task 恢复未完成的图，提供 task 则追加新的任务上下文。
任务本身不带发布授权。Holdout 审核仅通过宿主 CLI；打开后会话永久封存，不允许继续优化。
`--approve` 只记录独立审核，不会部署代码、修改 serving pointer 或推送 Git。

## 验证

```bash
uv run --no-sync python .agents/skills/deep-researcher-configure-workflow/scripts/validate_config.py configs/config_cli_meta_harness.yml
uv run --no-sync nat validate --config_file configs/config_cli_meta_harness.yml
uv run --no-sync pytest -q tests/robotics_meta_harness
# 真实 Docker 服务/容器隔离与回收测试（需 daemon 权限；缺权限时明确跳过）：
uv run --no-sync pytest -q tests/robotics_meta_harness/coding/test_docker_integration.py
# 专用隔离服务、真实模型，自主优化试验（不是 robotics benchmark）：
META_LIVE_CONFIG=/private/meta-config.yml uv run --no-sync pytest -s tests/robotics_meta_harness/coding/test_live_autonomy.py
```

服务未启动、Docker daemon 不可访问或 worker 镜像缺失时必须修复运行环境，而不是退回宿主 shell。
脚本模型与模拟 Docker 传输的契约测试不能代替真实容器/模型验收。评估报告字段使用
`snapshot_digest`、`baseline_digest`、`dataset_digest` 等语义名，不在字段名中嵌入算法名。
