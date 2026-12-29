<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Meta Harness Agent 配置

Meta Harness 的 Agent 组装由 YAML 控制。修改 Agent 的模型、提示词、Skill、工具、工具描述或循环预算时，优先修改配置文件，不需要修改 `src/robotics_meta_harness`。

```yaml
functions:
  meta_harness:
    _type: meta_harness
    llm: deepseek_chat
    agents:
      controller:
        model: deepseek_chat
        prompt_file: src/robotics_meta_harness/meta_harness/prompts/controller.j2
        skills:
          - configs/skills/controller.md
        tools: []
        tool_groups: []
        runtime_tools: []
        tool_descriptions:
          read_file: Read an approved collaboration artifact.
        filesystem:
          enabled: true
          tools: [ls, read_file, write_file, edit_file, glob, grep]
        max_tool_calls: 100
        max_model_calls: 100
        timeout_seconds: 300

      diagnostician:
        model: reasoning_model
        prompt_file: src/robotics_meta_harness/meta_harness/prompts/diagnostician.j2
        filesystem:
          enabled: true
          tools: [ls, read_file, glob, grep]
        max_tool_calls: 8
        max_model_calls: 12
        timeout_seconds: 180
```

## 配置字段

| 字段 | 作用 |
| --- | --- |
| `model` | NAT `LLMRef`。未配置时继承 `meta_harness.llm`。 |
| `prompt_file` | Jinja2 提示词文件路径。路径相对当前工作目录解析。 |
| `prompt` | 直接内联提示词，和 `prompt_file` 二选一。 |
| `skills` | Skill 文件路径列表。内容作为任务指导追加到提示词，不增加工具权限。 |
| `tools` | NAT `FunctionRef` 列表。 |
| `tool_groups` | NAT `FunctionGroupRef` 列表。 |
| `runtime_tools` | Meta Harness 运行时 capability 名称列表，例如 `research_public_ticket`。为空时 Controller 默认获得 capability catalog。 |
| `tool_descriptions` | 按工具名覆盖工具描述。 |
| `filesystem.enabled` | 是否注入 DeepAgents 原生 filesystem 工具。 |
| `filesystem.tools` | DeepAgents 工具名列表，例如 `ls`、`read_file`、`write_file`、`edit_file`、`glob`、`grep`、`execute`。`execute` 必须显式配置。 |
| `max_tool_calls` | 该 Agent 的工具调用预算。 |
| `max_model_calls` | 该 Agent 的模型调用预算。 |
| `timeout_seconds` | 该 Agent 的单次运行超时。 |

Filesystem 工具由 `robotics_meta_harness.harness.framework_tools` 暴露，底层使用 DeepAgents `FilesystemBackend` 的虚拟根路径约束。当前不提供 shell `execute` 工具；宿主需要执行能力时必须显式设计并承担权限边界。

Skill 只能追加任务指导，不能扩大工具列表、绕过审批或改变预算。Controller 与 specialist 仍然拥有独立的 AgentLoop、工具注册和调用预算。

## V1 私有评测和发布

由宿主在 Controller 工作区之外准备只读的 reviewed JSON 文件：顶层为案例数组，每条包含 `case_id`、`question`、`reference_chunk_ids` 和 `split`（`optimization`、`validation` 或 `holdout`）。必须有 optimization 和 holdout；`pending_review` 游戏产物不能直接使用。不要把留出题目或 qrels 加入 Controller task、公开 ResearchTicket 或 Agent Skills。

在 `functions.meta_harness` 下注册数据集和指定唯一可试跑的候选：

```yaml
reviewed_datasets:
  citation-replay: /private/reviewed/citation-replay.json
approved_trial_versions:
  citation-replay: snapshot-0123456789abcdef
```

候选快照会写入 `source_failure_event_id`、失败信号、`primary_metric`、`session_id` 和 `qa_case_id`。只有宿主批准 `approve_candidate_trial: true`，并在配置中把实验 ID 绑定到该候选快照时，Controller 才能用 `run_approved_candidate_trial(candidate_version_id, experiment_id)` 发起试跑。试跑会核对失败事件仍存在且信号一致；追加新失败只会触发新的诊断，不会改变已有候选或实验。候选必须属于当前 case，父版本必须是当前生效版本，主指标由记录的失败信号选择，而非候选自由文本。漏引用以两边都观察到的参考证据为比较条件；格式错误检查提交的答案是否通过契约。覆盖率不作为 V1 优化主指标。缺少 holdout、预测没有兑现或发生不允许的回归均阻止晋级。Controller 看到试跑记录 ID 和结构性晋级状态，不接收留出题目、答案或分组指标；晋级状态本身仍是有限反馈，宿主不应无限批准对同一留出集的重试。

试跑与正式 QA 共享 Runner 构造，包括默认检索工具和 `load_skill`。自定义部署应分别对齐两边的模型和检索服务配置。已完成实验记录实际模型和检索调用数，追加入 case 账本；这不是跨 Agent 的执行前配额，也不保证记录中断前的调用。

`promotable` 只是结构性结果，不证明语义正确。发布前由独立的宿主审核者查看 case memory 中的 `<trial_id>.review.json`，按同一 reviewed 数据集定位全部题目并用授权文档核对引用，尤其是数值、单位和适用条件。发布会检查审核包覆盖每个 reviewed case，且校验试跑时记录的审核包哈希；文件被替换、删题或改写后必须重新试跑和审核。该文件含私有答案和引用，不提供给 Agent，也不提交 Git。宿主审核后才可从受信任的进程调用 `runtime.release.publish_reviewed_trial(store, root, trial_id, reviewed_datasets, approve=True, evidence_support_verified=True)`；该操作验证试跑记录、数据集哈希、快照和当前父版本。若须回滚，宿主调用 `runtime.release.rollback_active_version(store, root, version, reason=...)`。两项操作均未注册为 Controller 工具；需要与 Retrieval QA 共用同一个 `ROBOTICS_EVOLUTION_ROOT`。
