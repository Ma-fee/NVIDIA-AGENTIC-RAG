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

Filesystem 工具由 DeepAgents 的 `FilesystemMiddleware` 和 `FilesystemBackend` 提供。Meta Harness 不实现文件操作工具。配置 `execute` 时，宿主还必须提供支持执行的 DeepAgents backend，并承担对应权限边界。

Skill 只能追加任务指导，不能扩大工具列表、绕过审批或改变预算。Controller 与 specialist 仍然拥有独立的 AgentLoop、工具注册和调用预算。
