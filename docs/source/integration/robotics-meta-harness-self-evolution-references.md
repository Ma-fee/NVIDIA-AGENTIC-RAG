<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Meta Harness 自进化参考文章

本文保存 Meta Harness 自进化设计中最有参考价值的公开文章。筛选重点是评测驱动的 Harness 改进、候选版本验证、holdout 防过拟合、Agent 评测分层，以及 Retrieval QA 的自我修正。

## 推荐优先阅读

### 1. Better Harness: A Recipe for Harness Hill-Climbing with Evals

- 来源：LangChain
- 链接：[Better Harness: A Recipe for Harness Hill-Climbing with Evals](https://blog.langchain.dev/better-harness-a-recipe-for-harness-hill-climbing-with-evals)
- 主要参考：使用 Evals 驱动 Harness 迭代；划分 optimization set 和 holdout set；通过 holdout 检查候选修改是否过拟合。
- 对本项目的映射：`diagnostic/optimization`、`validation`、`holdout/test` 数据集，以及候选 `decision_instructions` 的回归评测。

### 2. How evals drive the next chapter in AI for businesses

- 来源：OpenAI
- 链接：[How evals drive the next chapter in AI for businesses](https://openai.com/index/evals-drive-next-chapter-of-ai)
- 主要参考：`Specify → Measure → Improve`；从真实输出建立错误分类；持续维护评测集；用运行日志建立数据飞轮。
- 对本项目的映射：`Trace → Evaluator → FailureEvidence → CaseStore → CandidateTrialReport`。

### 3. Demystifying evals for AI agents

- 来源：Anthropic
- 链接：[Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)
- 主要参考：Task、Trial、Grader、Evaluation 的定义；多次 Trial 处理 Agent 随机性；code-based、model-based、human 三类 Grader。
- 对本项目的映射：拆分证据、引用、答案、工具调用、预算和延迟等独立评测器，不使用单一总分决定晋级。

## 第二批阅读

### 4. Agent Harness 与 AI 自我改进的讨论（四）：总结与反思篇

- 来源：知乎专栏
- 链接：[Agent Harness 与 AI 自我改进的讨论（四）：总结与反思篇](https://zhuanlan.zhihu.com/p/2076225379904251879)
- 主要参考：候选修改必须预测预计修复的任务和可能退化的任务；held-in/held-out 验证；版本管理和回滚；把改进假设变成可证伪的预测。
- 对本项目的映射：在 `CandidatePlan` 中记录 `expected_fixes`、`expected_regressions` 和预期指标变化，在 `CandidateTrialReport` 中记录预测命中、预测遗漏和意外回归。

### 5. Self-Reflective RAG with LangGraph

- 来源：LangChain
- 链接：[Self-Reflective RAG with LangGraph](https://www.langchain.com/blog/agentic-rag-with-langgraph)
- 主要参考：检索结果评估、查询重写、过滤无关文档、补充 Web Search、最终答案 groundedness 检查，以及使用结构化结果控制图状态转换。
- 对本项目的映射：为 Retrieval QA 的 `decision_instructions` 生成可验证假设，例如何时重新检索、何时检查证据充分性、何时停止重复搜索。

### 6. Building effective agents

- 来源：Anthropic
- 链接：[Building effective agents](https://www.anthropic.com/research/building-effective-agents)
- 主要参考：使用简单、可组合的 Agent 模式；Evaluator-optimizer 工作流；只有在评测标准清晰且反馈能指导改进时才使用迭代优化。
- 对本项目的映射：V1 只进化 `decision_instructions`，把 Diagnostician、Builder 和 Evaluator 组合成受约束的 Evaluator-optimizer 闭环，暂不自动修改工具实现、Workflow、模型或评测规则。

## 设计共识

这些文章共同支持以下自进化闭环：

```text
Agent 执行任务
  ↓
记录 trace、证据和结果
  ↓
结构化评测与错误归因
  ↓
生成 EvolutionHypothesis
  ↓
生成候选 Harness 修改
  ↓
写入不可覆盖版本快照
  ↓
在 optimization/validation/holdout 数据集上评测
  ↓
审批、发布或回滚
  ↓
把新的失败案例回流到评测集
```

对当前 Meta Harness，推荐的 V1 进化对象是：

```text
decision_instructions
```

候选修改至少应携带：

- 目标组件和父版本；
- 失败案例和错误类别；
- 修改假设；
- 预计修复的任务；
- 预计可能退化的任务；
- 预期指标变化；
- 回归风险；
- baseline、candidate 和 holdout 评测结果。

## 其他相关链接

- [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering) — OpenAI 对 Harness、上下文、可验证环境和反馈回路的工程实践。
- [Reflection Agents](https://blog.langchain.dev/reflection-agents) — LangChain 对任务内 Reflection、Reflexion 和 LangGraph 循环的介绍。
- [Writing effective tools for AI agents](https://www.anthropic.com/research/writing-tools-for-agents) — Anthropic 对工具评测、工具调用错误、耗时、调用次数和工具优化的实践建议。
