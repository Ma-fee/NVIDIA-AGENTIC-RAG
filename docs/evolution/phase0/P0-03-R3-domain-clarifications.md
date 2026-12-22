<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# P0-03-R3：Domain Schema 补充协议

本文件补充 [P0-03-R3](P0-03-schema-design.md)；下列定义在对应范围内优先于原文，其他字段及约束不变。`?` 表示允许 null。

## DatasetSnapshot

| 字段 | 类型 |
|---|---|
| `selection_mode` | `ALL \| FILTER \| SAMPLE \| EXPLICIT` |
| `filter_ref` | `ArtifactRef?` |
| `sample_size` | 严格 `int?` |
| `random_seed` | 严格 `int?` |
| `selected_item_ids_ref` | `ArtifactRef?` |

- `ALL`：其余字段全部为空。
- `FILTER`：仅 `filter_ref` 必填，其余字段为空。
- `SAMPLE`：`sample_size > 0` 且 `random_seed` 必填，其余字段为空。
- `EXPLICIT`：仅 `selected_item_ids_ref` 必填，其余字段为空。

不得重复保存 Dataset ID、业务版本或完整 Dataset Manifest。

## EffectiveRunSnapshot

采用以下字段替代 R3 §11 原实际快照结构。实验计划快照保持不变。

| 字段 | 类型 |
|---|---|
| `model_snapshot` | `ModelSnapshot?` |
| `prompt_snapshot` | `PromptSnapshot?` |
| `retrieval_snapshot` | `RetrievalSnapshot?` |
| `tool_snapshot` | `ToolSnapshot?` |
| `evaluator_snapshot` | `EvaluatorSnapshot?` |
| `differences` | `tuple[SnapshotDifference, ...]` |
| `captured_at` | UTC aware `datetime` |

`SnapshotDifference` 字段：`path: str`、`planned_value: JsonValue | None`、`effective_value: JsonValue | None`、`comparison: ComparisonType`、`reason: SafeText | None`、`source: SnapshotSource`。

- `ComparisonType`：`DIFFERENT`、`PLANNED_UNKNOWN`、`EFFECTIVE_UNKNOWN`。
- `SnapshotSource`：`EXPERIMENT_PLAN`、`REQUEST_OVERRIDE`、`ENVIRONMENT`、`PROVIDER_RESOLUTION`、`FALLBACK`、`RUNTIME_DEFAULT`、`UNKNOWN`。
- `path` 采用 JSON Pointer 风格，不得重复；`differences` 按 `path` 排序。
- `PLANNED_UNKNOWN` 要求 `planned_value` 为空；`EFFECTIVE_UNKNOWN` 要求 `effective_value` 为空。
- `DIFFERENT` 要求两值可明确比较且不相等。相同配置不进入 `differences`。

复用 R3 已定义的各配置快照，不引入配置管理框架。

## SafeMetadata

| 模型 | 字段 |
|---|---|
| `DatasetMetadata` | `language: str?`、`domain: str?`、`tags: tuple[str, ...]`、`generation_method: str?`、`source_system: str?` |
| `TaskMetadata` | `language: str?`、`category: str?`、`difficulty: Difficulty?`、`tags: tuple[str, ...]`、`generation_method: str?`、`split: DatasetSplit?` |

- `Difficulty`：`BEGINNER`、`INTERMEDIATE`、`ADVANCED`、`EXPERT`。
- `DatasetSplit`：`TRAIN`、`VALIDATION`、`TEST`、`HOLDOUT`。
- 两个模型均禁止额外字段和任意嵌套 JSON。字符串最多 128 字符；`tags` 最多 32 个，每个最多 64 字符。序列化后的 UTF-8 JSON 最多 8 KiB。
- 不得用这些字段存储 Prompt、原始文档正文、API Key、Token、Cookie 等内容。
- `Dataset.metadata` 使用 `DatasetMetadata`；`Task.metadata` 使用 `TaskMetadata`。可共用底层验证器，不合并为通用字典。

## SafeURI

逻辑 scheme 仅允许 `artifact://`、`document://`、`trace://`。拒绝 `http://`、`https://`、`file://`、用户名或密码、查询参数、片段、路径穿越、空 URI 和非法控制字符。

Domain 仅检查结构和逻辑 scheme。存在性、准许的存储后端和读取授权由 Publisher 与业务授权层负责。Domain 不访问网络、文件系统或对象存储。

## ToolSnapshot.versions_by_name

最终类型：`dict[str, str | None] | None`。

- 整体 `null` 表示工具版本映射未知或未采集；`{}` 表示已确认没有工具。
- `{"search": "2.1.0"}` 表示工具版本已知；`{"search": null}` 表示工具存在但版本未知。单个工具版本未知时，若提供了映射，必须保留该工具键并写 `null`，不得省略。
- `names` 为 `null` 时，`versions_by_name` 必须为 `null`。
- `names` 为空 tuple 时，`versions_by_name` 只能为 `null` 或 `{}`。
- `names` 非空且 `versions_by_name` 非 `null` 时，映射键集合必须与 `names` 完全一致，不允许额外键或缺失键。
- 版本字符串不得为空，且必须有长度限制。JSON 对象键顺序不影响比较。
