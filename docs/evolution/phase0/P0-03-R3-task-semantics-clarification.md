<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# P0-03-R3：Task 类型与数据集关联澄清

本记录依据架构决策澄清 [P0-03-R3](P0-03-schema-design.md) §3、§4 的 Task 语义，不修改冻结原文，也不变更协议版本。其他字段及约束保持不变；与原文存在歧义时，本记录在此范围内优先。

- `TaskType.INTERACTIVE` 是严格的交互任务类型，必须满足 `dataset_id = null`、`source_item_id = null`、`request_key != null`。
- Dataset Task 指 `dataset_id != null` 的 Task；其 `source_item_id` 必须非空，`request_key` 必须为 null。因此 Dataset Task 不能是 `INTERACTIVE`。
- `dataset_id` 与 `source_item_id` 保持同空或同非空；无 Dataset 的 Task 必须有 `request_key`。
- **不规定反向蕴含**：`dataset_id = null` 不要求 `task_type = INTERACTIVE`。其他 Task 类型也可不关联 Dataset，但仍须满足上述来源及请求键规则。

这是对 Domain 校验的明确收紧：此前接受的 Dataset-backed `INTERACTIVE` 记录不符合此协议。未来持久化实现必须遵循相同语义；本记录不授权创建表或执行迁移。
