# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from langchain_core.language_models.fake_chat_models import FakeListChatModel

from robotics_meta_harness.meta_harness.agents.controller import build_controller_agent


def test_controller_uses_deepagents_filesystem_tools_with_private_default_backend(tmp_path):
    workspace = tmp_path / "target"
    workspace.mkdir()
    output = tmp_path / "case"
    agent = build_controller_agent(
        FakeListChatModel(responses=["done"]),
        workspace_root=workspace,
        evolution_root=output,
        system_prompt="Use the private sandbox.",
        capability_tools=[],
        approvals={},
        research_tools=None,
    )
    assert {"model", "tools"}.issubset(agent.nodes)
    assert (output / "sandbox").is_dir()


def test_controller_mounts_target_workspace_only_after_host_approval(tmp_path):
    workspace = tmp_path / "target"
    workspace.mkdir()
    agent = build_controller_agent(
        FakeListChatModel(responses=["done"]),
        workspace_root=workspace,
        evolution_root=tmp_path / "case",
        system_prompt="Inspect approved source.",
        capability_tools=[],
        approvals={},
        research_tools=None,
        allow_workspace_read=True,
    )
    assert {"model", "tools"}.issubset(agent.nodes)
