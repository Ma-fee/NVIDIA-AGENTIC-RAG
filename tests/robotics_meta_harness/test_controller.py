# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from robotics_meta_harness.harness import filesystem_tools
from robotics_meta_harness.meta_harness.agents.controller import build_controller_agent


def test_controller_is_an_agent_loop_and_has_no_implicit_tools(tmp_path):
    workspace = tmp_path / "target"
    workspace.mkdir()
    agent = build_controller_agent(
        FakeListChatModel(responses=["done"]),
        workspace_root=workspace,
        evolution_root=tmp_path / "case",
        system_prompt="Use only explicitly granted tools.",
        capability_tools=[],
        approvals={},
    )
    assert {"model", "tools"}.issubset(agent.nodes)
    assert agent.graph.name == "agent_loop"
    assert "execute" not in agent.nodes["tools"].bound.tools_by_name
    assert agent.nodes["tools"].bound.tools_by_name == {
        "delegate_diagnostician": agent.nodes["tools"].bound.tools_by_name["delegate_diagnostician"],
        "delegate_researcher": agent.nodes["tools"].bound.tools_by_name["delegate_researcher"],
        "delegate_builder": agent.nodes["tools"].bound.tools_by_name["delegate_builder"],
    }


def test_controller_receives_framework_filesystem_tools_only_when_host_injects_them(tmp_path):
    file_tools = filesystem_tools(tmp_path / "workspace", tools=["ls", "read_file", "write_file"])
    agent = build_controller_agent(
        FakeListChatModel(responses=["done"]),
        workspace_root=tmp_path,
        evolution_root=tmp_path / "case",
        system_prompt="Use injected tools.",
        capability_tools=[],
        controller_tools=file_tools,
        approvals={},
    )
    assert {"ls", "read_file", "write_file"}.issubset(agent.nodes["tools"].bound.tools_by_name)
    assert "execute" not in agent.nodes["tools"].bound.tools_by_name
