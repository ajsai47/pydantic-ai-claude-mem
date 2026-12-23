"""Unit tests for pydantic-ai-claude-mem."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic_ai import Agent, FunctionToolset
from pydantic_ai.agent.spec import AgentSpec, CapabilitySpec
from pydantic_ai.exceptions import UserError
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ModelRequest
from pydantic_ai.models.test import TestModel

from pydantic_ai_claude_mem import (
    DEFAULT_COMMAND,
    DEFAULT_PACKAGE,
    HOSTED_MCP_URL,
    ClaudeMem,
    create_claude_mem_toolset,
)
from pydantic_ai_claude_mem.capability import DEFAULT_INSTRUCTIONS


def test_defaults_pin_stdio_package_and_hosted_url() -> None:
    assert DEFAULT_COMMAND == 'npx'
    assert DEFAULT_PACKAGE == 'claude-mem@17.18.1'
    assert HOSTED_MCP_URL == 'https://cmem.ai/api/mcp'


def test_local_stdio_toolset_is_lazy_and_pinned() -> None:
    cap = ClaudeMem()
    assert cap.id == 'claude_mem'
    assert cap.url is None

    toolset = cap.get_toolset()
    assert isinstance(toolset, MCPToolset)
    assert toolset.id == 'claude_mem'
    # StdioTransport stores command/args on the underlying fastmcp client transport.
    transport = toolset.client.transport
    assert getattr(transport, 'command', None) == 'npx'
    assert getattr(transport, 'args', None) == ['-y', 'claude-mem@17.18.1', 'mcp']


def test_hosted_oauth_url_and_native_opt_in() -> None:
    cap = ClaudeMem(url=HOSTED_MCP_URL)
    toolset = cap.get_toolset()
    assert isinstance(toolset, MCPToolset)
    assert cap.get_native_tools() == []

    native_cap = ClaudeMem(url=HOSTED_MCP_URL, native=True)
    native_tools = native_cap.get_native_tools()
    assert len(native_tools) == 1
    assert getattr(native_tools[0], 'url', None) == HOSTED_MCP_URL


def test_invalid_url_and_native_without_url_raise_user_error() -> None:
    with pytest.raises(UserError):
        ClaudeMem(url='ftp://example.com/mcp')

    with pytest.raises(UserError):
        ClaudeMem(native=True)


def test_custom_toolset_runs_with_test_model_and_filters() -> None:
    fake_mem = FunctionToolset[Any]()

    @fake_mem.tool_plain
    def search(query: str) -> str:
        return f'hit:{query}'

    @fake_mem.tool_plain
    def save_observation(text: str) -> str:
        return f'saved:{text}'

    cap = ClaudeMem(
        toolset=fake_mem,
        allowed_tools=['search'],
        tool_prefix='cmem',
    )
    model = TestModel()
    agent = Agent(model, capabilities=[cap])
    result = agent.run_sync('What cache did we pick?')

    assert model.last_model_request_parameters is not None
    tool_names = [t.name for t in model.last_model_request_parameters.function_tools]
    assert tool_names == ['cmem_search']

    first_request = result.all_messages()[0]
    assert isinstance(first_request, ModelRequest)
    assert first_request.instructions == DEFAULT_INSTRUCTIONS


def test_suppress_instructions() -> None:
    fake_mem = FunctionToolset[Any]()

    @fake_mem.tool_plain
    def search(query: str) -> str:
        return query

    cap = ClaudeMem(toolset=fake_mem, add_instructions=False)
    assert cap.get_instructions() is None

    agent = Agent(TestModel(), capabilities=[cap])
    result = agent.run_sync('hello')
    first_request = result.all_messages()[0]
    assert isinstance(first_request, ModelRequest)
    assert first_request.instructions is None


def test_from_spec_roundtrip() -> None:
    spec = AgentSpec(
        model='test',
        capabilities=[
            CapabilitySpec(
                name='ClaudeMem',
                arguments={
                    'url': HOSTED_MCP_URL,
                    'allowed_tools': ['search', 'timeline'],
                    'tool_prefix': 'mem',
                },
            )
        ],
    )
    agent = Agent.from_spec(spec, custom_capability_types=[ClaudeMem])
    assert agent is not None


def test_create_claude_mem_toolset_helper() -> None:
    toolset = create_claude_mem_toolset(tool_prefix='mem', allowed_tools=['search'])
    assert toolset is not None


def test_entry_point_registered() -> None:
    from importlib.metadata import entry_points

    eps = entry_points(group='pydantic_ai.capabilities')
    matched = [ep for ep in eps if ep.name == 'ClaudeMem']
    assert len(matched) == 1
    assert matched[0].load() is ClaudeMem
