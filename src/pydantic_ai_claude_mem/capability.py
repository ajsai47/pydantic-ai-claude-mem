"""Claude-Mem capability and MCP toolset wrapper for Pydantic AI."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from pydantic_ai.capabilities import MCP, AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentNativeTool
from pydantic_ai.toolsets import AbstractToolset

DEFAULT_COMMAND = 'npx'
DEFAULT_PACKAGE = 'claude-mem@17.18.1'
HOSTED_MCP_URL = 'https://cmem.ai/api/mcp'

DEFAULT_INSTRUCTIONS = (
    'Use Claude-Mem MCP tools to recall prior decisions, architectural context, and past '
    'observations before answering historical or cross-session questions, and store durable '
    'facts when the user asks you to remember them.'
)


def _validate_http_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise UserError(f'ClaudeMem(url={url!r}) must be an http(s):// URL.')


def _build_mcp_capability(
    *,
    url: str | None,
    command: str,
    package: str,
    args: Sequence[str] | None,
    env: dict[str, str] | None,
    id: str | None,
    allowed_tools: list[str] | None,
    tool_prefix: str | bool | None,
    include_instructions: bool,
    native: bool,
    defer_loading: bool,
    toolset: AbstractToolset[Any] | None,
) -> MCP[Any]:
    if toolset is not None:
        return MCP(
            url=url,
            native=native,
            local=toolset,
            id=id,
            allowed_tools=allowed_tools,
            tool_prefix=tool_prefix,
            include_instructions=include_instructions,
            defer_loading=defer_loading,
        )

    if url is not None:
        _validate_http_url(url)
        return MCP(
            url=url,
            native=native,
            id=id,
            allowed_tools=allowed_tools,
            tool_prefix=tool_prefix,
            include_instructions=include_instructions,
            defer_loading=defer_loading,
        )

    if native:
        raise UserError(
            'ClaudeMem(native=True) requires `url=` (for example HOSTED_MCP_URL='
            f'{HOSTED_MCP_URL!r}); local stdio mode runs locally via `npx`.'
        )

    from fastmcp.client.transports import StdioTransport
    from pydantic_ai.mcp import MCPToolset

    resolved_args = list(args) if args is not None else ['-y', package, 'mcp']
    transport = StdioTransport(command=command, args=resolved_args, env=env)
    local_toolset: MCPToolset[Any] = MCPToolset(
        transport,
        include_instructions=include_instructions,
        id=id,
    )
    return MCP(
        local=local_toolset,
        id=id,
        allowed_tools=allowed_tools,
        tool_prefix=tool_prefix,
        include_instructions=include_instructions,
        defer_loading=defer_loading,
    )


def create_claude_mem_toolset(
    *,
    url: str | None = None,
    command: str = DEFAULT_COMMAND,
    package: str = DEFAULT_PACKAGE,
    args: Sequence[str] | None = None,
    env: dict[str, str] | None = None,
    id: str | None = 'claude_mem',
    allowed_tools: list[str] | None = None,
    tool_prefix: str | bool | None = None,
    include_instructions: bool = True,
) -> AbstractToolset[Any]:
    """Build an opt-in Pydantic AI toolset connected to Claude-Mem over MCP.

    Defaults to local stdio (`npx -y claude-mem@17.18.1 mcp`). Pass `url=HOSTED_MCP_URL`
    (`https://cmem.ai/api/mcp`) for hosted Streamable HTTP with OAuth 2.1.
    """
    mcp_cap = _build_mcp_capability(
        url=url,
        command=command,
        package=package,
        args=args,
        env=env,
        id=id,
        allowed_tools=allowed_tools,
        tool_prefix=tool_prefix,
        include_instructions=include_instructions,
        native=False,
        defer_loading=False,
        toolset=None,
    )
    built = mcp_cap.get_toolset()
    assert built is not None
    return built


@dataclass
class ClaudeMem(AbstractCapability[Any]):
    """Cross-session persistent memory capability backed by Claude-Mem over MCP.

    Connects either to a local stdio server (`npx -y claude-mem@17.18.1 mcp`, default)
    or to the hosted Streamable-HTTP OAuth 2.1 endpoint (`https://cmem.ai/api/mcp`).
    Nothing is spawned or connected until an agent run opens its toolsets.
    """

    url: str | None = None
    command: str = DEFAULT_COMMAND
    package: str = DEFAULT_PACKAGE
    args: list[str] | None = None
    env: dict[str, str] | None = None
    allowed_tools: list[str] | None = None
    tool_prefix: str | bool | None = None
    include_instructions: bool = True
    add_instructions: bool = True
    instructions: str | None = None
    native: bool = False
    toolset: AbstractToolset[Any] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.id is None and not self.defer_loading and self.url is None:
            self.id = 'claude_mem'
        if self.url is not None:
            _validate_http_url(self.url)
        elif self.native:
            raise UserError(
                'ClaudeMem(native=True) requires `url=` (for example HOSTED_MCP_URL='
                f'{HOSTED_MCP_URL!r}).'
            )

    @classmethod
    def get_serialization_name(cls) -> str:
        return 'ClaudeMem'

    @classmethod
    def from_spec(
        cls,
        *,
        url: str | None = None,
        command: str = DEFAULT_COMMAND,
        package: str = DEFAULT_PACKAGE,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        allowed_tools: list[str] | None = None,
        tool_prefix: str | bool | None = None,
        include_instructions: bool = True,
        add_instructions: bool = True,
        instructions: str | None = None,
        native: bool = False,
        id: str | None = None,
        defer_loading: bool = False,
    ) -> ClaudeMem:
        """Construct `ClaudeMem` from JSON/YAML-serializable agent spec fields."""
        return cls(
            url=url,
            command=command,
            package=package,
            args=args,
            env=env,
            allowed_tools=allowed_tools,
            tool_prefix=tool_prefix,
            include_instructions=include_instructions,
            add_instructions=add_instructions,
            instructions=instructions,
            native=native,
            id=id,
            defer_loading=defer_loading,
        )

    def _mcp_capability(self) -> MCP[Any]:
        return _build_mcp_capability(
            url=self.url,
            command=self.command,
            package=self.package,
            args=self.args,
            env=self.env,
            id=self.id,
            allowed_tools=self.allowed_tools,
            tool_prefix=self.tool_prefix,
            include_instructions=self.include_instructions,
            native=self.native,
            defer_loading=self.defer_loading,
            toolset=self.toolset,
        )

    def get_instructions(self) -> str | None:
        if not self.add_instructions:
            return None
        return self.instructions if self.instructions is not None else DEFAULT_INSTRUCTIONS

    def get_native_tools(self) -> Sequence[AgentNativeTool[Any]]:
        if self.url is None or not self.native:
            return []
        return self._mcp_capability().get_native_tools()

    def get_toolset(self) -> AbstractToolset[Any] | None:
        return self._mcp_capability().get_toolset()
