# pydantic-ai-claude-mem

Cross-session persistent memory capability and MCP toolset for [Pydantic AI](https://ai.pydantic.dev/), powered by [Claude-Mem](https://github.com/thedotmack/claude-mem).

While Pydantic AI Harness's built-in `Memory` provides a workspace-scoped Markdown notebook, `ClaudeMem` connects agents over MCP to Claude-Mem's hybrid semantic + FTS5 + decision-chain retrieval so agents remember past decisions, observations, and context across runs and workspaces without loading everything into every prompt.

## Install

```bash
pip install pydantic-ai-claude-mem
```

## Quick Start (Opt-in Local Stdio)

By default, `ClaudeMem()` configures a local stdio MCP server running `npx -y claude-mem@17.18.1 mcp`. Nothing is started until an agent run opens its toolsets. No API keys are required.

```python
from pydantic_ai import Agent
from pydantic_ai_claude_mem import ClaudeMem

agent = Agent(
    'openai:gpt-4o',
    capabilities=[ClaudeMem()],
)
```

## Hosted Streamable HTTP (OAuth 2.1)

To use the hosted Claude-Mem MCP endpoint (PKCE + Dynamic Client Registration, no static API keys required):

```python
from pydantic_ai import Agent
from pydantic_ai_claude_mem import HOSTED_MCP_URL, ClaudeMem

agent = Agent(
    'openai:gpt-4o',
    capabilities=[ClaudeMem(url=HOSTED_MCP_URL)],  # https://cmem.ai/api/mcp
)
```

## Agent Specs & Toolset Access

`ClaudeMem` registers under the `pydantic_ai.capabilities` entry point group and implements `from_spec`:

```python
from pydantic_ai import Agent
from pydantic_ai_claude_mem import ClaudeMem

agent = Agent.from_file('agent.yaml', custom_capability_types=[ClaudeMem])
```

Or extract the lower-level `AbstractToolset` directly:

```python
toolset = ClaudeMem().get_toolset()
```

## Benchmark Notes

On the sealed `gemini-2.5-flash` held-out long-history benchmark (`seed=20261222`, 256 unseen notes across 4 paired workspaces, 72 unseen questions), Claude-Mem Hybrid (BGE + FTS5 + decision-chain retrieval) ranked **#1 overall at 60/72 (83.3%)** with `87.5% Ret@k`, `65.3% Pure%`, `12/12` prior-decision recall, and `12/12` workspace isolation (`10,975` prompt tokens). Note that `pipecat_mem0` in that comparison is a vector-only retrieval proxy without write-time LLM consolidation, `opencode_static`/`gemini_static` model a shared monorepo root file, and `ms` timings measure index lookup excluding query-embedding time.

## Links

- Claude-Mem upstream: https://github.com/thedotmack/claude-mem
- Adapter repository: https://github.com/ajsai47/pydantic-ai-claude-mem
