"""Typed tool execution boundary shared by the agent loop and MCP tools.

The package splits the contract into three modules:

  * ``contracts`` — the typed interfaces (ToolSpec / ToolResult / strict
    argument models / bounded JSON Schema validation)
  * ``registry`` — the built-in tool registry and remote-tool spec adapter
  * ``executor`` — the execution boundary: planning, quotas, memoization,
    side-effect deduplication and bounded concurrency
"""
