"""
Tool Registry — deterministic JSON-in / JSON-out tool wrappers.

Every tool:
  • Accepts a structured dict (JSON-serializable)
  • Returns a structured dict (JSON-serializable)
  • Validates inputs
  • Handles errors with standardized error responses
  • Is fully deterministic — no LLM dependency
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolResult:
    """Standardized tool output."""

    success: bool
    data: dict[str, Any] | None = None
    error: str | None = None
    tool_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "tool_name": self.tool_name,
            "data": self.data,
            "error": self.error,
        }


@dataclass
class ToolDefinition:
    """Metadata for a registered tool."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema for parameters
    handler: Callable[[dict], ToolResult]

    def to_schema(self) -> dict[str, Any]:
        """Return JSON-Schema-style definition (for MCP / agent discovery)."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """
    Central registry for all quant tools.

    Tools are registered once and can be discovered, listed, and invoked
    by agents, the API layer, or the MCP server.
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        """Register a tool."""
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition:
        """Get a tool by name."""
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' not found. Available: {list(self._tools.keys())}")
        return self._tools[name]

    def list_tools(self) -> list[dict[str, Any]]:
        """Return schemas for all registered tools."""
        return [t.to_schema() for t in self._tools.values()]

    def invoke(self, tool_name: str, params: dict[str, Any]) -> ToolResult:
        """Invoke a tool by name with the given parameters."""
        try:
            tool = self.get(tool_name)
            result = tool.handler(params)
            result.tool_name = tool_name
            return result
        except KeyError as e:
            return ToolResult(success=False, error=str(e), tool_name=tool_name)
        except Exception as e:
            return ToolResult(
                success=False,
                error=f"{type(e).__name__}: {e}",
                tool_name=tool_name,
            )

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())
