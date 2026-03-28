"""
MCP Server — Model Context Protocol tool exposure.

Exposes the tool registry via MCP-compatible endpoints for external clients.
Supports:
  • Tool discovery
  • JSON schema exposure
  • Session management (per-session isolation)
  • Tool invocation
  • Rate limiting
  • Logging
"""

from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from tools import ToolRegistry, ToolResult

logger = logging.getLogger(__name__)

# ── Rate Limiter ────────────────────────────────────────────────


class RateLimiter:
    """Simple sliding-window rate limiter per session."""

    def __init__(self, max_calls: int = 60, window_seconds: int = 60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._calls: dict[str, list[float]] = defaultdict(list)

    def allow(self, session_id: str) -> bool:
        now = time.time()
        calls = self._calls[session_id]
        # Remove expired entries
        self._calls[session_id] = [t for t in calls if now - t < self.window_seconds]
        if len(self._calls[session_id]) >= self.max_calls:
            return False
        self._calls[session_id].append(now)
        return True


# ── Session Manager ─────────────────────────────────────────────


@dataclass
class MCPSession:
    """Isolated MCP session state."""

    session_id: str
    created_at: float = field(default_factory=time.time)
    call_log: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def log_call(self, tool_name: str, params: dict, result: ToolResult) -> None:
        self.call_log.append({
            "timestamp": time.time(),
            "tool_name": tool_name,
            "params": params,
            "success": result.success,
            "error": result.error,
        })


class SessionManager:
    """Manages isolated MCP sessions."""

    def __init__(self):
        self._sessions: dict[str, MCPSession] = {}

    def create_session(self) -> MCPSession:
        session_id = str(uuid.uuid4())
        session = MCPSession(session_id=session_id)
        self._sessions[session_id] = session
        logger.info("MCP session created: %s", session_id)
        return session

    def get_session(self, session_id: str) -> MCPSession | None:
        return self._sessions.get(session_id)

    def destroy_session(self, session_id: str) -> bool:
        if session_id in self._sessions:
            del self._sessions[session_id]
            logger.info("MCP session destroyed: %s", session_id)
            return True
        return False

    def list_sessions(self) -> list[str]:
        return list(self._sessions.keys())


# ── MCP Server ──────────────────────────────────────────────────


class MCPServer:
    """
    Model Context Protocol server.

    Wraps the ToolRegistry and provides MCP-compatible operations:
      - initialize: create a session
      - tools/list: discover available tools
      - tools/call: invoke a tool
    """

    def __init__(self, registry: ToolRegistry):
        self.registry = registry
        self.session_manager = SessionManager()
        self.rate_limiter = RateLimiter(max_calls=60, window_seconds=60)

    # ── MCP Operations ──────────────────────────────────────────

    def initialize(self) -> dict[str, Any]:
        """Create a new MCP session."""
        session = self.session_manager.create_session()
        return {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {"listChanged": False},
            },
            "serverInfo": {
                "name": "quant-os-mcp",
                "version": "0.1.0",
            },
            "sessionId": session.session_id,
        }

    def list_tools_mcp(self) -> dict[str, Any]:
        """List all tools in MCP format."""
        tools = []
        for tool_schema in self.registry.list_tools():
            tools.append({
                "name": tool_schema["name"],
                "description": tool_schema["description"],
                "inputSchema": tool_schema["parameters"],
            })
        return {"tools": tools}

    def call_tool(
        self,
        session_id: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Invoke a tool within a session.

        Enforces rate limiting and session isolation.
        """
        # Validate session
        session = self.session_manager.get_session(session_id)
        if session is None:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"Invalid session: {session_id}"}],
            }

        # Rate limit
        if not self.rate_limiter.allow(session_id):
            return {
                "isError": True,
                "content": [{"type": "text", "text": "Rate limit exceeded. Try again later."}],
            }

        # Invoke tool
        result = self.registry.invoke(tool_name, arguments)
        session.log_call(tool_name, arguments, result)

        if result.success:
            return {
                "isError": False,
                "content": [
                    {
                        "type": "text",
                        "text": str(result.data),
                    }
                ],
            }
        else:
            return {
                "isError": True,
                "content": [
                    {
                        "type": "text",
                        "text": result.error or "Unknown error",
                    }
                ],
            }

    def get_session_log(self, session_id: str) -> list[dict[str, Any]]:
        """Get the call log for a session."""
        session = self.session_manager.get_session(session_id)
        if session is None:
            return []
        return session.call_log
