"""
MCP API routes — FastAPI router exposing MCP protocol endpoints.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from tools.registry import default_registry
from mcp_server import MCPServer

router = APIRouter(prefix="/mcp", tags=["MCP"])

mcp = MCPServer(default_registry)


# ── Request models ──────────────────────────────────────────────


class MCPToolCallRequest(BaseModel):
    session_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


# ── Endpoints ───────────────────────────────────────────────────


@router.post("/initialize")
async def mcp_initialize():
    """Create a new MCP session."""
    return mcp.initialize()


@router.get("/tools/list")
async def mcp_list_tools():
    """List all available tools in MCP format."""
    return mcp.list_tools_mcp()


@router.post("/tools/call")
async def mcp_call_tool(request: MCPToolCallRequest):
    """Invoke a tool within an MCP session."""
    return mcp.call_tool(request.session_id, request.tool_name, request.arguments)


@router.get("/sessions")
async def mcp_list_sessions():
    """List active MCP sessions."""
    return {"sessions": mcp.session_manager.list_sessions()}


@router.get("/sessions/{session_id}/log")
async def mcp_session_log(session_id: str):
    """Get call log for a session."""
    log = mcp.get_session_log(session_id)
    if log is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "log": log}


@router.delete("/sessions/{session_id}")
async def mcp_destroy_session(session_id: str):
    """Destroy an MCP session."""
    if mcp.session_manager.destroy_session(session_id):
        return {"status": "destroyed", "session_id": session_id}
    raise HTTPException(status_code=404, detail="Session not found")
