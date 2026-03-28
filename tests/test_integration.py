"""
Integration tests — tool registry, orchestrator (LangGraph), and MCP.
"""

import numpy as np
import pytest
from tools.registry import default_registry, create_registry
from agents.orchestrator import Orchestrator
from mcp_server import MCPServer


# ── Synthetic fixtures ──────────────────────────────────────────

@pytest.fixture
def registry():
    return create_registry()


@pytest.fixture
def orchestrator(registry):
    return Orchestrator(registry)


@pytest.fixture
def mcp_server(registry):
    return MCPServer(registry)


# ── Tool Registry Tests ─────────────────────────────────────────

class TestToolRegistry:
    def test_all_tools_registered(self):
        names = default_registry.tool_names
        assert "list_available_funds" in names
        assert "ingest_fund" in names
        assert "get_fund_holdings" in names
        assert "get_fund_portfolio" in names
        assert "search_ticker_across_funds" in names
        assert "validate_portfolio" in names
        assert "get_live_prices" in names
        assert "get_esg_data" in names
        assert "plot_price_history" in names
        assert "plot_portfolio_performance" in names
        assert "gsq_session_status" in names
        assert "gsq_timeseries_analytics" in names
        assert "gsq_portfolio_analytics" in names
        assert "gsq_macro_overlay" in names
        assert len(names) == len(set(names))
        assert len(names) >= 15

    def test_list_tools_returns_schemas(self):
        tools = default_registry.list_tools()
        assert len(tools) == len(default_registry.tool_names)
        for t in tools:
            assert "name" in t
            assert "description" in t
            assert "parameters" in t

    def test_invoke_unknown_tool(self):
        result = default_registry.invoke("nonexistent_tool", {})
        assert not result.success

    def test_gsq_session_status_no_params(self):
        result = default_registry.invoke("gsq_session_status", {})
        assert result.success
        assert "mode" in result.data


# ── Orchestrator Tests (LangGraph) ──────────────────────────────

class TestOrchestrator:
    def test_orchestrator_constructs(self, orchestrator):
        """Orchestrator creates and compiles the LangGraph state graph."""
        assert orchestrator._graph is not None

    def test_run_returns_result_dict(self, orchestrator):
        """Orchestrator.run() returns a dict with the expected keys."""
        result = orchestrator.run(
            query="list available crises",
            tickers=["AAPL"],
            weights=[1.0],
        )
        assert isinstance(result, dict)
        assert "query" in result
        assert "consensus_reached" in result
        assert "cycles_used" in result
        assert "final_answer" in result
        assert "agents" in result
        assert "log" in result

    def test_run_with_empty_tickers(self, orchestrator):
        """Orchestrator handles empty tickers gracefully."""
        result = orchestrator.run(
            query="portfolio overview",
            tickers=[],
            weights=[],
        )
        assert isinstance(result, dict)
        assert result["cycles_used"] > 0


# ── MCP Server Tests ────────────────────────────────────────────

class TestMCPServer:
    def test_initialize(self, mcp_server):
        resp = mcp_server.initialize()
        assert "sessionId" in resp
        assert resp["serverInfo"]["name"] == "quant-os-mcp"

    def test_list_tools(self, mcp_server):
        resp = mcp_server.list_tools_mcp()
        assert len(resp["tools"]) == len(default_registry.tool_names)
        for t in resp["tools"]:
            assert "name" in t
            assert "inputSchema" in t

    def test_call_tool_valid_session(self, mcp_server):
        session = mcp_server.initialize()
        sid = session["sessionId"]
        resp = mcp_server.call_tool(sid, "list_available_funds", {})
        assert not resp["isError"]

    def test_call_tool_invalid_session(self, mcp_server):
        resp = mcp_server.call_tool("invalid-session-id", "list_available_funds", {})
        assert resp["isError"]

    def test_session_isolation(self, mcp_server):
        s1 = mcp_server.initialize()
        s2 = mcp_server.initialize()
        mcp_server.call_tool(s1["sessionId"], "list_available_funds", {})
        log1 = mcp_server.get_session_log(s1["sessionId"])
        log2 = mcp_server.get_session_log(s2["sessionId"])
        assert len(log1) == 1
        assert len(log2) == 0

    def test_rate_limiting(self, mcp_server):
        mcp_server.rate_limiter.max_calls = 2  # set low for test
        session = mcp_server.initialize()
        sid = session["sessionId"]
        mcp_server.call_tool(sid, "list_available_funds", {})
        mcp_server.call_tool(sid, "list_available_funds", {})
        resp = mcp_server.call_tool(sid, "list_available_funds", {})
        assert resp["isError"]
        assert "Rate limit" in resp["content"][0]["text"]
