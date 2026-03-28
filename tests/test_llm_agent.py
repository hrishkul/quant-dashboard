"""
LLM Agent tests — mocked LangGraph agent, no network or API key required.

Tests ConversationalAgent.chat() covering:
  1. Simple text response (no tool calls)
  2. Single-round tool calling
  3. Multi-round tool calling
  4. Conversation history forwarding
  5. max_tool_rounds exhaustion
  6. Tool invocation error handling
  7. Response structure validation
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from tools import ToolRegistry, ToolDefinition, ToolResult


# ── Fixtures ────────────────────────────────────────────────────


def _dummy_handler(params: dict) -> ToolResult:
    """A simple echo tool that returns the params it received."""
    return ToolResult(success=True, data={"echo": params})


def _failing_handler(params: dict) -> ToolResult:
    """A tool that always fails."""
    return ToolResult(success=False, error="Simulated tool failure")


@pytest.fixture
def registry() -> ToolRegistry:
    """Minimal registry with a dummy and a failing tool."""
    reg = ToolRegistry()
    reg.register(ToolDefinition(
        name="echo_tool",
        description="Echoes parameters back.",
        parameters={
            "type": "object",
            "properties": {
                "input": {"type": "string", "description": "Value to echo"},
            },
        },
        handler=_dummy_handler,
    ))
    reg.register(ToolDefinition(
        name="failing_tool",
        description="Always fails.",
        parameters={"type": "object", "properties": {}},
        handler=_failing_handler,
    ))
    return reg


# ── Mock helpers for LangGraph agent ───────────────────────────


def _make_mock_graph(responses: list):
    """Create a mock compiled graph that returns predefined responses.

    Each response should be a dict with a 'messages' key containing
    the complete message history the graph would produce.
    """
    mock_graph = MagicMock()
    if len(responses) == 1:
        mock_graph.invoke.return_value = responses[0]
    else:
        mock_graph.invoke.side_effect = responses
    return mock_graph


@pytest.fixture
def agent(registry):
    """Create a ConversationalAgent with mocked LangGraph internals."""
    with patch("agents.llm_agent.settings") as mock_settings:
        mock_settings.OPENAI_API_KEY = "test-key-not-real"
        mock_settings.OPENAI_MODEL = "gpt-4.1-mini"

        with patch("agents.llm_agent.ChatOpenAI"):
            with patch("agents.llm_agent._build_langchain_tools", return_value=[]):
                with patch("agents.llm_agent.ToolNode"):
                    with patch("agents.llm_agent._build_chat_graph") as mock_build:
                        # Default: return a compilable mock graph
                        mock_build.return_value = MagicMock()
                        from agents.llm_agent import ConversationalAgent
                        a = ConversationalAgent(registry)
                        yield a


# ── Tests ───────────────────────────────────────────────────────


class TestLLMAgentChat:
    """Tests for ConversationalAgent.chat() with mocked LangGraph."""

    def test_simple_response_no_tools(self, agent):
        """LLM returns text directly — no tool calls made."""
        from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

        agent._graph.invoke.return_value = {
            "messages": [
                SystemMessage(content="system"),
                HumanMessage(content="Hi there"),
                AIMessage(content="Hello! How can I help you today?"),
            ]
        }

        result = agent.chat("Hi there")

        assert result["response"] == "Hello! How can I help you today?"
        assert result["tool_calls"] == []
        assert result["tool_results"] == []

    def test_single_tool_call_round(self, agent):
        """LLM calls one tool, gets result, then gives final answer."""
        from langchain_core.messages import (
            SystemMessage, HumanMessage, AIMessage, ToolMessage,
        )

        # Simulate: AI calls tool → tool result → AI final response
        agent._graph.invoke.return_value = {
            "messages": [
                SystemMessage(content="system"),
                HumanMessage(content="Echo hello"),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "echo_tool", "args": {"input": "hello"}, "id": "call_1"}],
                ),
                ToolMessage(
                    content=json.dumps({"success": True, "data": {"echo": {"input": "hello"}}}),
                    tool_call_id="call_1",
                ),
                AIMessage(content="The echo returned: hello"),
            ]
        }

        result = agent.chat("Echo hello for me")

        assert result["response"] == "The echo returned: hello"
        assert len(result["tool_calls"]) == 1
        assert result["tool_calls"][0]["tool_name"] == "echo_tool"
        assert result["tool_calls"][0]["arguments"] == {"input": "hello"}
        assert len(result["tool_results"]) == 1
        assert result["tool_results"][0]["success"] is True

    def test_multi_round_tool_calls(self, agent):
        """LLM calls tools across two consecutive rounds."""
        from langchain_core.messages import (
            SystemMessage, HumanMessage, AIMessage, ToolMessage,
        )

        agent._graph.invoke.return_value = {
            "messages": [
                SystemMessage(content="system"),
                HumanMessage(content="Do two things"),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "echo_tool", "args": {"input": "first"}, "id": "call_1"}],
                ),
                ToolMessage(
                    content=json.dumps({"success": True, "data": {"echo": {"input": "first"}}}),
                    tool_call_id="call_1",
                ),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "echo_tool", "args": {"input": "second"}, "id": "call_2"}],
                ),
                ToolMessage(
                    content=json.dumps({"success": True, "data": {"echo": {"input": "second"}}}),
                    tool_call_id="call_2",
                ),
                AIMessage(content="Done with both calls."),
            ]
        }

        result = agent.chat("Do two things")

        assert result["response"] == "Done with both calls."
        assert len(result["tool_calls"]) == 2
        assert result["tool_calls"][0]["round"] == 1
        assert result["tool_calls"][1]["round"] == 2

    def test_conversation_history_forwarded(self, agent):
        """Previous conversation messages are included in the graph input."""
        from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

        agent._graph.invoke.return_value = {
            "messages": [
                SystemMessage(content="system"),
                HumanMessage(content="What is VaR?"),
                AIMessage(content="VaR is Value at Risk..."),
                HumanMessage(content="Tell me more"),
                AIMessage(content="Based on our earlier discussion..."),
            ]
        }

        history = [
            {"role": "user", "content": "What is VaR?"},
            {"role": "assistant", "content": "VaR is Value at Risk..."},
        ]
        result = agent.chat("Tell me more", conversation_history=history)

        assert result["response"] == "Based on our earlier discussion..."
        # Verify the messages passed to the graph include history
        call_args = agent._graph.invoke.call_args
        messages = call_args[0][0]["messages"]
        assert messages[0].content  # system prompt
        assert messages[1].content == "What is VaR?"  # history
        assert messages[2].content == "VaR is Value at Risk..."  # history
        assert messages[3].content == "Tell me more"  # current

    def test_tool_invocation_error(self, agent):
        """When a tool returns an error, it's recorded in results."""
        from langchain_core.messages import (
            SystemMessage, HumanMessage, AIMessage, ToolMessage,
        )

        agent._graph.invoke.return_value = {
            "messages": [
                SystemMessage(content="system"),
                HumanMessage(content="Try the failing tool"),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "failing_tool", "args": {}, "id": "call_err"}],
                ),
                ToolMessage(
                    content=json.dumps({"success": False, "error": "Simulated tool failure"}),
                    tool_call_id="call_err",
                ),
                AIMessage(content="The tool failed, let me try something else."),
            ]
        }

        result = agent.chat("Try the failing tool")

        assert result["response"] == "The tool failed, let me try something else."
        assert len(result["tool_results"]) == 1
        assert result["tool_results"][0]["success"] is False
        assert "Simulated tool failure" in result["tool_results"][0]["error"]

    def test_response_structure_always_valid(self, agent):
        """Return dict always has 'response', 'tool_calls', 'tool_results' keys."""
        from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

        # Test with no tools
        agent._graph.invoke.return_value = {
            "messages": [
                SystemMessage(content="system"),
                HumanMessage(content="Simple message"),
                AIMessage(content="OK"),
            ]
        }
        result = agent.chat("Simple message")
        assert set(result.keys()) == {"response", "tool_calls", "tool_results"}
        assert isinstance(result["response"], str)
        assert isinstance(result["tool_calls"], list)
        assert isinstance(result["tool_results"], list)

    def test_graph_exception_returns_error_response(self, agent):
        """When the graph raises an exception, chat() returns an error message."""
        agent._graph.invoke.side_effect = RuntimeError("Graph exploded")

        result = agent.chat("This should fail gracefully")

        assert "error" in result["response"].lower() or "Graph exploded" in result["response"]
        assert result["tool_calls"] == []
        assert result["tool_results"] == []
