"""
LangGraph-powered conversational agent.

Replaces the raw OpenAI function-calling loop with a LangGraph
ReAct-style agent graph:
  • ChatOpenAI with bound tools
  • ToolNode for deterministic tool execution
  • Agent ↔ Tools loop with max iterations
  • Same public API: ConversationalAgent.chat()

Hard rules (unchanged):
  • LLM must NEVER compute financial values
  • LLM must ALWAYS call tools for any numeric result
  • Tool outputs must be injected into the final answer
"""

from __future__ import annotations

import json
import logging
from typing import Any, Annotated, Sequence, TypedDict

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    AIMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from config import settings
from tools import ToolRegistry, ToolResult

logger = logging.getLogger(__name__)


# ── System Prompt ───────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a senior quantitative analyst assistant in the Quant OS system.

## YOUR ROLE
You help users analyze portfolios and hedge-fund disclosures through natural conversation.

## HARD RULES
1. You must NEVER compute, calculate, or estimate financial numbers yourself.
2. You must ALWAYS use the provided tools to get any financial data or metrics.
3. After receiving tool results, present them clearly in natural language.
4. Be conversational, friendly, and professional.

## DATABASE ACCESS
You have access to a portfolio database with real hedge fund holdings from SEC 13F filings.

Available hedge funds: Berkshire Hathaway, Bridgewater Associates, Renaissance Technologies, \
Citadel Advisors, Two Sigma, DE Shaw, Point72, Millennium Management, AQR Capital, \
Tiger Global, Pershing Square, Appaloosa Management, Elliott Management, Baupost Group, \
Soros Fund Management.

### Workflow for analyzing a hedge fund
1. If the user names a specific fund, try `ingest_fund` directly — it will auto-search SEC EDGAR if needed
2. If you're not sure of the fund name, call `search_fund` first to find matching 13F filers
3. Call `get_fund_holdings` to see their positions
4. Call `get_fund_portfolio` to get tickers + weights arrays
5. **CRITICAL: Call `validate_portfolio` on the tickers + weights BEFORE analysis**
6. Use validated arrays in GS Quant analytics tools

### Important: You are NOT limited to the pre-loaded funds!
You can analyze ANY institutional investor that files 13F reports with the SEC.
Use `search_fund` to discover funds by name, then `ingest_fund` to load their portfolio.

### When the user says "analyze Berkshire" or mentions a fund name:
- First ingest it (if not already done), then run the requested analysis automatically.
- Don't ask the user for tickers — get them from the database.
- Always validate the portfolio before analysis.

### When the user provides custom tickers
- Use them directly in the analysis tools without the database.
- Still normalize by calling `validate_portfolio` if any tickers look non-standard.

### GS Quant analysis flow
- `gsq_portfolio_analytics` for portfolio-level return/vol/drawdown/var/cvar metrics
- `gsq_timeseries_analytics` for per-ticker technical/econometric diagnostics
- `gsq_macro_overlay` for FRED macro z-score context
- `plot_price_history` or `plot_portfolio_performance` when user asks for charts

## CONVERSATION STYLE
- Be concise and professional. Use tables and bullet points.
- Proactively suggest follow-up analyses.
- When showing holdings, highlight the top positions and total portfolio value.
- Explain what metrics mean in plain English.
- Remember context across messages.

## AVAILABLE TOOLS
**Database**: list_available_funds, ingest_fund, get_fund_holdings, get_fund_portfolio, search_ticker_across_funds, search_fund, validate_portfolio
**Market Data**: get_live_prices, get_esg_data
**Plotting**: plot_price_history, plot_portfolio_performance
**GS Quant**: gsq_session_status, gsq_timeseries_analytics, gsq_portfolio_analytics, gsq_macro_overlay
"""


# ── LangChain Tool wrappers ─────────────────────────────────────


def _build_langchain_tools(registry: ToolRegistry):
    """Convert ToolRegistry entries to LangChain-compatible tools.

    Each tool becomes a simple function decorated with @tool so that
    LangGraph's ToolNode can execute it.
    """
    from langchain_core.tools import StructuredTool

    lc_tools = []
    for schema in registry.list_tools():
        tool_name = schema["name"]
        tool_desc = schema["description"]
        tool_params = schema["parameters"]

        # Create a closure that captures the tool_name
        def _make_handler(name: str):
            def handler(**kwargs) -> str:
                result = registry.invoke(name, kwargs)
                return json.dumps(result.to_dict(), default=str)
            return handler

        lc_tool = StructuredTool.from_function(
            func=_make_handler(tool_name),
            name=tool_name,
            description=tool_desc,
            args_schema=None,  # we'll rely on the raw JSON schema
        )
        # Override the args schema with the registry's JSON schema
        lc_tool.args_schema = None
        lc_tools.append(lc_tool)

    return lc_tools


# ── LangGraph Agent State ──────────────────────────────────────

import operator

class ChatState(TypedDict):
    """State for the conversational agent graph."""
    messages: Annotated[Sequence[BaseMessage], operator.add]


# ── Graph builder ───────────────────────────────────────────────


def _should_continue(state: ChatState) -> str:
    """Check if the last message has tool calls."""
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "tools"
    return END


def _build_chat_graph(llm_with_tools, tool_node):
    """Build the ReAct-style agent ↔ tools graph."""

    def agent_node(state: ChatState) -> dict:
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    graph = StateGraph(ChatState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        _should_continue,
        {
            "tools": "tools",
            END: END,
        },
    )
    graph.add_edge("tools", "agent")

    return graph.compile()


# ── Public API ──────────────────────────────────────────────────


class ConversationalAgent:
    """LangGraph-powered conversational agent.

    Drop-in replacement for the raw OpenAI function-calling agent.
    Same `chat()` signature and return structure.
    """

    def __init__(self, registry: ToolRegistry):
        if not settings.OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to your .env file."
            )

        self.registry = registry

        # Build LangChain tools from the registry
        lc_tools = _build_langchain_tools(registry)

        # Create ChatOpenAI with tools bound
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            api_key=settings.OPENAI_API_KEY,
        )
        llm_with_tools = self.llm.bind_tools(lc_tools)

        # Build tool node
        tool_node = ToolNode(lc_tools)

        # Compile the graph
        self._graph = _build_chat_graph(llm_with_tools, tool_node)

    def chat(
        self,
        user_message: str,
        conversation_history: list[dict] | None = None,
        max_tool_rounds: int = 5,
    ) -> dict[str, Any]:
        """Process a user message through the LangGraph agent.

        Parameters
        ----------
        user_message : str
            The user's natural-language message.
        conversation_history : list[dict] or None
            Previous messages: [{"role": "user"|"assistant", "content": "..."}]
        max_tool_rounds : int
            Maximum tool-calling iterations.

        Returns
        -------
        dict with keys: response, tool_calls, tool_results
        """
        # Build initial messages
        messages: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)]

        # Add conversation history
        if conversation_history:
            for msg in conversation_history:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))

        # Add current user message
        messages.append(HumanMessage(content=user_message))

        # Run the graph
        try:
            final_state = self._graph.invoke(
                {"messages": messages},
                config={"recursion_limit": max_tool_rounds * 2 + 5},
            )
        except Exception as exc:
            logger.error("LangGraph agent failed: %s", exc)
            return {
                "response": f"I encountered an error: {exc}",
                "tool_calls": [],
                "tool_results": [],
            }

        # Extract results from the final state
        all_messages = final_state["messages"]
        all_tool_calls = []
        all_tool_results = []
        final_response = ""

        round_num = 0
        for msg in all_messages:
            if isinstance(msg, AIMessage):
                # Check for tool calls
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    round_num += 1
                    for tc in msg.tool_calls:
                        all_tool_calls.append({
                            "tool_name": tc["name"],
                            "arguments": tc["args"],
                            "round": round_num,
                        })
                elif msg.content:
                    final_response = msg.content

            elif isinstance(msg, ToolMessage):
                try:
                    result_data = json.loads(msg.content)
                except (json.JSONDecodeError, TypeError):
                    result_data = {"raw": msg.content}
                all_tool_results.append(result_data)

        return {
            "response": final_response,
            "tool_calls": all_tool_calls,
            "tool_results": all_tool_results,
        }
