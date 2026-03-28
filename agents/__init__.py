"""
Agent layer — LangGraph-based multi-agent orchestration.

Design principles:
  • Agents MUST NOT compute financial values directly.
  • All computation happens through deterministic tools via the ToolRegistry.
  • LangGraph StateGraph manages workflow, routing, and state.
  • LLM handles intent classification and natural-language response generation.
"""

from __future__ import annotations

import logging
import operator
from typing import Any, Annotated, TypedDict, Sequence

from langchain_core.messages import BaseMessage

logger = logging.getLogger(__name__)


# ── LangGraph State Schema ──────────────────────────────────────


class AgentState(TypedDict, total=False):
    """Shared state flowing through the LangGraph orchestrator.

    Fields
    ------
    messages : list[BaseMessage]
        LangChain message history (for the conversational agent path).
    user_query : str
        Original natural-language query.
    tickers : list[str]
        Ticker symbols for the portfolio.
    weights : list[float]
        Portfolio weights corresponding to tickers.
    parameters : dict[str, Any]
        Extra parameters (start, end, confidence, benchmark, etc.).
    next_agents : list[str]
        Agent(s) the router decided to invoke.
    agent_outputs : Annotated[dict[str, Any], operator.or_]
        Accumulated outputs from each agent node, keyed by agent name.
        Uses merge (|) operator so parallel agents don't overwrite each other.
    tool_calls_log : list[dict]
        Log of all tool invocations across the graph execution.
    cycles : int
        Number of orchestration cycles completed.
    consensus_reached : bool
        Whether agent consensus was reached.
    final_answer : dict[str, Any]
        Merged final answer after consensus.
    error : str | None
        Top-level error message if the pipeline failed.
    """
    messages: Annotated[Sequence[BaseMessage], operator.add]
    user_query: str
    tickers: list[str]
    weights: list[float]
    parameters: dict[str, Any]
    next_agents: list[str]
    agent_outputs: dict[str, Any]
    tool_calls_log: list[dict]
    cycles: int
    consensus_reached: bool
    final_answer: dict[str, Any]
    error: str | None
