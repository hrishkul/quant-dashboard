"""
LangGraph Multi-Agent Orchestrator.

Replaces the rule-based keyword orchestrator with a LangGraph StateGraph:
  • LLM-powered intent classification (router node)
  • Specialized agent nodes (portfolio, risk, optimization, stress)
  • Volatility constraint check (conditional edge)
  • Consensus merge (final node)
  • Max 5 cycles via LangGraph recursion limit
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langgraph.graph import StateGraph, END

from agents import AgentState
from agents.specialized import (
    make_portfolio_node,
    make_risk_node,
    make_optimization_node,
    make_stress_node,
)
from config import settings
from tools import ToolRegistry

logger = logging.getLogger(__name__)

MAX_AGENT_CYCLES = 5


# ── Router node (LLM-powered intent classification) ────────────


def _make_router_node(registry: ToolRegistry):
    """Create the LLM-powered router node.

    If an OpenAI key is available, the router uses GPT to classify intent.
    Otherwise it falls back to lightweight keyword matching so the system
    still works without an API key (tests, offline dev, etc.).
    """

    def _keyword_fallback(query: str) -> list[str]:
        """Deterministic keyword-based fallback router."""
        q = query.lower()
        agents: list[str] = []
        if any(kw in q for kw in ["optim", "sharpe", "allocat", "weight", "rebalance", "risk parity"]):
            agents.append("optimization")
        if any(kw in q for kw in ["risk", "var", "volatil", "beta", "drawdown", "correlation", "exposure"]):
            agents.append("risk")
        if any(kw in q for kw in ["stress", "crisis", "monte carlo", "shock", "replay", "scenario"]):
            agents.append("stress")
        if any(kw in q for kw in ["portfolio", "metric", "return", "perform", "overview"]):
            agents.append("portfolio")
        return agents or ["portfolio"]

    # Try to set up LLM router
    _llm = None
    if settings.OPENAI_API_KEY:
        try:
            from langchain_openai import ChatOpenAI
            _llm = ChatOpenAI(
                model=settings.OPENAI_MODEL,
                api_key=settings.OPENAI_API_KEY,
                temperature=0,
            )
        except Exception as exc:
            logger.warning("LLM router init failed, using keyword fallback: %s", exc)

    ROUTER_PROMPT = """\
You are a financial query classifier. Given a user query about portfolio analysis, classify which specialist agent(s) should handle it.

Available agents:
- "portfolio": portfolio metrics, returns, performance, overview, general portfolio analysis
- "risk": VaR, CVaR, volatility, beta, drawdown, correlation, factor exposure, risk analysis
- "optimization": portfolio optimization, max Sharpe, min variance, risk parity, allocation, rebalancing, weights
- "stress": stress testing, crisis replay, Monte Carlo simulation, custom shocks, scenario analysis

Return ONLY a JSON array of agent names. Example: ["risk", "portfolio"]
If unsure, include "portfolio" as default.

User query: {query}
"""

    def router_node(state: AgentState) -> dict:
        query = state["user_query"]

        if _llm is not None:
            try:
                prompt = ROUTER_PROMPT.format(query=query)
                response = _llm.invoke(prompt)
                content = response.content.strip()
                # Extract JSON array from response
                if "[" in content:
                    json_str = content[content.index("["):content.rindex("]") + 1]
                    agents = json.loads(json_str)
                    if isinstance(agents, list) and all(
                        a in ("portfolio", "risk", "optimization", "stress")
                        for a in agents
                    ):
                        logger.info("LLM router classified: %s → %s", query[:80], agents)
                        return {"next_agents": agents}
                logger.warning("LLM router returned unexpected format: %s — falling back", content)
            except Exception as exc:
                logger.warning("LLM router error: %s — falling back to keywords", exc)

        # Fallback to keywords
        agents = _keyword_fallback(query)
        logger.info("Keyword router classified: %s → %s", query[:80], agents)
        return {"next_agents": agents}

    return router_node


# ── Dispatcher node ─────────────────────────────────────────────


def _make_dispatcher(registry: ToolRegistry):
    """Create a dispatcher that runs the agent nodes selected by the router."""

    _portfolio = make_portfolio_node(registry)
    _risk = make_risk_node(registry)
    _optimization = make_optimization_node(registry)
    _stress = make_stress_node(registry)

    _agent_map = {
        "portfolio": _portfolio,
        "risk": _risk,
        "optimization": _optimization,
        "stress": _stress,
    }

    def dispatcher_node(state: AgentState) -> dict:
        next_agents = state.get("next_agents", ["portfolio"])
        merged_state = dict(state)

        for agent_name in next_agents:
            node_fn = _agent_map.get(agent_name)
            if node_fn is None:
                logger.warning("Unknown agent: %s — skipping", agent_name)
                continue
            try:
                update = node_fn(merged_state)
                # Merge updates into working state
                for key, val in update.items():
                    merged_state[key] = val
            except Exception as exc:
                logger.error("Agent %s failed: %s", agent_name, exc)
                outputs = merged_state.get("agent_outputs", {})
                outputs[agent_name] = {
                    "data": {},
                    "confidence": 0.0,
                    "summary": f"Error: {exc}",
                }
                merged_state["agent_outputs"] = outputs

        cycles = merged_state.get("cycles", 0) + 1
        return {
            "agent_outputs": merged_state.get("agent_outputs", {}),
            "tool_calls_log": merged_state.get("tool_calls_log", []),
            "cycles": cycles,
        }

    return dispatcher_node


# ── Volatility check (conditional edge) ─────────────────────────


def _needs_retry(state: AgentState) -> str:
    """Check if optimization output violates volatility constraint.

    Returns "retry" to loop back through the dispatcher, or "consensus"
    to move to the final merge node.
    """
    params = state.get("parameters", {})
    vol_limit = params.get("max_volatility") or params.get("volatility_limit")
    cycles = state.get("cycles", 0)

    if cycles >= MAX_AGENT_CYCLES:
        return "consensus"

    if vol_limit:
        opt_output = state.get("agent_outputs", {}).get("OptimizationAgent", {})
        opt_data = opt_output.get("data", {})
        opt_vol = opt_data.get("optimal_volatility", 0)
        if opt_vol > vol_limit:
            logger.info(
                "Volatility constraint violated (%.4f > %.4f) — retrying cycle %d",
                opt_vol, vol_limit, cycles,
            )
            return "retry"

    return "consensus"


# ── Consensus node ──────────────────────────────────────────────


def _consensus_node(state: AgentState) -> dict:
    """Merge all agent results into a final answer."""
    outputs = state.get("agent_outputs", {})
    merged: dict[str, Any] = {}

    for agent_name, output in outputs.items():
        if output.get("confidence", 0) > 0.5 and output.get("data"):
            merged[agent_name] = output["data"]

    consensus_reached = any(
        o.get("confidence", 0) > 0.5 for o in outputs.values()
    )

    return {
        "final_answer": merged,
        "consensus_reached": consensus_reached,
    }


# ── Graph builder ───────────────────────────────────────────────


def build_orchestrator_graph(registry: ToolRegistry) -> StateGraph:
    """Build the LangGraph state graph for multi-agent orchestration.

    Graph topology:
        router → dispatcher → vol_check
                               ├── retry → dispatcher (loop)
                               └── consensus → END
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("router", _make_router_node(registry))
    graph.add_node("dispatcher", _make_dispatcher(registry))
    graph.add_node("consensus", _consensus_node)

    # Edges
    graph.set_entry_point("router")
    graph.add_edge("router", "dispatcher")

    # Conditional: dispatcher → retry or consensus
    graph.add_conditional_edges(
        "dispatcher",
        _needs_retry,
        {
            "retry": "dispatcher",
            "consensus": "consensus",
        },
    )
    graph.add_edge("consensus", END)

    return graph


# ── Public API wrapper ──────────────────────────────────────────


class Orchestrator:
    """LangGraph-powered multi-agent orchestrator.

    Drop-in replacement for the old rule-based Orchestrator.
    Same `run()` signature, same return structure.
    """

    def __init__(self, registry: ToolRegistry):
        self.registry = registry
        self._graph = build_orchestrator_graph(registry).compile()

    def run(
        self,
        query: str,
        tickers: list[str],
        weights: list[float],
        parameters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute the multi-agent workflow.

        Returns a dict compatible with the old OrchestratorResult.to_dict().
        """
        initial_state: AgentState = {
            "user_query": query,
            "tickers": tickers,
            "weights": weights,
            "parameters": parameters or {},
            "next_agents": [],
            "agent_outputs": {},
            "tool_calls_log": [],
            "cycles": 0,
            "consensus_reached": False,
            "final_answer": {},
            "error": None,
        }

        try:
            final_state = self._graph.invoke(
                initial_state,
                config={"recursion_limit": MAX_AGENT_CYCLES * 2 + 5},
            )
        except Exception as exc:
            logger.error("Orchestrator graph failed: %s", exc)
            return {
                "query": query,
                "consensus_reached": False,
                "cycles_used": 0,
                "final_answer": {},
                "agents": [],
                "log": [f"Graph execution error: {exc}"],
            }

        # Format output to match legacy OrchestratorResult.to_dict()
        agent_results = []
        for agent_name, output in final_state.get("agent_outputs", {}).items():
            agent_results.append({
                "agent_name": agent_name,
                "summary": output.get("summary", ""),
                "confidence": output.get("confidence", 0),
                "data": output.get("data", {}),
                "actions": [],  # tool_calls_log covers this
            })

        return {
            "query": query,
            "consensus_reached": final_state.get("consensus_reached", False),
            "cycles_used": final_state.get("cycles", 0),
            "final_answer": final_state.get("final_answer", {}),
            "agents": agent_results,
            "log": [
                f"Router selected: {final_state.get('next_agents', [])}",
                f"Cycles: {final_state.get('cycles', 0)}",
                f"Tool calls: {len(final_state.get('tool_calls_log', []))}",
            ],
        }
