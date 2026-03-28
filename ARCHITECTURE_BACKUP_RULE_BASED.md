# Architecture Backup — Rule-Based Agent Implementation

> **Purpose**: Full snapshot of the pre-LangGraph agent layer. Use this to revert if needed.
> **Date**: 2026-03-15

---

## `agents/__init__.py`

```python
"""
Agent layer — AI agents that call tools.

Agents MUST NOT compute financial values directly.
They select tools, call them, and return results.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from tools import ToolRegistry, ToolResult

logger = logging.getLogger(__name__)


@dataclass
class AgentContext:
    """Input context for an agent."""

    user_query: str
    tickers: list[str] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentAction:
    """A single action taken by an agent."""

    tool_name: str
    tool_params: dict[str, Any]
    tool_result: ToolResult | None = None
    reasoning: str = ""


@dataclass
class AgentResponse:
    """Complete response from an agent."""

    agent_name: str
    actions: list[AgentAction] = field(default_factory=list)
    summary: str = ""
    confidence: float = 0.0
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "summary": self.summary,
            "confidence": self.confidence,
            "data": self.data,
            "actions": [
                {
                    "tool_name": a.tool_name,
                    "tool_params": a.tool_params,
                    "reasoning": a.reasoning,
                    "result": a.tool_result.to_dict() if a.tool_result else None,
                }
                for a in self.actions
            ],
        }


class BaseAgent(ABC):
    """
    Abstract base agent.

    Every agent:
    1. Receives structured context
    2. Selects tool(s) to call
    3. Calls tools via the registry
    4. Returns structured result with reasoning log
    """

    def __init__(self, name: str, registry: ToolRegistry, available_tools: list[str]):
        self.name = name
        self.registry = registry
        self.available_tools = available_tools

    def call_tool(self, tool_name: str, params: dict[str, Any], reasoning: str = "") -> AgentAction:
        """Call a tool and return the action record."""
        if tool_name not in self.available_tools:
            result = ToolResult(
                success=False,
                error=f"Agent '{self.name}' does not have access to tool '{tool_name}'.",
                tool_name=tool_name,
            )
            return AgentAction(tool_name=tool_name, tool_params=params, tool_result=result, reasoning=reasoning)

        logger.info("[%s] Calling tool '%s' — %s", self.name, tool_name, reasoning)
        result = self.registry.invoke(tool_name, params)
        return AgentAction(tool_name=tool_name, tool_params=params, tool_result=result, reasoning=reasoning)

    @abstractmethod
    def run(self, context: AgentContext) -> AgentResponse:
        """Execute the agent's logic given the context."""
        ...
```

---

## `agents/specialized.py`

```python
"""
Specialized agents — Portfolio, Risk, and Optimization agents.

Each agent:
  • Receives structured context
  • Selects appropriate tool(s)
  • Calls tools via registry
  • Returns structured result with reasoning
  • NEVER computes financial values directly
"""

from __future__ import annotations

from typing import Any

from agents import BaseAgent, AgentContext, AgentResponse, AgentAction
from tools import ToolRegistry


class PortfolioAgent(BaseAgent):
    """Agent for portfolio construction and analysis."""

    def __init__(self, registry: ToolRegistry):
        super().__init__(
            name="PortfolioAgent",
            registry=registry,
            available_tools=["calculate_portfolio_metrics", "get_portfolio_returns"],
        )

    def run(self, context: AgentContext) -> AgentResponse:
        params = {
            "tickers": context.tickers,
            "weights": context.weights,
        }
        if "start" in context.parameters:
            params["start"] = context.parameters["start"]
        if "end" in context.parameters:
            params["end"] = context.parameters["end"]

        action = self.call_tool(
            "calculate_portfolio_metrics",
            params,
            reasoning="User requested portfolio analysis; computing key metrics.",
        )

        response = AgentResponse(agent_name=self.name)
        response.actions.append(action)

        if action.tool_result and action.tool_result.success:
            response.data = action.tool_result.data
            response.confidence = 0.95
            response.summary = (
                f"Portfolio metrics calculated: "
                f"Sharpe={action.tool_result.data.get('sharpe_ratio')}, "
                f"Vol={action.tool_result.data.get('annualized_volatility')}, "
                f"MaxDD={action.tool_result.data.get('max_drawdown')}"
            )
        else:
            response.confidence = 0.0
            response.summary = f"Failed: {action.tool_result.error if action.tool_result else 'Unknown error'}"

        return response


class RiskAgent(BaseAgent):
    """Agent for risk analysis."""

    def __init__(self, registry: ToolRegistry):
        super().__init__(
            name="RiskAgent",
            registry=registry,
            available_tools=["compute_var", "get_correlation_matrix", "get_factor_exposure"],
        )

    def run(self, context: AgentContext) -> AgentResponse:
        response = AgentResponse(agent_name=self.name)
        query_lower = context.user_query.lower()

        params = {
            "tickers": context.tickers,
            "weights": context.weights,
        }
        if "start" in context.parameters:
            params["start"] = context.parameters["start"]
        if "end" in context.parameters:
            params["end"] = context.parameters["end"]

        # Decide which tools to call based on the query
        if any(kw in query_lower for kw in ["var", "risk", "shortfall", "cvar"]):
            confidence = context.parameters.get("confidence", 0.95)
            params["confidence"] = confidence
            action = self.call_tool(
                "compute_var",
                params,
                reasoning=f"Computing VaR and Expected Shortfall at {confidence:.0%} confidence.",
            )
            response.actions.append(action)

        if any(kw in query_lower for kw in ["correlation", "corr", "diversif"]):
            action = self.call_tool(
                "get_correlation_matrix",
                {"tickers": context.tickers, **{k: v for k, v in params.items() if k in ("start", "end")}},
                reasoning="Computing asset correlation matrix.",
            )
            response.actions.append(action)

        if any(kw in query_lower for kw in ["beta", "factor", "exposure", "benchmark"]):
            benchmark = context.parameters.get("benchmark", "SPY")
            params["benchmark"] = benchmark
            action = self.call_tool(
                "get_factor_exposure",
                params,
                reasoning=f"Computing factor exposure vs {benchmark}.",
            )
            response.actions.append(action)

        # Default: run VaR if no specific keyword matched
        if not response.actions:
            action = self.call_tool(
                "compute_var",
                params,
                reasoning="Default risk analysis: computing VaR and CVaR.",
            )
            response.actions.append(action)

        # Aggregate results
        all_data: dict[str, Any] = {}
        all_succeeded = True
        for act in response.actions:
            if act.tool_result and act.tool_result.success:
                all_data.update(act.tool_result.data)
            else:
                all_succeeded = False

        response.data = all_data
        response.confidence = 0.90 if all_succeeded else 0.3
        response.summary = (
            f"Risk analysis complete: {len(response.actions)} tool(s) executed."
            if all_succeeded
            else f"Risk analysis partially failed."
        )
        return response


class OptimizationAgent(BaseAgent):
    """Agent for portfolio optimization."""

    def __init__(self, registry: ToolRegistry):
        super().__init__(
            name="OptimizationAgent",
            registry=registry,
            available_tools=["optimize_portfolio", "get_efficient_frontier"],
        )

    def run(self, context: AgentContext) -> AgentResponse:
        response = AgentResponse(agent_name=self.name)
        query_lower = context.user_query.lower()

        params: dict[str, Any] = {"tickers": context.tickers}
        if "start" in context.parameters:
            params["start"] = context.parameters["start"]
        if "end" in context.parameters:
            params["end"] = context.parameters["end"]

        method = context.parameters.get("method", "max_sharpe")
        if "risk parity" in query_lower:
            method = "risk_parity"
        elif "min" in query_lower and "var" in query_lower:
            method = "min_variance"
        elif "target" in query_lower or "mean_variance" in query_lower:
            method = "mean_variance"

        params["method"] = method

        if method == "mean_variance" and "target_return" in context.parameters:
            params["target_return"] = context.parameters["target_return"]
        if "risk_free_rate" in context.parameters:
            params["risk_free_rate"] = context.parameters["risk_free_rate"]
        if "max_volatility" in context.parameters:
            params["max_volatility"] = context.parameters["max_volatility"]

        action = self.call_tool(
            "optimize_portfolio",
            params,
            reasoning=f"Running {method} optimization on {context.tickers}.",
        )
        response.actions.append(action)

        if action.tool_result and action.tool_result.success:
            response.data = action.tool_result.data
            response.confidence = 0.92
            response.summary = (
                f"Optimization ({method}) complete. "
                f"Sharpe: {action.tool_result.data.get('optimal_sharpe')}, "
                f"Improvement: {action.tool_result.data.get('improvement')}"
            )
        else:
            response.confidence = 0.0
            response.summary = f"Optimization failed: {action.tool_result.error if action.tool_result else 'Unknown'}"

        return response


class StressTestAgent(BaseAgent):
    """Agent for stress testing."""

    def __init__(self, registry: ToolRegistry):
        super().__init__(
            name="StressTestAgent",
            registry=registry,
            available_tools=["run_stress_test", "list_crises"],
        )

    def run(self, context: AgentContext) -> AgentResponse:
        response = AgentResponse(agent_name=self.name)
        query_lower = context.user_query.lower()

        params: dict[str, Any] = {
            "tickers": context.tickers,
            "weights": context.weights,
        }
        if "start" in context.parameters:
            params["start"] = context.parameters["start"]

        # Determine test type
        if "monte carlo" in query_lower:
            params["test_type"] = "monte_carlo"
            params["n_simulations"] = context.parameters.get("n_simulations", 10000)
            params["n_days"] = context.parameters.get("n_days", 252)
        elif "shock" in query_lower or "custom" in query_lower:
            params["test_type"] = "custom_shock"
            params["shocks"] = context.parameters.get("shocks", {})
        else:
            params["test_type"] = "historical"
            params["crisis_name"] = context.parameters.get("crisis_name", "COVID_2020")

        action = self.call_tool(
            "run_stress_test",
            params,
            reasoning=f"Running {params['test_type']} stress test.",
        )
        response.actions.append(action)

        if action.tool_result and action.tool_result.success:
            response.data = action.tool_result.data
            response.confidence = 0.90
            response.summary = f"Stress test ({params['test_type']}) complete."
        else:
            response.confidence = 0.0
            response.summary = f"Stress test failed: {action.tool_result.error if action.tool_result else 'Unknown'}"

        return response
```

---

## `agents/orchestrator.py`

```python
"""
Multi-Agent Orchestrator — coordinates multiple agents for complex queries.

Responsibilities:
  • Agent routing and invocation
  • Step limits (max 5 cycles)
  • Conflict resolution
  • Consensus voting
  • Loop prevention
  • Full action logging
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from agents import AgentContext, AgentResponse
from agents.specialized import (
    PortfolioAgent,
    RiskAgent,
    OptimizationAgent,
    StressTestAgent,
)
from tools import ToolRegistry

logger = logging.getLogger(__name__)

MAX_AGENT_CYCLES = 5


@dataclass
class OrchestratorResult:
    """Final result from multi-agent orchestration."""

    query: str
    agent_responses: list[AgentResponse] = field(default_factory=list)
    final_answer: dict[str, Any] = field(default_factory=dict)
    consensus_reached: bool = False
    cycles_used: int = 0
    log: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "consensus_reached": self.consensus_reached,
            "cycles_used": self.cycles_used,
            "final_answer": self.final_answer,
            "agents": [r.to_dict() for r in self.agent_responses],
            "log": self.log,
        }


class Orchestrator:
    """
    Multi-agent orchestrator.

    Routes queries to appropriate agents, handles multi-step workflows
    (e.g. optimize → check risk → retry), and enforces step limits.
    """

    def __init__(self, registry: ToolRegistry):
        self.registry = registry
        self.agents = {
            "portfolio": PortfolioAgent(registry),
            "risk": RiskAgent(registry),
            "optimization": OptimizationAgent(registry),
            "stress": StressTestAgent(registry),
        }

    def _classify_intent(self, query: str) -> list[str]:
        """Classify user query into agent(s) to invoke."""
        q = query.lower()
        agents_to_invoke = []

        if any(kw in q for kw in ["optim", "sharpe", "allocat", "weight", "rebalance", "risk parity"]):
            agents_to_invoke.append("optimization")
        if any(kw in q for kw in ["risk", "var", "volatil", "beta", "drawdown", "correlation", "exposure"]):
            agents_to_invoke.append("risk")
        if any(kw in q for kw in ["stress", "crisis", "monte carlo", "shock", "replay", "scenario"]):
            agents_to_invoke.append("stress")
        if any(kw in q for kw in ["portfolio", "metric", "return", "perform", "overview"]):
            agents_to_invoke.append("portfolio")

        # Default to portfolio if nothing matched
        if not agents_to_invoke:
            agents_to_invoke.append("portfolio")

        return agents_to_invoke

    def run(
        self,
        query: str,
        tickers: list[str],
        weights: list[float],
        parameters: dict[str, Any] | None = None,
    ) -> OrchestratorResult:
        """
        Execute a multi-agent workflow.

        Parameters
        ----------
        query : str
            Natural-language user query.
        tickers : list[str]
            Ticker symbols.
        weights : list[float]
            Portfolio weights.
        parameters : dict
            Additional parameters (start, end, confidence, etc.)

        Returns
        -------
        OrchestratorResult
        """
        result = OrchestratorResult(query=query)
        params = parameters or {}
        context = AgentContext(
            user_query=query,
            tickers=tickers,
            weights=weights,
            parameters=params,
        )

        agent_names = self._classify_intent(query)
        result.log.append(f"Intent classification: {agent_names}")

        cycle = 0
        for cycle_num in range(1, MAX_AGENT_CYCLES + 1):
            cycle = cycle_num
            result.log.append(f"--- Cycle {cycle_num} ---")

            for agent_name in agent_names:
                agent = self.agents[agent_name]
                result.log.append(f"Invoking {agent.name}")

                try:
                    agent_resp = agent.run(context)
                    result.agent_responses.append(agent_resp)
                    result.log.append(
                        f"{agent.name} → confidence={agent_resp.confidence:.2f}, "
                        f"actions={len(agent_resp.actions)}"
                    )
                except Exception as e:
                    result.log.append(f"{agent.name} → ERROR: {e}")
                    error_resp = AgentResponse(
                        agent_name=agent.name,
                        summary=f"Error: {e}",
                        confidence=0.0,
                    )
                    result.agent_responses.append(error_resp)

            # ── Volatility constraint check (multi-agent consensus) ──
            if self._needs_volatility_retry(result, params):
                result.log.append("Volatility constraint violated — retrying optimization with constraint.")
                # Update context with constraint and retry
                if "max_volatility" not in params:
                    vol_limit = params.get("volatility_limit", 0.15)
                    context.parameters["max_volatility"] = vol_limit
                    agent_names = ["optimization", "risk"]
                    continue
            else:
                break

        result.cycles_used = cycle

        # ── Build consensus ──
        result.final_answer = self._build_consensus(result)
        result.consensus_reached = any(
            r.confidence > 0.5 for r in result.agent_responses
        )
        result.log.append(
            f"Consensus: {'reached' if result.consensus_reached else 'NOT reached'} "
            f"in {cycle} cycle(s)."
        )

        return result

    def _needs_volatility_retry(
        self, result: OrchestratorResult, params: dict
    ) -> bool:
        """Check if any optimization result violates a volatility constraint."""
        vol_limit = params.get("max_volatility") or params.get("volatility_limit")
        if not vol_limit:
            return False

        for resp in result.agent_responses:
            if resp.agent_name == "OptimizationAgent" and resp.data:
                opt_vol = resp.data.get("optimal_volatility", 0)
                if opt_vol > vol_limit:
                    return True
        return False

    def _build_consensus(self, result: OrchestratorResult) -> dict[str, Any]:
        """Merge all agent results into a single answer."""
        merged: dict[str, Any] = {}

        for resp in result.agent_responses:
            if resp.confidence > 0.5 and resp.data:
                merged[resp.agent_name] = resp.data

        return merged
```

---

## `agents/llm_agent.py`

```python
"""
LLM-powered conversational agent — uses OpenAI function calling.

Fully conversational: the user provides NO parameters upfront.
The LLM extracts tickers, weights, dates, and all context from
the natural-language conversation. It manages portfolio state
across turns and calls tools automatically.

Hard rules:
  • LLM must NEVER compute financial values
  • LLM must ALWAYS call tools for any numeric result
  • Tool outputs must be injected into the final answer
"""

from __future__ import annotations

import json
import logging
from typing import Any

from openai import OpenAI

from config import settings
from tools import ToolRegistry, ToolResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a senior quantitative analyst assistant in the Multi-Agent Quant OS system.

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


def _build_openai_tools(registry: ToolRegistry) -> list[dict]:
    """Convert our tool schemas to OpenAI function-calling format."""
    openai_tools = []
    for schema in registry.list_tools():
        openai_tools.append({
            "type": "function",
            "function": {
                "name": schema["name"],
                "description": schema["description"],
                "parameters": schema["parameters"],
            },
        })
    return openai_tools


class ConversationalAgent:
    """
    Fully conversational LLM agent.

    Manages multi-turn conversation history internally.
    No upfront parameters required — extracts everything from chat.
    """

    def __init__(self, registry: ToolRegistry):
        if not settings.OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to your .env file."
            )
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = settings.OPENAI_MODEL
        self.registry = registry
        self.openai_tools = _build_openai_tools(registry)

    def chat(
        self,
        user_message: str,
        conversation_history: list[dict] | None = None,
        max_tool_rounds: int = 5,
    ) -> dict[str, Any]:
        """
        Process a user message through the LLM with function calling.

        Parameters
        ----------
        user_message : str
            The user's natural-language message.
        conversation_history : list[dict] or None
            Previous messages for multi-turn conversation.
            Each dict has "role" and "content" keys.
        max_tool_rounds : int
            Maximum rounds of tool calling before forcing a response.

        Returns
        -------
        dict
            {
                "response": str,          # LLM's final text response
                "tool_calls": list,       # All tool calls made
                "tool_results": list,     # All tool results
            }
        """
        # Build messages
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Add conversation history (multi-turn memory)
        if conversation_history:
            messages.extend(conversation_history)

        # Add current user message
        messages.append({"role": "user", "content": user_message})

        all_tool_calls = []
        all_tool_results = []

        # Function-calling loop
        for round_num in range(max_tool_rounds):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.openai_tools,
                tool_choice="auto",
            )

            message = response.choices[0].message

            # If no tool calls, we have the final answer
            if not message.tool_calls:
                return {
                    "response": message.content or "",
                    "tool_calls": all_tool_calls,
                    "tool_results": all_tool_results,
                }

            # Process tool calls
            messages.append(message)  # add assistant message with tool_calls

            for tool_call in message.tool_calls:
                fn_name = tool_call.function.name
                fn_args = json.loads(tool_call.function.arguments)

                logger.info(
                    "[LLM] Tool call round %d: %s(%s)",
                    round_num + 1,
                    fn_name,
                    json.dumps(fn_args, default=str)[:200],
                )

                # Invoke tool through the registry
                result = self.registry.invoke(fn_name, fn_args)

                tool_call_record = {
                    "tool_name": fn_name,
                    "arguments": fn_args,
                    "round": round_num + 1,
                }
                all_tool_calls.append(tool_call_record)
                all_tool_results.append(result.to_dict())

                # Feed result back to LLM
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result.to_dict(), default=str),
                })

        # If we exhausted rounds, get a final response without tools
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
        )

        return {
            "response": response.choices[0].message.content or "",
            "tool_calls": all_tool_calls,
            "tool_results": all_tool_results,
        }
```
