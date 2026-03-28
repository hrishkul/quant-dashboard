# Multi-Agent Quant OS: Engineering Onboarding Guide (LangGraph Edition)

## 1) What You Are Working On
Multi-Agent Quant OS is a deterministic financial analytics backend with **LangGraph-powered AI orchestration**.  
LLMs decide **which tools to call** via a state graph; tools and quant engine perform **all numeric computation**.

## 2) Core Principles
- Financial math must remain deterministic and testable.
- Tool contracts are JSON-in/JSON-out and should stay stable.
- Portfolio validation should happen before analytics whenever ticker quality is uncertain.
- Failures should degrade gracefully with explicit error payloads.
- **Agent orchestration is a LangGraph StateGraph — not hardcoded keyword matching.**

## 3) Repository Map
- `main.py`: FastAPI app and convenience endpoints.
- `tools/`: tool handlers and schema definitions.
- `quant_engine/`: portfolio, risk, optimization, stress math modules.
- `data/`: fetchers, cache, validator, SEC 13F ingestion, SQLite persistence.
- `agents/`: **LangGraph-based** agent layer:
  - `__init__.py`: `AgentState` TypedDict (shared state flowing through the graph).
  - `orchestrator.py`: `StateGraph` with LLM router → dispatcher → vol-check → consensus.
  - `specialized.py`: Node factory functions (portfolio, risk, optimization, stress).
  - `llm_agent.py`: LangGraph ReAct-style conversational agent with `ChatOpenAI` + `ToolNode`.
- `mcp_server/`: MCP session/tool exposure.
- `ui/`: Streamlit conversational frontend.
- `tests/`: unit, integration, and pipeline coverage.

## 4) LangGraph Agent Architecture

### Orchestrator Graph
```
router → dispatcher → vol_check
                       ├── retry → dispatcher (loop)
                       └── consensus → END
```

- **Router node**: LLM-powered intent classification. Reads the user query, returns a list of agents to invoke (e.g., `["risk", "portfolio"]`). Falls back to keyword matching if no API key.
- **Dispatcher node**: Runs the selected agent node(s) sequentially, merging outputs into `state["agent_outputs"]`.
- **Volatility check**: Conditional edge — if optimization violates a vol constraint, loops back to dispatcher.
- **Consensus node**: Merges agent outputs by confidence score into `state["final_answer"]`.

### Conversational Agent Graph
```
agent → tools → agent → tools → ... → END
```

- **Agent node**: `ChatOpenAI` with all registry tools bound via `bind_tools()`.
- **Tools node**: LangGraph `ToolNode` executing deterministic tools from the registry.
- **Loop**: Conditional edge — if the AI message has `tool_calls`, go to tools; otherwise finish.

### AgentState (Shared State)
```python
class AgentState(TypedDict, total=False):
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
```

## 5) Runtime Flow
1. User request comes via UI/API/MCP.
2. **Orchestrator graph** runs: router → dispatcher → agents → consensus.
3. **Conversational agent graph** runs: agent ↔ tools loop.
4. Tool returns structured output via `ToolRegistry`.
5. UI/API returns response and optional chart payloads.

## 6) Key Tool Groups (Current)
- Portfolio: metrics and return series.
- Risk: VaR/CVaR, correlation, factor exposure.
- Optimization: max Sharpe, min variance, risk parity, efficient frontier.
- Stress: historical replay, custom shock, Monte Carlo.
- DB/13F: ingest and query holdings.
- Advanced analysis: conviction, overlap, clone backtester.
- Market: live prices, ESG snapshots.
- Plotting: price history and portfolio performance charts.
- GS Quant: timeseries analytics, portfolio analytics, macro overlay.

## 7) Setup and Run
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Run API:
```bash
uvicorn main:app --reload
```

Run UI:
```bash
streamlit run ui/__init__.py
```

Run tests:
```bash
.venv/bin/pytest -q tests -k "not pipeline"
```

## 8) Key Dependencies (LangGraph-specific)
- `langgraph>=0.2.0` — StateGraph, conditional edges, ToolNode
- `langchain-openai>=0.2.0` — ChatOpenAI with tool binding
- `langchain-core>=0.3.0` — Message types, StructuredTool

## 9) High-Risk Areas
- External dependency instability (SEC/yfinance/network/API keys).
- LLM router hallucination (mitigated by keyword fallback and valid-agent whitelist).
- Ticker resolution edge cases in long-tail holdings.
- Shape mismatches between requested tickers and returned price columns.
- LangGraph recursion limit exceeded on complex multi-agent queries.

## 10) Engineering Conventions
- Add new capabilities as tools first; keep schemas explicit.
- Add new agent types as node factory functions in `specialized.py`.
- Keep tool outputs compact and JSON-serializable.
- Add focused tests for every new handler and regression bug.
- Avoid hidden side effects in handlers.

## 11) Architecture Snapshot
```mermaid
flowchart TD
    Client --> API["FastAPI / UI / MCP"]
    API --> LG["LangGraph Orchestrator"]
    LG --> Router["LLM Router Node"]
    Router --> Dispatcher["Agent Dispatcher"]
    Dispatcher --> Portfolio["Portfolio Node"]
    Dispatcher --> Risk["Risk Node"]
    Dispatcher --> Optimization["Optimization Node"]
    Dispatcher --> Stress["Stress Node"]
    Portfolio --> Tools["Tool Registry"]
    Risk --> Tools
    Optimization --> Tools
    Stress --> Tools
    Tools --> QE["Quant Engine"]
    Tools --> Data["Data Layer"]
    Data --> Ext["SEC / Yahoo / FRED"]
    Data --> Cache["Parquet Cache"]
    Data --> DB["SQLite Portfolio DB"]
```
