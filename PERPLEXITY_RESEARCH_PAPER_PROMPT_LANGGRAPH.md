## Prompt

I am writing a research paper on a system I built called **"Multi-Agent Quant OS"** — an AI-native, multi-agent financial analytics platform powered by **LangGraph**. I need you to write the research paper in the IEEE format. Here is everything about the project:

---

### 1. What the System Is

Multi-Agent Quant OS is a production-grade financial analytics platform that combines **deterministic quantitative computation** with **LangGraph-driven multi-agent orchestration**. The core design principle is a strict separation of concerns: **AI handles natural-language understanding, intent extraction, and workflow orchestration via LangGraph state graphs**, while all financial computations are performed by deterministic, auditable tool functions with JSON-in/JSON-out contracts.

The system ingests real-world data (market prices via Yahoo Finance, macroeconomic data via FRED, institutional holdings via SEC EDGAR 13F filings), validates and normalizes it, runs analytics through a quant engine, and delivers results through multiple channels: a REST API (FastAPI), a conversational chat UI (Streamlit), and an MCP (Model Context Protocol) server for integration with external AI systems.

---

### 2. Architecture

The architecture uses **LangGraph StateGraph** for agent orchestration:

```
User (Web UI / API / MCP Client)
    → FastAPI Backend
        → LangGraph Orchestrator (StateGraph)
            → LLM Router Node (intent classification via GPT)
            → Agent Dispatcher Node
                → Portfolio Node
                → Risk Node
                → Optimization Node
                → Stress Test Node
            → Volatility Check (conditional edge → retry or continue)
            → Consensus Node (merge results)
        → LangGraph Conversational Agent
            → ChatOpenAI with bound tools
            → ToolNode (deterministic execution)
            → Agent ↔ Tools loop
        → Tool Registry (centralized tool lookup + dispatch)
            → Deterministic Tool Handlers (JSON-in/JSON-out)
                → Quant Engine (portfolio math, risk models, optimization, stress testing)
                → Data Layer (fetchers, cache, validator, SEC 13F ingestion, SQLite persistence)
                    → External Sources (Yahoo Finance, FRED, SEC EDGAR)
```

**Key architectural components:**

- **LangGraph Orchestrator**: A `StateGraph` with four nodes: (1) LLM-powered router that classifies user queries into agent categories, (2) dispatcher that runs selected agents, (3) conditional volatility-check edge for constraint satisfaction, (4) consensus node that merges results. Supports iterative retry loops with max 5 cycles via LangGraph recursion limits.
- **LangGraph Conversational Agent**: A ReAct-style agent built with `ChatOpenAI.bind_tools()` and LangGraph's `ToolNode`. The agent ↔ tools loop continues until the LLM produces a final text response without tool calls.
- **Specialized Agent Nodes**: Four domain-specific node factory functions — `portfolio_node`, `risk_node`, `optimization_node`, `stress_node`. Each invokes deterministic tools but **never computes financial values directly**.
- **Shared State (AgentState TypedDict)**: A typed dictionary flowing through the graph containing messages, tickers, weights, parameters, agent outputs (with merge semantics), tool call logs, cycle count, consensus status, and final answer.
- **Tool Registry**: Central registry of ~20+ deterministic tool handlers, each with an explicit JSON schema. Tools are the single source of truth for all financial computation.
- **Quant Engine**: Pure Python modules for portfolio analytics, risk (VaR, CVaR, correlation, factor exposure, drawdown), optimization (max Sharpe, min variance, risk parity, efficient frontier via CVXPY), and stress testing (historical crisis replay, custom shocks, Monte Carlo simulation).
- **Data Layer**: Market data fetchers with retry/backoff (yfinance), Parquet-based caching, portfolio validation + ticker normalization, SEC EDGAR 13F ingestion (CUSIP and company-name resolution), and SQLite persistence with WAL mode.
- **MCP Server**: Exposes the tool registry through the Model Context Protocol for integration with external LLM applications.

---

### 3. Technology Stack

- **Backend**: Python, FastAPI, Uvicorn
- **AI/LLM Orchestration**: LangGraph (StateGraph, conditional edges, ToolNode), LangChain-OpenAI (ChatOpenAI), LangChain-Core (StructuredTool, message types)
- **AI/LLM Model**: OpenAI API (GPT-4.1-mini), function calling via tool binding
- **Quant Libraries**: NumPy, Pandas, SciPy, CVXPY, GS Quant (Goldman Sachs open-source quant library)
- **Data Sources**: Yahoo Finance (yfinance), FRED API, SEC EDGAR
- **Persistence**: SQLite (WAL mode), Apache Parquet (caching), httpx
- **Frontend**: Streamlit with Plotly charts
- **Infrastructure**: Docker, Docker Compose, fixed container IP networking
- **Testing**: pytest, pytest-asyncio
- **Serialization/Config**: Pydantic, pydantic-settings, python-dotenv

---

### 4. Key Features and Capabilities

1. **LangGraph Multi-Agent Orchestration**: LLM-powered intent classification routes queries to specialized agent nodes via a state graph. Conditional edges handle constraint satisfaction and retry loops.
2. **ReAct-Style Conversational Agent**: LangGraph agent ↔ tools loop with ChatOpenAI and ToolNode for fully conversational financial analysis.
3. **Portfolio Analytics**: Return series, annualized return/volatility, Sharpe ratio, max drawdown, and other performance metrics.
4. **Risk Analysis**: VaR, CVaR, correlation matrices, factor exposure analysis, beta computation.
5. **Portfolio Optimization**: Max Sharpe ratio, minimum variance, risk parity, efficient frontier via convex optimization (CVXPY).
6. **Stress Testing**: Historical crisis replay, custom shock scenarios, Monte Carlo simulation.
7. **SEC 13F Ingestion**: Automated parsing of institutional investor holdings from SEC EDGAR with CUSIP-to-ticker resolution.
8. **GS Quant Integration**: Time series analytics, portfolio analytics, and macro z-score overlays.
9. **Data Quality Gate**: Pre-analytics validation layer with ticker normalization and weight alignment.
10. **Multi-Channel Delivery**: REST API, Streamlit chat UI, and MCP protocol.

---

### 5. LangGraph Design Details

- **State Management**: The `AgentState` TypedDict provides typed, shared state across all graph nodes. Message history uses LangChain's `BaseMessage` types with an `operator.add` annotation for append-only accumulation.
- **LLM-Powered Routing**: The router node uses GPT to classify queries into agent categories (portfolio, risk, optimization, stress). Returns a JSON array validated against a whitelist. Falls back to keyword matching if no API key is available.
- **Conditional Edges**: The volatility check uses LangGraph conditional edges — returning "retry" loops back to the dispatcher, "consensus" moves to the final merge. This replaces the old hardcoded `for` loop.
- **Graceful Fallback**: If the LLM router fails or returns an unexpected format, the system falls back to keyword-based classification, ensuring the orchestrator always produces results.
- **Recursion Limits**: LangGraph's built-in recursion limit controls the maximum number of agent ↔ tool cycles, replacing the old manual `max_tool_rounds` counter.
- **Tool Binding**: LangChain's `ChatOpenAI.bind_tools()` automatically generates tool schemas from the registry, eliminating manual schema conversion.
- **ToolNode**: LangGraph's `ToolNode` handles deterministic tool execution, parsing LLM tool calls and routing them to the registry.

---

### 6. What I Need from You (Perplexity)

Please help me with the following for writing a research paper on this system:

1. **Related Work Survey**: Find the most relevant academic papers and systems in the following areas:
   - LangGraph and LangChain-based multi-agent systems
   - Multi-agent systems applied to finance and portfolio management
   - LLM-based tool-calling architectures (ReAct, Toolformer, function calling patterns)
   - AI-assisted quantitative finance platforms
   - Deterministic computation guarantees in AI-augmented systems
   - Agent orchestration frameworks (AutoGen, CrewAI, LangGraph, MetaGPT) and how my approach compares
   - State graph approaches to agent workflow management
   - SEC 13F data ingestion and institutional holdings analysis in automated systems

2. **Research Contributions**: Help me articulate what is novel about this system:
   - LangGraph StateGraph as the orchestration backbone for financial multi-agent systems
   - LLM-powered intent routing with deterministic keyword fallback
   - Conditional edge-based constraint satisfaction (volatility retry loops)
   - The strict separation between LLM orchestration (LangGraph) and deterministic financial computation (tool registry)
   - Multi-channel delivery (API, conversational UI, MCP protocol) from a single graph

3. **Paper Structure**: Propose a detailed IEEE-format outline including:
   - A compelling title
   - Abstract
   - Introduction with problem statement and motivation
   - System architecture section (with LangGraph graph topology)
   - Implementation details
   - Evaluation methodology
   - Discussion of limitations and future work
   - Conclusion

4. **Evaluation Ideas**: Suggest concrete experiments:
   - LLM routing accuracy vs keyword-based routing (precision/recall on intent classification)
   - Agent orchestration efficiency (cycles, tool calls, consensus rates)
   - Comparison of LangGraph vs raw function-calling loop (code complexity, extensibility, error handling)
   - Financial computation correctness vs Bloomberg/FactSet baselines
   - Data pipeline reliability

5. **Academic Venues**: What conferences or journals are most appropriate?
   - AI/ML venues (AAAI, ICML workshops)
   - Multi-agent systems (AAMAS)
   - Software engineering for AI (ICSE, FSE)
   - Computational finance (ACM ICAIF)

6. **Keywords**: Suggest IEEE-appropriate keywords covering LangGraph, multi-agent systems, LLM tool use, quantitative finance, agentic AI, state graphs.

Please provide a detailed and structured research paper for me to submit to the IEEE with citation-rich responses with links to papers where possible.
i want all the links and citations and i want it to be exported to a document