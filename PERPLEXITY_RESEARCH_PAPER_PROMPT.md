# Perplexity AI Prompt — Research Paper on Multi-Agent Quant OS

> Copy the prompt below into Perplexity AI to get help structuring and writing a research paper about this project.

---

## Prompt

I am writing a research paper on a system I built called **"Multi-Agent Quant OS"** — an AI-native, multi-agent financial analytics platform. I need your help writing the research paper in the IEEE format Here is everything about the project:

---

### 1. What the System Is

Multi-Agent Quant OS is a production-grade financial analytics platform that combines **deterministic quantitative computation** with **LLM-driven orchestration** through a multi-agent architecture. The core design principle is a strict separation of concerns: **AI handles natural-language understanding, intent extraction, and tool orchestration**, while all financial computations are performed by deterministic, auditable tool functions with JSON-in/JSON-out contracts.

The system ingests real-world data (market prices via Yahoo Finance, macroeconomic data via FRED, institutional holdings via SEC EDGAR 13F filings), validates and normalizes it, runs analytics through a quant engine, and delivers results through multiple channels: a REST API (FastAPI), a conversational chat UI (Streamlit), and an MCP (Model Context Protocol) server for integration with external AI systems.

---

### 2. Architecture

The architecture follows a layered design:

```
User (Web UI / API / MCP Client)
    → FastAPI Backend
        → Agent Orchestrator (multi-agent routing, consensus, step limits)
            → Specialized Agents (Portfolio, Risk, Optimization, Stress Test)
                → Tool Registry (centralized tool lookup + dispatch)
                    → Deterministic Tool Handlers (JSON-in/JSON-out)
                        → Quant Engine (portfolio math, risk models, optimization, stress testing)
                        → Data Layer (fetchers, cache, validator, SEC 13F ingestion, SQLite persistence)
                            → External Sources (Yahoo Finance, FRED, SEC EDGAR)
```

**Key architectural components:**

- **Agent Orchestrator**: Routes user queries to one or more specialized agents using keyword-based intent classification. Supports multi-step workflows (e.g., optimize → check risk → retry with constraints), enforces step limits (max 5 cycles), performs conflict resolution and consensus voting among agents.
- **Specialized Agents**: Four domain-specific agents — `PortfolioAgent`, `RiskAgent`, `OptimizationAgent`, `StressTestAgent`. Each selects and invokes appropriate tools but **never computes financial values directly**. Each returns structured responses with confidence scores.
- **Conversational LLM Agent**: Uses OpenAI function calling (GPT-4.1-mini) to extract parameters (tickers, weights, dates) from natural language and invoke tools automatically, maintaining conversation history.
- **Tool Registry**: Central registry of ~20+ deterministic tool handlers, each with an explicit JSON schema. Tools are the single source of truth for all financial computation.
- **Quant Engine**: Pure Python modules for portfolio analytics, risk (VaR, CVaR, correlation, factor exposure, drawdown), optimization (max Sharpe, min variance, risk parity, efficient frontier via CVXPY), and stress testing (historical crisis replay, custom shocks, Monte Carlo simulation).
- **Data Layer**: Market data fetchers with retry/backoff (yfinance), Parquet-based caching, portfolio validation + ticker normalization, SEC EDGAR 13F ingestion (CUSIP and company-name resolution), and SQLite persistence with WAL mode.
- **MCP Server**: Exposes the tool registry through the Model Context Protocol for integration with external LLM applications.

---

### 3. Technology Stack

- **Backend**: Python, FastAPI, Uvicorn
- **AI/LLM**: OpenAI API (GPT-4.1-mini), function calling
- **Quant Libraries**: NumPy, Pandas, SciPy, CVXPY, GS Quant (Goldman Sachs open-source quant library)
- **Data Sources**: Yahoo Finance (yfinance), FRED API, SEC EDGAR
- **Persistence**: SQLite (WAL mode), Apache Parquet (caching), httpx
- **Frontend**: Streamlit with Plotly charts
- **Infrastructure**: Docker, Docker Compose, fixed container IP networking
- **Testing**: pytest, pytest-asyncio
- **Serialization/Config**: Pydantic, pydantic-settings, python-dotenv

---

### 4. Key Features and Capabilities

1. **Portfolio Analytics**: Return series computation, annualized return/volatility, Sharpe ratio, max drawdown, and other performance metrics
2. **Risk Analysis**: Value at Risk (VaR), Conditional VaR (CVaR), correlation matrices, factor exposure analysis, beta computation
3. **Portfolio Optimization**: Max Sharpe ratio, minimum variance, risk parity, efficient frontier generation using convex optimization (CVXPY)
4. **Stress Testing**: Historical crisis replay (e.g., COVID-2020, GFC-2008), custom shock scenarios, Monte Carlo simulation
5. **SEC 13F Ingestion**: Automated parsing of institutional investor holdings from SEC EDGAR filings, with CUSIP-to-ticker resolution, company name matching, and weight normalization
6. **Advanced Analysis**: Hedge fund conviction analysis, portfolio overlap detection, clone backtesting
7. **GS Quant Integration**: Time series analytics, portfolio analytics, and macro z-score overlays using Goldman Sachs' open-source quant library
8. **Live Market Data**: Real-time quote snapshots and ESG sustainability scores
9. **Interactive Charting**: Price history and portfolio performance visualization via Plotly
10. **Data Quality Gate**: Pre-analytics validation layer that normalizes tickers, validates weights, and filters unresolvable symbols before computation

---

### 5. Multi-Agent Design Details

- The orchestrator implements **intent-based routing** — it classifies user queries into agent categories using keyword matching and dispatches to relevant specialized agents.
- Supports **multi-agent consensus** — when multiple agents produce results, the orchestrator merges responses, weighting by confidence score.
- Implements **iterative constraint satisfaction** — if an optimization result violates a volatility constraint, the orchestrator triggers a retry loop with updated parameters, up to max 5 cycles.
- Each agent returns an `AgentResponse` with structured data, a confidence score, a human-readable summary, and a list of actions taken (tool invocations).
- The system supports both **deterministic tool-calling agents** (specialized agents) and a **conversational LLM agent** (OpenAI function calling) side by side.

---

### 6. Data Pipeline

- Market prices are fetched via Yahoo Finance with retry/backoff and cached to Parquet files with configurable expiry (default 24h).
- SEC 13F holdings are ingested by: (1) finding the latest filing for a given CIK, (2) parsing the XML information table, (3) resolving CUSIPs to tickers using local security master mappings, (4) falling back to fuzzy company name matching, (5) filtering unresolved holdings and re-normalizing weights.
- All data passes through a validation gate before analytics — checking for missing values, NaN series, ticker resolution failures, and weight alignment issues.
- Persistence uses SQLite with WAL mode for concurrent read/write; computed results can be stored and queried.

---

### 7. What I Need from You (Perplexity)

Please help me with the following for writing a research paper on this system:

1. **Related Work Survey**: Find the most relevant academic papers and systems in the following areas:
   - Multi-agent systems applied to finance and portfolio management
   - LLM-based tool-calling architectures (ReAct, Toolformer, function calling patterns)
   - AI-assisted quantitative finance platforms
   - Deterministic computation guarantees in AI-augmented systems
   - Agent orchestration frameworks (AutoGen, CrewAI, LangGraph, MetaGPT) and how my approach compares
   - SEC 13F data ingestion and institutional holdings analysis in automated systems
   - Human-AI collaboration in investment decision-making

2. **Research Contributions**: Help me articulate what is novel or significant about this system:
   - The strict separation between LLM orchestration and deterministic financial computation
   - The multi-agent consensus mechanism with confidence scoring
   - The integrated data-to-decision pipeline (ingestion → validation → analytics → delivery)
   - Multi-channel delivery (API, conversational UI, MCP protocol)
   - The tool registry as a contract layer enabling both AI and programmatic access

3. **Paper Structure Suggestion**: Propose a detailed outline for the paper, including:
   - A compelling title
   - Abstract
   - Introduction with problem statement and motivation
   - System architecture section
   - Implementation details
   - Evaluation methodology (what experiments or benchmarks could I run?)
   - Discussion of limitations and future work
   - Conclusion

4. **Evaluation Ideas**: Suggest concrete experiments and metrics I can use to evaluate this system:
   - Accuracy/correctness of financial computations vs. Bloomberg/FactSet baselines
   - Agent orchestration efficiency (number of cycles, consensus rates)
   - Data pipeline reliability (ingestion success rates, ticker resolution accuracy)
   - User experience metrics (time-to-insight, task completion rates)
   - Comparison against manual workflows

5. **Academic Framing**: What conferences or journals would be most appropriate for this paper?
   - Finance + AI venues (e.g., AAAI workshops, ACM conferences on computational finance)
   - Multi-agent systems venues (AAMAS, etc.)
   - Software engineering venues for AI systems

6. **Key Terms and Keywords**: Suggest the best academic keywords and taxonomies for this work, covering multi-agent systems, LLM tool use, quantitative finance automation, and agentic AI.

Please provide a detailed and structured research paper for me to submit to the IEEE with citation-rich responses with links to papers where possible.
