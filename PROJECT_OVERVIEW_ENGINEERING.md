# Multi-Agent Quant OS: Engineering Onboarding Guide

## 1) What You Are Working On
Multi-Agent Quant OS is a deterministic financial analytics backend with AI-driven orchestration.  
LLMs decide **which tools to call**; tools and quant engine perform **all numeric computation**.

## 2) Core Principles
- Financial math must remain deterministic and testable.
- Tool contracts are JSON-in/JSON-out and should stay stable.
- Portfolio validation should happen before analytics whenever ticker quality is uncertain.
- Failures should degrade gracefully with explicit error payloads.

## 3) Repository Map
- `main.py`: FastAPI app and convenience endpoints.
- `tools/`: tool handlers and schema definitions.
- `quant_engine/`: portfolio, risk, optimization, stress math modules.
- `data/`: fetchers, cache, validator, SEC 13F ingestion, SQLite persistence.
- `agents/`: LLM agent, specialized agents, orchestrator.
- `mcp_server/`: MCP session/tool exposure.
- `ui/`: Streamlit conversational frontend.
- `tests/`: unit, integration, and pipeline coverage.

## 4) Runtime Flow
1. User request comes via UI/API/MCP.
2. Agent/orchestrator invokes tool(s) through `ToolRegistry`.
3. Tool fetches data from `data/` and computes via `quant_engine/`.
4. Tool returns structured output to caller.
5. UI/API returns response and optional chart payloads.

## 5) Key Tool Groups (Current)
- Portfolio: metrics and return series.
- Risk: VaR/CVaR, correlation, factor exposure.
- Optimization: max Sharpe, min variance, risk parity, efficient frontier.
- Stress: historical replay, custom shock, Monte Carlo.
- DB/13F: ingest and query holdings.
- Advanced analysis: conviction, overlap, clone backtester.
- Market: live prices, ESG snapshots.
- Plotting: price history and portfolio performance charts.

## 6) Setup and Run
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

Run tests (fast, offline-friendly):
```bash
.venv/bin/pytest -q tests -k "not pipeline"
```

Run full pipeline tests (requires network):
```bash
.venv/bin/pytest -q tests/test_pipeline.py
```

## 7) Data and Persistence Notes
- Price/series cache: parquet files under `.cache/data`.
- Portfolio DB: SQLite at `.cache/portfolio.db` with WAL.
- SEC ingestion resolves holdings through CUSIP and company-name mappings.
- Unresolved holdings are filtered; remaining weights are re-normalized.

## 8) High-Risk Areas and Common Failure Modes
- External dependency instability (SEC/yfinance/network/API keys).
- Ticker resolution edge cases in long-tail holdings.
- Shape mismatches between requested tickers and returned price columns.
- Weight drift after filtering invalid tickers.
- LLM transport errors (`APIConnectionError`) in UI/API chat flows.

## 9) Existing Safeguards
- Retry/backoff wrappers in fetchers.
- Portfolio validation + ticker normalization.
- Weight alignment and re-normalization in risk handlers.
- yfinance cache path hardening to writable local directory.
- UI exception handling around LLM calls.
- Deterministic tools and consistent error payloads in `ToolResult`.

## 10) Engineering Conventions
- Add new capabilities as tools first; keep schemas explicit.
- Prefer extending `data/` and `quant_engine/` over putting logic in agents.
- Keep tool outputs compact and JSON-serializable.
- Add focused tests for every new handler and regression bug.
- Avoid hidden side effects in handlers.

## 11) Suggested First Tasks for New Engineers
- Add one end-to-end tool and test (schema, handler, integration).
- Improve security master mapping quality for unresolved 13F names.
- Add observability counters (tool latency, failure class, cache hit rate).
- Add async execution for heavy ingestion and large-universe analysis.

## 12) Near-Term Technical Debt to Address
- Move from local SQLite to managed Postgres for team scale.
- Introduce auth, tenancy, and role controls for API/MCP.
- Add central tracing and metrics dashboards.
- Expand risk stack with richer factor and scenario models.

## 13) Architecture Snapshot
```mermaid
flowchart TD
    Client --> API["FastAPI / UI / MCP"]
    API --> Agents["LLM + Rule-based Agents"]
    Agents --> Registry["Tool Registry"]
    Registry --> Tools["Tool Handlers"]
    Tools --> Data["Data Layer"]
    Tools --> QE["Quant Engine"]
    Data --> Ext["SEC / Yahoo / FRED"]
    Data --> Cache["Parquet Cache"]
    Data --> DB["SQLite Portfolio DB"]
```
