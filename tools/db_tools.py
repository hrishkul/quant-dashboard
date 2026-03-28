"""
Database tools — read-only JSON-in / JSON-out tools for querying the portfolio DB.

These tools give the LLM access to hedge fund portfolios stored in the DB.
The LLM can list funds, query holdings, and search across funds.
All tools are strictly READ-ONLY (except ingest and validate).
"""

from __future__ import annotations

from data.portfolio_db import (
    list_funds,
    get_fund_holdings,
    get_fund_top_holdings,
    search_holdings_by_ticker,
    get_fund_tickers_and_weights,
)
from data.hedge_fund_ingest import list_known_funds, ingest_fund, search_fund_cik
from data.ticker_validator import validate_portfolio as _validate_portfolio
from tools import ToolDefinition, ToolResult


def _handle_list_available_funds(params: dict) -> ToolResult:
    """List hedge funds available for ingestion."""
    known = list_known_funds()
    ingested = list_funds()
    ingested_names = {f["name"] for f in ingested}

    data = {
        "available_for_ingestion": [f for f in known if f not in ingested_names],
        "already_ingested": ingested,
    }
    return ToolResult(success=True, data=data)


def _handle_ingest_fund(params: dict) -> ToolResult:
    """Ingest a hedge fund's 13F filing from SEC EDGAR."""
    fund_name = params.get("fund_name")
    if not fund_name:
        return ToolResult(success=False, error="'fund_name' is required.")

    result = ingest_fund(fund_name)
    if "error" in result:
        return ToolResult(success=False, error=result["error"])
    return ToolResult(success=True, data=result)


def _handle_get_fund_holdings(params: dict) -> ToolResult:
    """Get holdings for a specific fund."""
    fund_name = params.get("fund_name")
    top_n = params.get("top_n")

    if not fund_name:
        return ToolResult(success=False, error="'fund_name' is required.")

    if top_n:
        result = get_fund_top_holdings(fund_name, int(top_n))
    else:
        result = get_fund_holdings(fund_name)

    if "error" in result:
        return ToolResult(success=False, error=result["error"])
    return ToolResult(success=True, data=result)


def _handle_get_fund_portfolio(params: dict) -> ToolResult:
    """Get tickers and weights for a fund — ready for analysis tools."""
    fund_name = params.get("fund_name")
    if not fund_name:
        return ToolResult(success=False, error="'fund_name' is required.")

    result = get_fund_tickers_and_weights(fund_name)
    if result is None or "error" in result:
        error = result.get("error", "Fund not found") if result else "Fund not found"
        return ToolResult(success=False, error=error)
    return ToolResult(success=True, data=result)


def _handle_search_ticker_across_funds(params: dict) -> ToolResult:
    """Search which funds hold a specific ticker."""
    ticker = params.get("ticker")
    if not ticker:
        return ToolResult(success=False, error="'ticker' is required.")

    results = search_holdings_by_ticker(ticker)
    return ToolResult(success=True, data={"ticker": ticker, "funds_holding": results})


# ── Tool Definitions ────────────────────────────────────────────

LIST_AVAILABLE_FUNDS = ToolDefinition(
    name="list_available_funds",
    description="List all hedge funds available for analysis. Shows which funds have already been ingested and which are available to ingest from SEC EDGAR 13F filings.",
    parameters={"type": "object", "properties": {}},
    handler=_handle_list_available_funds,
)

INGEST_FUND = ToolDefinition(
    name="ingest_fund",
    description="Ingest a hedge fund's latest 13F filing from SEC EDGAR into the database. This fetches their real portfolio holdings. Available funds: Berkshire Hathaway, Bridgewater Associates, Renaissance Technologies, Citadel Advisors, Two Sigma, DE Shaw, Point72, Millennium Management, AQR Capital, Tiger Global, Pershing Square, Appaloosa Management, Elliott Management, Baupost Group, Soros Fund Management.",
    parameters={
        "type": "object",
        "properties": {
            "fund_name": {"type": "string", "description": "Name of the hedge fund to ingest"},
        },
        "required": ["fund_name"],
    },
    handler=_handle_ingest_fund,
)

GET_FUND_HOLDINGS = ToolDefinition(
    name="get_fund_holdings",
    description="Get the portfolio holdings for an ingested hedge fund. Returns tickers, shares, values, and weights. Use top_n to limit to top holdings.",
    parameters={
        "type": "object",
        "properties": {
            "fund_name": {"type": "string", "description": "Name of the fund"},
            "top_n": {"type": "integer", "description": "Return only top N holdings by weight"},
        },
        "required": ["fund_name"],
    },
    handler=_handle_get_fund_holdings,
)

GET_FUND_PORTFOLIO = ToolDefinition(
    name="get_fund_portfolio",
    description="Get tickers and weights for a fund as arrays — ready to pass to GS Quant analytics tools like gsq_portfolio_analytics or gsq_timeseries_analytics.",
    parameters={
        "type": "object",
        "properties": {
            "fund_name": {"type": "string", "description": "Name of the fund"},
        },
        "required": ["fund_name"],
    },
    handler=_handle_get_fund_portfolio,
)

SEARCH_TICKER_ACROSS_FUNDS = ToolDefinition(
    name="search_ticker_across_funds",
    description="Search which ingested hedge funds hold a specific ticker symbol. Shows each fund's position size and weight.",
    parameters={
        "type": "object",
        "properties": {
            "ticker": {"type": "string", "description": "Ticker symbol to search for"},
        },
        "required": ["ticker"],
    },
    handler=_handle_search_ticker_across_funds,
)

def _handle_search_fund(params: dict) -> ToolResult:
    """Search SEC EDGAR for hedge funds by name."""
    query = params.get("query")
    if not query:
        return ToolResult(success=False, error="'query' is required.")

    results = search_fund_cik(query, max_results=params.get("max_results", 5))
    if not results:
        return ToolResult(
            success=True,
            data={
                "query": query,
                "results": [],
                "message": f"No 13F filers found matching '{query}'. Try a different name.",
            },
        )
    return ToolResult(
        success=True,
        data={
            "query": query,
            "results": results,
            "message": f"Found {len(results)} fund(s). Use ingest_fund with the fund name to load their portfolio.",
        },
    )


SEARCH_FUND = ToolDefinition(
    name="search_fund",
    description="Search SEC EDGAR for any hedge fund or institutional investor by name. Returns matching 13F filers with their CIK and latest filing date. Use this to discover funds not in the pre-loaded list. After finding a fund, use ingest_fund with its name to load the portfolio.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Fund name to search for (e.g. 'Coatue', 'Viking Global', 'Lone Pine')"},
            "max_results": {"type": "integer", "description": "Maximum results to return (default 5)"},
        },
        "required": ["query"],
    },
    handler=_handle_search_fund,
)


def _handle_validate_portfolio(params: dict) -> ToolResult:
    """Validate and clean a portfolio before analysis."""
    tickers = params.get("tickers")
    weights = params.get("weights")
    start = params.get("start", "2020-01-01")
    end = params.get("end")

    if not tickers or not weights:
        return ToolResult(success=False, error="'tickers' and 'weights' are required.")

    result = _validate_portfolio(
        tickers=tickers,
        weights=weights,
        start=start,
        end=end,
        check_prices=params.get("check_prices", True),
    )

    if result.get("valid"):
        return ToolResult(success=True, data=result)
    else:
        return ToolResult(success=False, data=result, error=result.get("error", "Validation failed"))


VALIDATE_PORTFOLIO = ToolDefinition(
    name="validate_portfolio",
    description=(
        "IMPORTANT: Call this BEFORE GS Quant analytics tools (gsq_portfolio_analytics, "
        "gsq_timeseries_analytics) when using tickers from "
        "a 13F filing or any untrusted source. Validates that each ticker has price "
        "data, normalizes ticker symbols (e.g. BRK.B → BRK-B), removes bad tickers, "
        "and redistributes weights. Returns cleaned tickers and weights ready for analysis."
    ),
    parameters={
        "type": "object",
        "properties": {
            "tickers": {"type": "array", "items": {"type": "string"}, "description": "Ticker symbols to validate"},
            "weights": {"type": "array", "items": {"type": "number"}, "description": "Portfolio weights"},
            "start": {"type": "string", "description": "Start date for data check (YYYY-MM-DD)", "default": "2020-01-01"},
            "end": {"type": "string", "description": "End date (YYYY-MM-DD, default today)"},
            "check_prices": {"type": "boolean", "description": "Whether to check yfinance for price data (default true)", "default": True},
        },
        "required": ["tickers", "weights"],
    },
    handler=_handle_validate_portfolio,
)

ALL_TOOLS = [
    LIST_AVAILABLE_FUNDS,
    INGEST_FUND,
    GET_FUND_HOLDINGS,
    GET_FUND_PORTFOLIO,
    SEARCH_TICKER_ACROSS_FUNDS,
    SEARCH_FUND,
    VALIDATE_PORTFOLIO,
]
