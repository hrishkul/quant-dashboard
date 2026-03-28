"""
FastAPI application — full API with tool and agent endpoints.
"""

import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import settings
from tools.registry import default_registry
from agents.orchestrator import Orchestrator
from mcp_server.routes import router as mcp_router

# ── Logging ─────────────────────────────────────────────────────

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(name)-25s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

# ── App ─────────────────────────────────────────────────────────

app = FastAPI(
    title="Quant OS",
    description="Conversational financial analytics with a tool-calling LLM and deterministic quant/data tools",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

orchestrator = Orchestrator(default_registry)
app.include_router(mcp_router)

# ── Pydantic models ─────────────────────────────────────────────


class ToolInvokeRequest(BaseModel):
    tool_name: str
    params: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    query: str
    tickers: list[str] = Field(default_factory=list)
    weights: list[float] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)


# ── Root & Health ───────────────────────────────────────────────


@app.get("/")
async def root():
    return {
        "name": "Quant OS",
        "version": "0.1.0",
        "endpoints": {
            "health": "/health",
            "docs": "/docs",
            "tools": "/api/tools",
            "tool_invoke": "/api/tools/invoke",
            "chat": "/api/chat",
            "live_prices": "/api/market/live",
            "esg_data": "/api/market/esg",
            "plot_prices": "/api/plot/prices",
            "plot_portfolio": "/api/plot/portfolio",
            "gsq_session_status": "/api/gsq/session",
            "gsq_timeseries": "/api/gsq/timeseries",
            "gsq_portfolio": "/api/gsq/portfolio",
            "gsq_macro": "/api/gsq/macro",
        },
    }


@app.get("/health")
async def health():
    return {"status": "ok", "version": "0.1.0", "tools_registered": len(default_registry.tool_names)}


# ── Tool endpoints ──────────────────────────────────────────────


@app.get("/api/tools")
async def list_tools():
    """List all available tools and their schemas."""
    return {"tools": default_registry.list_tools()}


@app.post("/api/tools/invoke")
async def invoke_tool(request: ToolInvokeRequest):
    """Invoke a specific tool directly."""
    result = default_registry.invoke(request.tool_name, request.params)
    return result.to_dict()


# ── Chat / Orchestrator endpoint ────────────────────────────────

# Initialize LLM agent if API key is available
_llm_agent = None
if settings.OPENAI_API_KEY:
    try:
        from agents.llm_agent import ConversationalAgent
        _llm_agent = ConversationalAgent(default_registry)
        logger.info("LLM agent initialized with model: %s", settings.OPENAI_MODEL)
    except Exception as e:
        logger.warning("Failed to initialize LLM agent: %s", e)


class ConversationalChatRequest(BaseModel):
    """Fully conversational — only a message is required."""
    message: str
    conversation_history: list[dict[str, str]] = Field(
        default_factory=list,
        description="Previous messages: [{'role': 'user'|'assistant', 'content': '...'}, ...]",
    )


@app.post("/api/chat")
async def chat(request: ConversationalChatRequest):
    """
    Fully conversational chat. No upfront parameters required.
    The LLM extracts tickers, weights, dates, etc. from the conversation
    and calls tools automatically.
    """
    if not _llm_agent:
        raise HTTPException(
            status_code=503,
            detail="LLM agent not available. Set OPENAI_API_KEY in .env",
        )

    result = _llm_agent.chat(
        user_message=request.message,
        conversation_history=request.conversation_history,
    )
    return {
        "mode": "llm",
        "model": settings.OPENAI_MODEL,
        "response": result["response"],
        "tool_calls": result["tool_calls"],
        "tool_results": result["tool_results"],
    }


@app.post("/api/chat/orchestrator")
async def chat_orchestrator(request: ChatRequest):
    """Legacy orchestrator endpoint (deprecated in GS Quant-only runtime)."""
    raise HTTPException(
        status_code=410,
        detail=(
            "Legacy orchestrator is deprecated. Use /api/chat for LLM tool orchestration "
            "or GS Quant endpoints under /api/gsq/*."
        ),
    )


# ── Convenience API routes ──────────────────────────────────────


class PortfolioRequest(BaseModel):
    tickers: list[str]
    weights: list[float]
    start: str = "2020-01-01"
    end: str | None = None


@app.post("/api/portfolio/metrics")
async def portfolio_metrics(request: PortfolioRequest):
    """Quick portfolio metrics via GS Quant analytics."""
    result = default_registry.invoke("gsq_portfolio_analytics", {
        "tickers": request.tickers,
        "weights": request.weights,
        "start": request.start,
        "end": request.end,
        "include_series": False,
    })
    return result.to_dict()


class OptimizeRequest(BaseModel):
    tickers: list[str]
    method: str = "max_sharpe"
    start: str = "2020-01-01"
    end: str | None = None
    max_volatility: float | None = None


@app.post("/api/portfolio/optimize")
async def optimize(request: OptimizeRequest):
    """Legacy optimization endpoint (deprecated in GS Quant-only runtime)."""
    raise HTTPException(
        status_code=410,
        detail=(
            "Optimization endpoint is deprecated in GS Quant-only mode. "
            "Use /api/gsq/portfolio for supported GS Quant analytics."
        ),
    )


class StressRequest(BaseModel):
    tickers: list[str]
    weights: list[float]
    test_type: str = "historical"
    crisis_name: str = "COVID_2020"
    start: str = "2018-01-01"


@app.post("/api/stress")
async def stress_test(request: StressRequest):
    """Legacy stress endpoint (deprecated in GS Quant-only runtime)."""
    raise HTTPException(
        status_code=410,
        detail=(
            "Stress endpoint is deprecated in GS Quant-only mode. "
            "Use /api/gsq/macro and /api/gsq/portfolio for supported analytics."
        ),
    )


class MarketTickersRequest(BaseModel):
    tickers: list[str]


@app.post("/api/market/live")
async def market_live(request: MarketTickersRequest):
    """Get live quote snapshots for tickers."""
    result = default_registry.invoke("get_live_prices", {"tickers": request.tickers})
    return result.to_dict()


@app.post("/api/market/esg")
async def market_esg(request: MarketTickersRequest):
    """Get ESG snapshots for tickers."""
    result = default_registry.invoke("get_esg_data", {"tickers": request.tickers})
    return result.to_dict()


class PlotPriceRequest(BaseModel):
    tickers: list[str]
    start: str = "2020-01-01"
    end: str | None = None
    normalize: bool = True
    max_points: int = 750


@app.post("/api/plot/prices")
async def plot_prices(request: PlotPriceRequest):
    """Generate price history chart payload."""
    params: dict[str, Any] = {
        "tickers": request.tickers,
        "start": request.start,
        "normalize": request.normalize,
        "max_points": request.max_points,
    }
    if request.end:
        params["end"] = request.end
    result = default_registry.invoke("plot_price_history", params)
    return result.to_dict()


class PlotPortfolioRequest(BaseModel):
    tickers: list[str]
    weights: list[float]
    start: str = "2020-01-01"
    end: str | None = None
    benchmark: str | None = None
    max_points: int = 750


@app.post("/api/plot/portfolio")
async def plot_portfolio(request: PlotPortfolioRequest):
    """Generate portfolio performance chart payload."""
    params: dict[str, Any] = {
        "tickers": request.tickers,
        "weights": request.weights,
        "start": request.start,
        "max_points": request.max_points,
    }
    if request.end:
        params["end"] = request.end
    if request.benchmark:
        params["benchmark"] = request.benchmark
    result = default_registry.invoke("plot_portfolio_performance", params)
    return result.to_dict()


class GSQSessionRequest(BaseModel):
    client_id: str | None = None
    client_secret: str | None = None
    environment: str = "prod"


@app.post("/api/gsq/session")
async def gsq_session(request: GSQSessionRequest):
    """Initialize/check gs-quant session status."""
    result = default_registry.invoke("gsq_session_status", request.model_dump())
    return result.to_dict()


class GSQTimeseriesRequest(BaseModel):
    tickers: list[str]
    start: str = "2020-01-01"
    end: str | None = None
    window: int = 22
    include_series: bool = False


@app.post("/api/gsq/timeseries")
async def gsq_timeseries(request: GSQTimeseriesRequest):
    """Run gs-quant timeseries analytics on tickers."""
    result = default_registry.invoke("gsq_timeseries_analytics", request.model_dump())
    return result.to_dict()


class GSQPortfolioRequest(BaseModel):
    tickers: list[str]
    weights: list[float]
    start: str = "2020-01-01"
    end: str | None = None
    window: int = 22
    include_series: bool = True


@app.post("/api/gsq/portfolio")
async def gsq_portfolio(request: GSQPortfolioRequest):
    """Run gs-quant portfolio analytics."""
    result = default_registry.invoke("gsq_portfolio_analytics", request.model_dump())
    return result.to_dict()


class GSQMacroRequest(BaseModel):
    series_ids: list[str] = Field(default_factory=lambda: ["DGS10", "DGS2", "VIXCLS"])
    start: str = "2018-01-01"
    end: str | None = None
    window: int = 60


@app.post("/api/gsq/macro")
async def gsq_macro(request: GSQMacroRequest):
    """Run gs-quant macro overlay analytics on FRED series."""
    result = default_registry.invoke("gsq_macro_overlay", request.model_dump())
    return result.to_dict()
