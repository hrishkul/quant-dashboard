"""
Streamlit UI — Quant OS (conversational)

Pure chat interface. No upfront parameter selection.
The LLM extracts tickers, weights, dates from conversation and manages
portfolio state across turns.
"""

import sys
import json
import time
import uuid
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, ".")

from config import settings
from tools.registry import default_registry

# ── Page Config ─────────────────────────────────────────────────

st.set_page_config(
    page_title="Quant OS",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ─────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        padding: 1.2rem 2rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .main-header h1 {
        font-size: 1.6rem;
        font-weight: 700;
        margin: 0;
        background: linear-gradient(90deg, #00d2ff, #3a7bd5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .main-header p {
        color: #a0aec0;
        margin: 0.2rem 0 0;
        font-size: 0.85rem;
    }
    .tool-pill {
        display: inline-block;
        background: #1e293b;
        color: #63b3ed;
        padding: 0.15rem 0.6rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 500;
        margin: 0.1rem;
        border: 1px solid #334155;
    }
</style>
""", unsafe_allow_html=True)


# ── Session State ───────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "llm_history" not in st.session_state:
    st.session_state.llm_history = []  # OpenAI-compatible message history
if "chat_session_id" not in st.session_state:
    st.session_state.chat_session_id = str(uuid.uuid4())


# ── LLM Agent ───────────────────────────────────────────────────

@st.cache_resource
def get_llm_agent():
    if settings.OPENAI_API_KEY:
        try:
            from agents.llm_agent import ConversationalAgent
            return ConversationalAgent(default_registry)
        except Exception as e:
            st.error(f"Failed to initialize LLM: {e}")
            return None
    return None

llm_agent = get_llm_agent()


def _append_request_log(payload: dict) -> None:
    """
    Persist one request/response log entry as JSONL.

    Logs are written under nb_service/logs inside the runtime container.
    """
    log_dir = Path("nb_service/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    date_suffix = datetime.now(timezone.utc).strftime("%Y%m%d")
    log_path = log_dir / f"streamlit_requests_{date_suffix}.jsonl"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, default=str) + "\n")


def _safe_float(value):
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _render_plot(fig: go.Figure, title: str) -> None:
    import random
    st.markdown(f"**{title}**")
    st.plotly_chart(fig, use_container_width=True, key=random.random())


def _build_ad_hoc_figure(tool_name: str, data: dict) -> tuple[go.Figure | None, str]:
    """Build a Plotly figure from known analysis tool outputs."""
    if not isinstance(data, dict):
        return None, ""

    if tool_name == "get_portfolio_returns":
        dates = data.get("dates", [])
        daily = data.get("daily_returns", [])
        cum = data.get("cumulative_returns", [])
        if dates and daily and cum and len(dates) == len(daily) == len(cum):
            fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.1,
                subplot_titles=("Daily Returns", "Cumulative Returns"),
            )
            fig.add_trace(go.Scatter(x=dates, y=daily, mode="lines", name="Daily"), row=1, col=1)
            fig.add_trace(go.Scatter(x=dates, y=cum, mode="lines", name="Cumulative"), row=2, col=1)
            fig.update_layout(height=560, template="plotly_white", showlegend=False)
            return fig, "Portfolio Return Series"

    if tool_name == "get_correlation_matrix":
        tickers = data.get("tickers", [])
        corr = data.get("correlation_matrix", [])
        if tickers and corr:
            fig = go.Figure(data=go.Heatmap(
                z=corr,
                x=tickers,
                y=tickers,
                zmin=-1,
                zmax=1,
                colorscale="RdBu",
                colorbar={"title": "Corr"},
            ))
            fig.update_layout(template="plotly_white")
            return fig, "Correlation Heatmap"

    if tool_name == "optimize_portfolio":
        weights = data.get("optimal_weights", {})
        if isinstance(weights, dict) and weights:
            items = sorted(weights.items(), key=lambda x: x[1], reverse=True)
            fig = go.Figure(data=go.Bar(x=[i[0] for i in items], y=[i[1] for i in items]))
            fig.update_layout(template="plotly_white", yaxis_title="Weight")
            return fig, "Optimized Weights"

    if tool_name == "get_efficient_frontier":
        pts = data.get("frontier_points", [])
        if isinstance(pts, list) and pts:
            x = [p.get("volatility") for p in pts]
            y = [p.get("target_return") for p in pts]
            c = [p.get("sharpe") for p in pts]
            fig = go.Figure(data=go.Scatter(
                x=x,
                y=y,
                mode="markers+lines",
                marker={"size": 8, "color": c, "colorscale": "Viridis", "showscale": True, "colorbar": {"title": "Sharpe"}},
                name="Frontier",
            ))
            fig.update_layout(template="plotly_white", xaxis_title="Volatility", yaxis_title="Expected Return")
            return fig, "Efficient Frontier"

    if tool_name == "compute_var":
        var_val = _safe_float(data.get("value_at_risk"))
        es_val = _safe_float(data.get("expected_shortfall"))
        if var_val is not None and es_val is not None:
            fig = go.Figure(data=go.Bar(
                x=["VaR", "Expected Shortfall"],
                y=[var_val * 100, es_val * 100],
            ))
            fig.update_layout(template="plotly_white", yaxis_title="Return %")
            return fig, "Downside Risk Metrics"

    if tool_name == "get_factor_exposure":
        betas = data.get("asset_betas", {})
        p_beta = _safe_float(data.get("portfolio_beta"))
        if isinstance(betas, dict) and betas:
            items = sorted(betas.items(), key=lambda x: x[1], reverse=True)
            fig = go.Figure(data=go.Bar(x=[i[0] for i in items], y=[i[1] for i in items], name="Asset Beta"))
            if p_beta is not None:
                fig.add_hline(y=p_beta, line_dash="dash", annotation_text=f"Portfolio beta: {p_beta:.2f}")
            fig.update_layout(template="plotly_white", yaxis_title="Beta")
            return fig, "Factor Exposure"

    if tool_name == "run_stress_test":
        test_type = data.get("test_type")
        if test_type == "historical":
            total = _safe_float(data.get("crisis_total_return"))
            mdd = _safe_float(data.get("max_drawdown"))
            if total is not None and mdd is not None:
                fig = go.Figure(data=go.Bar(
                    x=["Crisis Return", "Max Drawdown"],
                    y=[total * 100, mdd * 100],
                ))
                fig.update_layout(template="plotly_white", yaxis_title="Return %")
                return fig, "Historical Stress Outcome"
        if test_type == "custom_shock":
            contrib = data.get("per_asset_contribution", {})
            if isinstance(contrib, dict) and contrib:
                items = sorted(contrib.items(), key=lambda x: x[1])
                fig = go.Figure(data=go.Bar(x=[i[0] for i in items], y=[i[1] for i in items]))
                fig.update_layout(template="plotly_white", yaxis_title="Contribution")
                return fig, "Custom Shock Contributions"
        if test_type == "monte_carlo":
            pct = data.get("percentiles", {})
            if isinstance(pct, dict) and pct:
                def _pnum(k: str) -> int:
                    return int(k[1:]) if k.startswith("p") and k[1:].isdigit() else 999
                keys = sorted(pct.keys(), key=_pnum)
                vals = [pct[k] * 100 for k in keys if _safe_float(pct[k]) is not None]
                labels = [k.upper() for k in keys if _safe_float(pct[k]) is not None]
                if vals:
                    fig = go.Figure(data=go.Bar(x=labels, y=vals))
                    fig.update_layout(template="plotly_white", yaxis_title="Terminal Return %")
                    return fig, "Monte Carlo Percentiles"

    if tool_name == "calculate_portfolio_metrics":
        metric_map = {
            "total_return": "Total Return",
            "annualized_volatility": "Volatility",
            "sharpe_ratio": "Sharpe",
            "max_drawdown": "Max Drawdown",
            "var_95": "VaR 95%",
        }
        labels = []
        values = []
        for key, label in metric_map.items():
            v = _safe_float(data.get(key))
            if v is not None:
                labels.append(label)
                values.append(v)
        if labels:
            fig = go.Figure(data=go.Bar(x=labels, y=values))
            fig.update_layout(template="plotly_white")
            return fig, "Portfolio Metrics"

    if tool_name == "clone_backtester":
        perf = data.get("performance", {})
        if isinstance(perf, dict) and perf:
            labels = []
            values = []
            for key in ["total_return", "annualized_return", "annualized_volatility", "max_drawdown"]:
                v = _safe_float(perf.get(key))
                if v is not None:
                    labels.append(key.replace("_", " ").title())
                    values.append(v)
            if labels:
                fig = go.Figure(data=go.Bar(x=labels, y=values))
                fig.update_layout(template="plotly_white", yaxis_title="%")
                return fig, "Clone Backtest Performance"

    if tool_name == "gsq_portfolio_analytics":
        series = data.get("series", {})
        dates = series.get("dates", []) if isinstance(series, dict) else []
        idx = series.get("portfolio_index", []) if isinstance(series, dict) else []
        if dates and idx and len(dates) == len(idx):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=dates, y=idx, mode="lines", name="Portfolio Index"))
            fig.update_layout(template="plotly_white", yaxis_title="Indexed Level")
            return fig, "GS Quant Portfolio Index"

    if tool_name == "gsq_timeseries_analytics":
        rows = data.get("results", [])
        if isinstance(rows, list) and rows:
            tickers = []
            returns = []
            for row in rows:
                ticker = row.get("ticker")
                p_ret = _safe_float(row.get("period_return"))
                if ticker and p_ret is not None:
                    tickers.append(ticker)
                    returns.append(p_ret * 100)
            if tickers:
                fig = go.Figure(data=go.Bar(x=tickers, y=returns))
                fig.update_layout(template="plotly_white", yaxis_title="Period Return %")
                return fig, "GS Quant Cross-Ticker Performance"

    if tool_name == "gsq_macro_overlay":
        rows = data.get("results", [])
        if isinstance(rows, list) and rows:
            labels = []
            values = []
            for row in rows:
                sid = row.get("series_id")
                z = _safe_float(row.get("zscore"))
                if sid and z is not None:
                    labels.append(sid)
                    values.append(z)
            if labels:
                fig = go.Figure(data=go.Bar(x=labels, y=values))
                fig.add_hline(y=0, line_dash="dash")
                fig.update_layout(template="plotly_white", yaxis_title="Z-Score")
                return fig, "GS Quant Macro Overlay"

    return None, ""


def _render_tool_results(tool_results: list[dict]) -> None:
    """Render structured tool outputs (charts + tables) in chat."""
    if not tool_results:
        return

    for tr in tool_results:
        if not tr.get("success"):
            continue

        tool_name = tr.get("tool_name", "tool")
        data = tr.get("data") or {}

        # Generic figure renderer for plotting tools
        if isinstance(data, dict) and isinstance(data.get("figure"), dict):
            try:
                fig = go.Figure(data["figure"])
                title = tool_name.replace("_", " ").title()
                _render_plot(fig, title)
            except Exception as e:
                st.warning(f"Could not render chart from `{tool_name}`: {e}")
            continue

        # Ad hoc charting for analysis tools that return structured data
        auto_fig, auto_title = _build_ad_hoc_figure(tool_name, data)
        if auto_fig is not None:
            _render_plot(auto_fig, auto_title or tool_name.replace("_", " ").title())

        # Market snapshots: live prices
        if tool_name == "get_live_prices":
            quotes = data.get("quotes", [])
            if isinstance(quotes, list) and quotes:
                df = pd.DataFrame(quotes)
                cols = [
                    "ticker", "last_price", "previous_close",
                    "change", "change_pct", "market_state", "as_of",
                ]
                show_cols = [c for c in cols if c in df.columns]
                st.markdown("**Live Prices**")
                st.dataframe(df[show_cols], use_container_width=True, hide_index=True)
            continue

        # Market snapshots: ESG
        if tool_name == "get_esg_data":
            snapshots = data.get("esg_snapshots", [])
            if isinstance(snapshots, list) and snapshots:
                df = pd.DataFrame(snapshots)
                cols = [
                    "ticker", "total_esg", "environment_score",
                    "social_score", "governance_score",
                    "highest_controversy", "as_of",
                ]
                show_cols = [c for c in cols if c in df.columns]
                st.markdown("**ESG Snapshots**")
                st.dataframe(df[show_cols], use_container_width=True, hide_index=True)


# ── Header ──────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>📈 Quant OS</h1>
    <p>Chat naturally about portfolio analytics — no setup required</p>
</div>
""", unsafe_allow_html=True)

if not llm_agent:
    st.error(
        "**OPENAI_API_KEY not configured.** "
        "Add it to your `.env` file and restart:\n"
        "```\nOPENAI_API_KEY=sk-your-key-here\n```"
    )
    st.stop()


# ── Sidebar: Minimal ────────────────────────────────────────────

with st.sidebar:
    st.markdown(f"**Model:** `{settings.OPENAI_MODEL}`")
    st.markdown(f"**Tools:** `{len(default_registry.tool_names)}`")

    st.markdown("---")
    st.markdown("#### 🛠️ Available Tools")
    for name in default_registry.tool_names:
        st.markdown(f"<span class='tool-pill'>{name}</span>", unsafe_allow_html=True)

    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.llm_history = []
        st.rerun()

    st.markdown("---")
    st.markdown("#### 💡 Try asking")
    prompts = [
        "Analyze AAPL, MSFT, GOOG with equal weights",
        "Optimize my portfolio for maximum Sharpe",
        "What's my VaR at 99% confidence?",
        "How would this portfolio do during COVID?",
        "Run a Monte Carlo stress test",
        "Show me the correlation matrix",
    ]
    for p in prompts:
        st.caption(f"• {p}")


# ── Chat History ────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("tool_results"):
            _render_tool_results(msg["tool_results"])

        # Show tool calls for assistant messages
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            tool_calls = msg["tool_calls"]
            label = f"🔧 {len(tool_calls)} tool call{'s' if len(tool_calls) > 1 else ''}"
            with st.expander(label):
                for tc in tool_calls:
                    st.markdown(f"**`{tc['tool_name']}`**")
                    st.code(json.dumps(tc["arguments"], indent=2), language="json")


# ── Chat Input ──────────────────────────────────────────────────

user_input = st.chat_input("Ask me anything about portfolio analytics...")

if user_input:
    request_id = str(uuid.uuid4())
    started_at = time.time()
    error_text = None

    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Call LLM
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = llm_agent.chat(
                    user_message=user_input,
                    conversation_history=st.session_state.llm_history,
                )
                response_text = result["response"]
                tool_calls = result.get("tool_calls", [])
                tool_results = result.get("tool_results", [])
            except Exception as e:
                response_text = f"LLM call failed: {e}"
                tool_calls = []
                tool_results = []
                error_text = str(e)
                st.error(response_text)

            st.markdown(response_text)
            _render_tool_results(tool_results)

            if tool_calls:
                label = f"🔧 {len(tool_calls)} tool call{'s' if len(tool_calls) > 1 else ''}"
                with st.expander(label):
                    for tc in tool_calls:
                        st.markdown(f"**`{tc['tool_name']}`**")
                        st.code(json.dumps(tc["arguments"], indent=2), language="json")

    # Update conversation state
    st.session_state.messages.append({
        "role": "assistant",
        "content": response_text,
        "tool_calls": tool_calls,
        "tool_results": tool_results,
    })

    # Update OpenAI-compatible history for multi-turn
    st.session_state.llm_history.append({"role": "user", "content": user_input})
    st.session_state.llm_history.append({"role": "assistant", "content": response_text})

    # Persistent request logging (input + output + tool traces)
    try:
        _append_request_log({
            "event": "streamlit_chat_request",
            "request_id": request_id,
            "chat_session_id": st.session_state.chat_session_id,
            "logged_at_utc": datetime.now(timezone.utc).isoformat(),
            "latency_ms": round((time.time() - started_at) * 1000, 2),
            "success": error_text is None,
            "error": error_text,
            "model": settings.OPENAI_MODEL,
            "user_input": user_input,
            "assistant_response": response_text,
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "message_count": len(st.session_state.messages),
            "history_count": len(st.session_state.llm_history),
        })
    except Exception as log_error:
        st.warning(f"Request log write failed: {log_error}")
