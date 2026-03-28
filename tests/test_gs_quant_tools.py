"""
Tests for GS Quant tools wrapper layer.

These tests do not require gs_quant installation; they monkeypatch
the local dynamic import helper with deterministic stand-ins.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tools.gs_quant_tools import (
    _handle_gsq_session_status,
    _handle_gsq_timeseries_analytics,
    _handle_gsq_portfolio_analytics,
    _handle_gsq_macro_overlay,
)


def _fake_ts_funcs():
    def _returns(s: pd.Series):
        return s.pct_change().dropna()

    def _volatility(s: pd.Series, w: int):
        rets = s.pct_change().dropna()
        return rets.rolling(w, min_periods=2).std() * np.sqrt(252)

    def _max_drawdown(s: pd.Series, w: int):
        roll_max = s.rolling(w, min_periods=2).max()
        dd = (s - roll_max) / roll_max
        return dd

    def _sharpe_ratio(s: pd.Series, w: int):
        rets = s.pct_change().dropna()
        mean = rets.rolling(w, min_periods=2).mean()
        vol = rets.rolling(w, min_periods=2).std()
        out = mean / vol.replace(0, np.nan) * np.sqrt(252)
        return out

    def _moving_average(s: pd.Series, w: int):
        return s.rolling(w, min_periods=2).mean()

    def _macd(s: pd.Series):
        fast = s.ewm(span=12, adjust=False).mean()
        slow = s.ewm(span=26, adjust=False).mean()
        return fast - slow

    def _zscores(s: pd.Series, w: int):
        mu = s.rolling(w, min_periods=2).mean()
        sd = s.rolling(w, min_periods=2).std()
        return (s - mu) / sd.replace(0, np.nan)

    return {
        "returns": _returns,
        "volatility": _volatility,
        "max_drawdown": _max_drawdown,
        "sharpe_ratio": _sharpe_ratio,
        "moving_average": _moving_average,
        "macd": _macd,
        "zscores": _zscores,
    }


def _mock_prices():
    idx = pd.date_range("2024-01-02", periods=120, freq="B")
    return pd.DataFrame({
        "AAPL": np.linspace(100, 140, len(idx)),
        "MSFT": np.linspace(200, 260, len(idx)),
        "GOOG": np.linspace(90, 110, len(idx)),
    }, index=idx)


class TestGSQSessionStatus:
    def test_no_credentials_stays_open_mode(self):
        result = _handle_gsq_session_status({})
        assert result.success
        assert result.data["mode"] in {"open_data_only", "session_backed"}


class TestGSQTimeseriesAnalytics:
    def test_success_with_monkeypatched_ts(self, monkeypatch):
        monkeypatch.setattr("tools.gs_quant_tools._get_ts_functions", _fake_ts_funcs)
        monkeypatch.setattr("tools.gs_quant_tools.get_portfolio_data", lambda *args, **kwargs: _mock_prices())

        result = _handle_gsq_timeseries_analytics({
            "tickers": ["AAPL", "MSFT"],
            "window": 20,
        })
        assert result.success
        assert result.data["library"] == "gs_quant"
        assert len(result.data["results"]) >= 2

    def test_missing_tickers_fails(self):
        result = _handle_gsq_timeseries_analytics({})
        assert not result.success


class TestGSQPortfolioAnalytics:
    def test_success(self, monkeypatch):
        monkeypatch.setattr("tools.gs_quant_tools._get_ts_functions", _fake_ts_funcs)
        monkeypatch.setattr("tools.gs_quant_tools.get_portfolio_data", lambda *args, **kwargs: _mock_prices())

        result = _handle_gsq_portfolio_analytics({
            "tickers": ["AAPL", "MSFT", "GOOG"],
            "weights": [0.4, 0.3, 0.3],
            "window": 20,
        })
        assert result.success
        assert "metrics" in result.data
        assert "tickers_used" in result.data
        assert abs(sum(result.data["weights_used"]) - 1.0) < 1e-6

    def test_length_mismatch_fails(self):
        result = _handle_gsq_portfolio_analytics({
            "tickers": ["AAPL", "MSFT"],
            "weights": [1.0],
        })
        assert not result.success


class TestGSQMacroOverlay:
    def test_macro_overlay_success(self, monkeypatch):
        monkeypatch.setattr("tools.gs_quant_tools._get_ts_functions", _fake_ts_funcs)

        def _mock_fred(series_id, start, end):
            idx = pd.date_range("2023-01-01", periods=120, freq="B")
            base = np.linspace(1.0, 2.0, len(idx))
            return pd.Series(base, index=idx, name=series_id)

        monkeypatch.setattr("tools.gs_quant_tools.get_fred_series", _mock_fred)

        result = _handle_gsq_macro_overlay({
            "series_ids": ["DGS10", "DGS2"],
            "window": 30,
        })
        assert result.success
        assert len(result.data["results"]) == 2
