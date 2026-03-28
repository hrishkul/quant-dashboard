"""
Tests for market tools — live prices, ESG snapshots, and plotting.

All tests are deterministic and use monkeypatched data fetchers.
"""

from __future__ import annotations

import pandas as pd

from tools.market_tools import (
    _handle_get_live_prices,
    _handle_get_esg_data,
    _handle_plot_price_history,
    _handle_plot_portfolio_performance,
)


def _sample_prices() -> pd.DataFrame:
    idx = pd.date_range("2024-01-02", periods=5, freq="B")
    return pd.DataFrame({
        "AAPL": [100, 102, 101, 103, 104],
        "MSFT": [200, 201, 203, 204, 206],
    }, index=idx)


class TestLivePricesTool:
    def test_live_prices_success(self, monkeypatch):
        def _mock_live_prices(tickers):
            return [
                {"ticker": t, "last_price": 100.0, "change_pct": 1.2}
                for t in tickers
            ]

        monkeypatch.setattr("tools.market_tools._get_live_prices", _mock_live_prices)
        result = _handle_get_live_prices({"tickers": ["AAPL", "MSFT"]})

        assert result.success
        assert result.data["count"] == 2
        assert len(result.data["quotes"]) == 2

    def test_live_prices_missing_tickers(self):
        result = _handle_get_live_prices({})
        assert not result.success


class TestESGTool:
    def test_esg_success(self, monkeypatch):
        def _mock_esg_bulk(tickers):
            return [{
                "ticker": t,
                "environment_score": 12.0,
                "social_score": 10.0,
                "governance_score": 11.0,
                "total_esg": 33.0,
            } for t in tickers]

        monkeypatch.setattr("tools.market_tools.get_esg_data_bulk", _mock_esg_bulk)
        result = _handle_get_esg_data({"tickers": ["AAPL"]})

        assert result.success
        assert result.data["count"] == 1
        assert result.data["esg_snapshots"][0]["total_esg"] == 33.0


class TestPlotTools:
    def test_plot_price_history(self, monkeypatch):
        monkeypatch.setattr("tools.market_tools.get_portfolio_data", lambda *args, **kwargs: _sample_prices())
        result = _handle_plot_price_history({
            "tickers": ["AAPL", "MSFT"],
            "normalize": True,
        })

        assert result.success
        assert "figure" in result.data
        assert len(result.data["figure"]["data"]) == 2
        assert result.data["normalized"] is True

    def test_plot_portfolio_performance(self, monkeypatch):
        prices = _sample_prices()
        monkeypatch.setattr("tools.market_tools.get_portfolio_data", lambda *args, **kwargs: prices)
        monkeypatch.setattr(
            "tools.market_tools.get_price_data",
            lambda ticker, start, end: prices[["AAPL"]].rename(columns={"AAPL": ticker}),
        )

        result = _handle_plot_portfolio_performance({
            "tickers": ["AAPL", "MSFT"],
            "weights": [0.5, 0.5],
            "benchmark": "SPY",
        })

        assert result.success
        assert "figure" in result.data
        assert "metrics" in result.data
        assert result.data["benchmark"] == "SPY"

    def test_plot_portfolio_invalid_weights(self):
        result = _handle_plot_portfolio_performance({
            "tickers": ["AAPL", "MSFT"],
            "weights": [1.0],
        })
        assert not result.success
