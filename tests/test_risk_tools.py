"""
Tests for tools.risk_tools wrapper handlers.

These tests monkeypatch data fetchers to avoid network calls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tools.risk_tools import _handle_compute_var, _handle_get_factor_exposure


def _prices(columns: list[str]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-02", periods=6, freq="B")
    base = {
        "AAPL": [100, 101, 103, 102, 104, 105],
        "MSFT": [200, 201, 202, 203, 205, 206],
        "SPY": [400, 402, 401, 403, 404, 406],
    }
    data = {c: base[c] for c in columns}
    return pd.DataFrame(data, index=idx)


class TestComputeVarWrapper:
    def test_normalizes_weights_and_uses_available_subset(self, monkeypatch):
        # BAD is dropped because it's not returned by the price fetcher.
        monkeypatch.setattr(
            "tools.risk_tools.get_portfolio_data",
            lambda tickers, start, end: _prices(["AAPL", "MSFT"]),
        )

        result = _handle_compute_var({
            "tickers": ["AAPL", "MSFT", "BAD"],
            "weights": [0.4, 0.4, 0.2],
            "confidence": 0.95,
        })

        assert result.success
        assert result.data["tickers_used"] == ["AAPL", "MSFT"]
        assert np.isclose(sum(result.data["weights_used"]), 1.0)
        assert "value_at_risk" in result.data
        assert "expected_shortfall" in result.data

    def test_fails_when_fewer_than_two_tickers_survive(self, monkeypatch):
        monkeypatch.setattr(
            "tools.risk_tools.get_portfolio_data",
            lambda tickers, start, end: _prices(["AAPL"]),
        )

        result = _handle_compute_var({
            "tickers": ["AAPL", "BAD"],
            "weights": [0.6, 0.4],
        })

        assert not result.success
        assert "Need at least 2" in result.error


class TestFactorExposureWrapper:
    def test_normalizes_weights_for_beta_path(self, monkeypatch):
        monkeypatch.setattr(
            "tools.risk_tools.get_portfolio_data",
            lambda tickers, start, end: _prices(["AAPL", "MSFT"]),
        )
        monkeypatch.setattr(
            "tools.risk_tools.get_price_data",
            lambda ticker, start, end: _prices(["SPY"]).rename(columns={"SPY": ticker}),
        )

        result = _handle_get_factor_exposure({
            "tickers": ["AAPL", "MSFT", "BAD"],
            "weights": [0.5, 0.3, 0.2],
            "benchmark": "SPY",
        })

        assert result.success
        assert result.data["tickers_used"] == ["AAPL", "MSFT"]
        assert np.isclose(sum(result.data["weights_used"]), 1.0)
        assert "portfolio_beta" in result.data
        assert set(result.data["asset_betas"].keys()) == {"AAPL", "MSFT"}
