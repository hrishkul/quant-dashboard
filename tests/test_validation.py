"""
Tests for data.ticker_validator — portfolio validation gate.

These tests do NOT check live price data (check_prices=False)
to keep them fast and offline.
"""

import pytest

from data.ticker_validator import validate_portfolio


class TestValidatePortfolio:
    """Tests for validate_portfolio with check_prices=False."""

    def test_valid_portfolio_passes(self):
        result = validate_portfolio(
            tickers=["AAPL", "MSFT", "GOOG"],
            weights=[0.4, 0.3, 0.3],
            check_prices=False,
        )
        assert result["valid"] is True
        assert result["valid_count"] == 3
        assert len(result["removed"]) == 0

    def test_normalizes_tickers(self):
        """BRK.B should be normalized to BRK-B."""
        result = validate_portfolio(
            tickers=["BRK.B", "AAPL"],
            weights=[0.5, 0.5],
            check_prices=False,
        )
        assert result["valid"] is True
        assert "BRK-B" in result["tickers"]
        assert "BRK.B" not in result["tickers"]

    def test_empty_tickers_fails(self):
        result = validate_portfolio(tickers=[], weights=[], check_prices=False)
        assert result["valid"] is False
        assert "error" in result

    def test_length_mismatch_fails(self):
        result = validate_portfolio(
            tickers=["AAPL", "MSFT"],
            weights=[0.5],
            check_prices=False,
        )
        assert result["valid"] is False
        assert "error" in result
        assert "count" in result["error"].lower()

    def test_removes_known_delisted(self):
        result = validate_portfolio(
            tickers=["AAPL", "YHOO", "MSFT"],
            weights=[0.4, 0.2, 0.4],
            check_prices=False,
        )
        assert result["valid"] is True
        assert "YHOO" not in result["tickers"]
        assert len(result["removed"]) == 1
        assert result["removed"][0]["ticker"] == "YHOO"

    def test_weight_redistribution(self):
        """After removing tickers, weights should re-sum to 1.0."""
        result = validate_portfolio(
            tickers=["AAPL", "YHOO", "MSFT"],
            weights=[0.4, 0.2, 0.4],
            check_prices=False,
        )
        assert result["valid"] is True
        assert abs(sum(result["weights"]) - 1.0) < 1e-6

    def test_minimum_positions_enforced(self):
        """If too few valid positions remain, validation fails."""
        result = validate_portfolio(
            tickers=["YHOO"],  # only delisted tickers
            weights=[1.0],
            check_prices=False,
            min_positions=2,
        )
        assert result["valid"] is False

    def test_zero_weight_removed(self):
        result = validate_portfolio(
            tickers=["AAPL", "MSFT", "GOOG"],
            weights=[0.5, 0.0, 0.5],
            check_prices=False,
        )
        assert result["valid"] is True
        assert "MSFT" not in result["tickers"]

    def test_weights_already_correct(self):
        """Weights that already sum to 1.0 should be preserved proportionally."""
        result = validate_portfolio(
            tickers=["AAPL", "MSFT"],
            weights=[0.6, 0.4],
            check_prices=False,
        )
        assert result["valid"] is True
        assert abs(result["weights"][0] - 0.6) < 1e-6
        assert abs(result["weights"][1] - 0.4) < 1e-6

    def test_negative_weight_sum_fails(self):
        result = validate_portfolio(
            tickers=["AAPL", "MSFT"],
            weights=[-0.5, -0.5],
            check_prices=False,
        )
        assert result["valid"] is False

    def test_result_structure(self):
        """Result dict should always have required keys."""
        result = validate_portfolio(
            tickers=["AAPL"],
            weights=[1.0],
            check_prices=False,
            min_positions=1,
        )
        assert "valid" in result
        assert "tickers" in result
        assert "weights" in result
        assert "removed" in result
        assert "warnings" in result
        assert "original_count" in result
        assert "valid_count" in result

    def test_fb_corrected_to_meta(self):
        """FB should be corrected to META via ADR corrections."""
        result = validate_portfolio(
            tickers=["FB", "AAPL"],
            weights=[0.5, 0.5],
            check_prices=False,
        )
        assert result["valid"] is True
        assert "META" in result["tickers"]
        assert "FB" not in result["tickers"]

    def test_price_check_uses_shared_result_for_duplicate_tickers(self, monkeypatch):
        calls = {"count": 0}

        def _mock_get_price_data(ticker, start, end):
            calls["count"] += 1
            import pandas as pd
            idx = pd.date_range("2024-01-02", periods=8, freq="B")
            return pd.DataFrame({ticker: [100 + i for i in range(8)]}, index=idx)

        monkeypatch.setattr("data.ticker_validator.get_price_data", _mock_get_price_data)

        result = validate_portfolio(
            tickers=["AAPL", "AAPL", "MSFT"],
            weights=[0.4, 0.2, 0.4],
            check_prices=True,
        )
        assert result["valid"] is True
        # Only unique tickers should trigger actual price checks.
        assert calls["count"] == 2

    def test_price_check_failure_reason_is_propagated(self, monkeypatch):
        def _mock_get_price_data(ticker, start, end):
            if ticker == "BAD":
                raise RuntimeError("unable to open database file")
            import pandas as pd
            idx = pd.date_range("2024-01-02", periods=8, freq="B")
            return pd.DataFrame({ticker: [100 + i for i in range(8)]}, index=idx)

        monkeypatch.setattr("data.ticker_validator.get_price_data", _mock_get_price_data)

        result = validate_portfolio(
            tickers=["AAPL", "BAD", "MSFT"],
            weights=[0.4, 0.2, 0.4],
            check_prices=True,
        )
        assert result["valid"] is True
        removed = {x["ticker"]: x["reason"] for x in result["removed"]}
        assert "BAD" in removed
        assert "unable to open database file" in removed["BAD"]
