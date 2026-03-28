"""
Portfolio Validator — pre-analysis validation gate.

Every portfolio sourced from 13F data MUST pass through validate_portfolio()
before reaching any quant engine function. This prevents cascading failures
from bad tickers, mismatched arrays, and empty portfolios.

Validation checks:
  1. Ticker array and weight array are same length
  2. Weights sum to approximately 1.0 (auto-normalizes if close)
  3. Each ticker resolves to a tradeable US-listed security with price data
  4. Minimum number of valid positions after filtering
  5. Failed tickers are removed with weight redistributed proportionally
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import numpy as np

from data.fetcher import get_price_data
from data.ticker_utils import normalize_tickers, is_tradeable

logger = logging.getLogger(__name__)


def validate_portfolio(
    tickers: list[str],
    weights: list[float],
    start: str = "2020-01-01",
    end: str | None = None,
    min_positions: int = 2,
    check_prices: bool = True,
) -> dict[str, Any]:
    """
    Validate and clean a portfolio before analysis.

    This is the pre-analysis gate. It normalizes tickers, checks for data
    availability, removes bad tickers, and redistributes weights.

    Parameters
    ----------
    tickers : list of str
        Raw ticker symbols.
    weights : list of float
        Portfolio weights.
    start : str
        Start date for price data check.
    end : str or None
        End date for price data check.
    min_positions : int
        Minimum valid positions required (default 2).
    check_prices : bool
        If True, actually check yfinance for price data. If False, only
        do structural checks (faster, for testing).

    Returns
    -------
    dict
        {
            "valid": bool,
            "tickers": list[str],         # cleaned, normalized
            "weights": list[float],       # cleaned, re-normalized
            "removed": list[dict],        # [{ticker, reason}]
            "warnings": list[str],
            "original_count": int,
            "valid_count": int,
        }
    """
    warnings = []
    removed = []

    # ── Check 1: Non-empty inputs ──────────────────────────────
    if not tickers:
        return {
            "valid": False,
            "tickers": [],
            "weights": [],
            "removed": [],
            "warnings": ["No tickers provided."],
            "original_count": 0,
            "valid_count": 0,
            "error": "No tickers provided.",
        }

    # ── Check 2: Length match ──────────────────────────────────
    if len(tickers) != len(weights):
        return {
            "valid": False,
            "tickers": [],
            "weights": [],
            "removed": [],
            "warnings": [
                f"Ticker count ({len(tickers)}) != weight count ({len(weights)}). "
                f"Cannot proceed."
            ],
            "original_count": len(tickers),
            "valid_count": 0,
            "error": f"Ticker count ({len(tickers)}) != weight count ({len(weights)}).",
        }

    original_count = len(tickers)

    # ── Check 3: Normalize tickers ─────────────────────────────
    normalized = normalize_tickers(tickers)

    # ── Check 4: Weight sum ────────────────────────────────────
    w = np.array(weights, dtype=float)
    w_sum = float(w.sum())
    if abs(w_sum - 1.0) > 0.05:
        warnings.append(
            f"Weights sum to {w_sum:.4f} (expected ~1.0). "
            f"Will re-normalize after validation."
        )
    if w_sum <= 0:
        return {
            "valid": False,
            "tickers": [],
            "weights": [],
            "removed": [],
            "warnings": ["Weights sum to zero or negative."],
            "original_count": original_count,
            "valid_count": 0,
            "error": "Weights sum to zero or negative.",
        }

    # ── Check 5: Validate each ticker ──────────────────────────
    valid_tickers = []
    valid_weights = []
    end_str = str(end) if end else str(date.today())
    price_check_cache: dict[str, tuple[bool, str | None]] = {}

    for ticker, weight in zip(normalized, weights):
        # Skip zero-weight positions
        if weight <= 0:
            removed.append({"ticker": ticker, "reason": "zero or negative weight"})
            continue

        # Check known-bad lists
        if not is_tradeable(ticker):
            removed.append({"ticker": ticker, "reason": "known delisted or non-US"})
            continue

        # Check for actual price data if requested
        if check_prices:
            is_valid = False
            reason: str | None = None

            if ticker in price_check_cache:
                is_valid, reason = price_check_cache[ticker]
            else:
                try:
                    test = get_price_data(ticker, start=start, end=end_str)
                    if test.empty or len(test) < 5:
                        is_valid = False
                        reason = "no price data or insufficient history"
                    else:
                        is_valid = True
                except Exception as e:
                    is_valid = False
                    reason = f"price check failed: {str(e)[:100]}"

                price_check_cache[ticker] = (is_valid, reason)

            if not is_valid:
                removed.append({
                    "ticker": ticker,
                    "reason": reason or "price check failed",
                })
                continue

        valid_tickers.append(ticker)
        valid_weights.append(float(weight))

    # ── Check 6: Minimum positions ─────────────────────────────
    if len(valid_tickers) < min_positions:
        return {
            "valid": False,
            "tickers": valid_tickers,
            "weights": valid_weights,
            "removed": removed,
            "warnings": warnings + [
                f"Only {len(valid_tickers)} valid positions after filtering "
                f"(minimum {min_positions} required)."
            ],
            "original_count": original_count,
            "valid_count": len(valid_tickers),
            "error": (
                f"Insufficient valid positions: {len(valid_tickers)} "
                f"(need {min_positions}). "
                f"Removed: {[r['ticker'] for r in removed]}"
            ),
        }

    # ── Re-normalize weights ───────────────────────────────────
    total = sum(valid_weights)
    if total > 0:
        valid_weights = [w / total for w in valid_weights]
    else:
        # Equal weight fallback
        n = len(valid_tickers)
        valid_weights = [1.0 / n] * n
        warnings.append("All weights were zero; defaulted to equal weight.")

    if removed:
        warnings.append(
            f"Removed {len(removed)} ticker(s) and redistributed weight: "
            f"{[r['ticker'] for r in removed]}"
        )

    return {
        "valid": True,
        "tickers": valid_tickers,
        "weights": valid_weights,
        "removed": removed,
        "warnings": warnings,
        "original_count": original_count,
        "valid_count": len(valid_tickers),
    }
