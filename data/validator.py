"""
Data validators — return computation and quality checks.
"""

import numpy as np
import pandas as pd


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily simple returns from a price DataFrame.

    Drops the first row (NaN from pct_change) and forward-fills
    any remaining gaps before computing returns.

    Parameters
    ----------
    prices : DataFrame
        Columns are tickers, index is DatetimeIndex of prices.

    Returns
    -------
    DataFrame
        Daily simple returns, same shape minus first row.

    Raises
    ------
    ValueError
        If the input DataFrame is empty or has fewer than 2 rows.
    """
    if prices.empty or len(prices) < 2:
        raise ValueError("Price DataFrame must have at least 2 rows.")

    # Forward-fill then backward-fill small gaps, then compute returns
    filled = prices.ffill().bfill()
    returns = filled.pct_change().iloc[1:]  # drop first NaN row
    return returns


def validate_returns(
    returns: pd.DataFrame,
    max_abs_return: float = 0.30,
    allow_nan: bool = False,
) -> None:
    """
    Validate a returns DataFrame.

    Checks
    ------
    1. No NaN values (unless allow_nan=True).
    2. All daily returns within [-max_abs_return, +max_abs_return].

    Parameters
    ----------
    returns : DataFrame
        Daily returns matrix.
    max_abs_return : float
        Maximum absolute daily return allowed (default 30 %).
    allow_nan : bool
        If True, skip the NaN check.

    Raises
    ------
    ValueError
        If any check fails.
    """
    if not allow_nan and returns.isna().any().any():
        nan_cols = returns.columns[returns.isna().any()].tolist()
        raise ValueError(f"NaN values found in columns: {nan_cols}")

    abs_max = returns.abs().max().max()
    if abs_max > max_abs_return:
        offenders = []
        for col in returns.columns:
            col_max = returns[col].abs().max()
            if col_max > max_abs_return:
                offenders.append((col, float(col_max)))
        raise ValueError(
            f"Daily returns exceed ±{max_abs_return:.0%} in: {offenders}"
        )


def align_dates(dfs: list[pd.DataFrame]) -> list[pd.DataFrame]:
    """
    Align multiple DataFrames to their shared date index (inner join).

    Parameters
    ----------
    dfs : list of DataFrame
        Each must have a DatetimeIndex.

    Returns
    -------
    list of DataFrame
        All restricted to the common date range.
    """
    if not dfs:
        return dfs
    common_idx = dfs[0].index
    for df in dfs[1:]:
        common_idx = common_idx.intersection(df.index)
    return [df.loc[common_idx] for df in dfs]
