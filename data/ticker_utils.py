"""
Ticker utilities — normalization, ADR corrections, and batch processing.

Every ticker must pass through normalize_ticker() before being sent to
yfinance or any downstream quant engine function. This prevents cascading
failures from:
  • Dot notation (BRK.B → BRK-B)
  • Whitespace
  • Case mismatches
  • Common ADR / name mismatches
"""

from __future__ import annotations

import re
import logging

logger = logging.getLogger(__name__)


# ── ADR / common mismatch corrections ──────────────────────────

ADR_CORRECTIONS: dict[str, str] = {
    # Wrong ticker → Correct ticker
    "ALIBA": "BABA",
    "ALIBABA": "BABA",
    "GOOGL": "GOOGL",    # valid, but map common variants
    "GOOG": "GOOG",
    "FB": "META",         # Meta rebranded from FB
    "TWTR": "X",          # Twitter → X Corp (delisted, but normalize)
    "BRK.A": "BRK-A",
    "BRK.B": "BRK-B",
    "BF.A": "BF-A",       # Brown-Forman
    "BF.B": "BF-B",
    "MOG.A": "MOG-A",     # Moog Inc
    "MOG.B": "MOG-B",
    "JW.A": "JW-A",       # John Wiley
    "JW.B": "JW-B",
    "LEN.B": "LEN-B",     # Lennar
    "HEI.A": "HEI-A",     # Heico
}


# ── Known delisted / untradeable tickers ───────────────────────

KNOWN_DELISTED: set[str] = {
    "DWA",      # DreamWorks Animation — acquired by NBCUniversal 2016
    "S",        # Sprint — merged into T-Mobile 2020
    "ARNC",     # Arconic — restructured
    "DOW",      # Historical Dow Chemical (current DOW is different)
    "TWX",      # Time Warner — acquired by AT&T
    "YHOO",     # Yahoo — delisted
    "RAD",      # Rite Aid — delisted 2023
}


# ── European / non-US tickers that won't work with yfinance ────

NON_US_TICKERS: set[str] = {
    "CON",      # Continental AG (Frankfurt)
    "SAP",      # SAP SE (also has US ADR as SAP, so keep)
    "NESN",     # Nestlé (SIX)
    "VOW3",     # Volkswagen (XETRA)
    "SIE",      # Siemens (XETRA)
    "MC",       # LVMH (Euronext)
    "AIR",      # Airbus (Euronext)
}


def normalize_ticker(ticker: str) -> str:
    """
    Normalize a ticker symbol for yfinance compatibility.

    Transformations applied (in order):
      1. Strip whitespace
      2. Uppercase
      3. Apply ADR correction lookup
      4. Convert dots to hyphens for share classes (BRK.B → BRK-B)
      5. Remove any remaining invalid characters

    Parameters
    ----------
    ticker : str
        Raw ticker symbol.

    Returns
    -------
    str
        Normalized ticker symbol.
    """
    if not ticker:
        return ticker

    # Step 1-2: Strip and uppercase
    t = ticker.strip().upper()

    # Step 3: ADR / mismatch correction
    if t in ADR_CORRECTIONS:
        t = ADR_CORRECTIONS[t]

    # Step 4: Convert dots to hyphens for share classes
    # Pattern: 1-5 letter base + dot + 1-2 letter class suffix
    t = re.sub(r'^([A-Z]{1,5})\.([A-Z]{1,2})$', r'\1-\2', t)

    # Step 5: Remove any invalid chars (keep letters, digits, hyphens, dots for exchanges)
    t = re.sub(r'[^A-Z0-9\-.]', '', t)

    return t


def normalize_tickers(tickers: list[str]) -> list[str]:
    """
    Normalize a list of ticker symbols.

    Parameters
    ----------
    tickers : list of str
        Raw ticker symbols.

    Returns
    -------
    list of str
        Normalized ticker symbols.
    """
    return [normalize_ticker(t) for t in tickers]


def is_tradeable(ticker: str) -> bool:
    """
    Quick check if a ticker is known to be non-tradeable.

    Does NOT check yfinance — only uses the known-bad lists.
    For full validation, use data.ticker_validator.validate_portfolio().

    Parameters
    ----------
    ticker : str
        Normalized ticker symbol.

    Returns
    -------
    bool
        False if known delisted or non-US, True otherwise.
    """
    t = ticker.strip().upper()
    if t in KNOWN_DELISTED:
        logger.debug("Ticker %s is known delisted", t)
        return False
    if t in NON_US_TICKERS:
        logger.debug("Ticker %s is non-US, may not have yfinance data", t)
        return False
    return True
