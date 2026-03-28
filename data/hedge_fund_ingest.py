"""
Hedge Fund 13F Ingestion — fetches SEC EDGAR 13F filings and populates the DB.

Flow:
  1. Look up fund CIK from known list
  2. Get filing list from SEC EDGAR submissions API
  3. Find latest 13F-HR filing
  4. Fetch the filing index page to locate the info table XML
  5. Parse the holdings XML
  6. Aggregate by CUSIP (13F often has multiple entries per position)
  7. Resolve tickers via CUSIP mapping
  8. Store in SQLite

SEC EDGAR requires a User-Agent header with contact info.
"""

from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import Any

import httpx

from data.portfolio_db import upsert_fund, upsert_holdings
from data.ticker_utils import normalize_ticker

logger = logging.getLogger(__name__)

SEC_BASE = "https://data.sec.gov"
SEC_WWW = "https://www.sec.gov"
HEADERS = {
    "User-Agent": "QuantOS/1.0 (quant-os@example.com)",
    "Accept-Encoding": "gzip, deflate",
}

# ── Well-known hedge funds ──────────────────────────────────────

KNOWN_FUNDS: dict[str, dict[str, str]] = {
    "Berkshire Hathaway": {"cik": "1067983"},
    "Bridgewater Associates": {"cik": "1350694"},
    "Renaissance Technologies": {"cik": "1037389"},
    "Citadel Advisors": {"cik": "1423053"},
    "Two Sigma": {"cik": "1179392"},
    "DE Shaw": {"cik": "1009207"},
    "Point72": {"cik": "1603466"},
    "Millennium Management": {"cik": "1273087"},
    "AQR Capital": {"cik": "1167557"},
    "Tiger Global": {"cik": "1167483"},
    "Pershing Square": {"cik": "1336528"},
    "Appaloosa Management": {"cik": "1656456"},
    "Elliott Management": {"cik": "1048445"},
    "Baupost Group": {"cik": "1061768"},
    "Soros Fund Management": {"cik": "1029160"},
}


def list_known_funds() -> list[str]:
    return sorted(KNOWN_FUNDS.keys())


def search_fund_cik(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """
    Search SEC EDGAR for hedge fund 13F filers by name.

    Uses the SEC EFTS full-text search API to find funds that
    have filed 13F-HR reports. Returns CIK, name, and latest filing date.

    Parameters
    ----------
    query : str
        Fund name to search for (e.g. "Coatue", "Viking Global").
    max_results : int
        Maximum results to return (default 5).

    Returns
    -------
    list of dicts with 'cik', 'name', 'latest_filing_date'
    """
    try:
        resp = httpx.get(
            "https://efts.sec.gov/LATEST/search-index",
            params={"q": f'"{query}"', "forms": "13F-HR"},
            headers=HEADERS,
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.error("SEC EFTS search failed for '%s': %s", query, e)
        return []

    hits = data.get("hits", {}).get("hits", [])
    if not hits:
        return []

    # Deduplicate by CIK — multiple filings from same fund
    seen_ciks: dict[str, dict[str, str]] = {}
    for hit in hits:
        source = hit.get("_source", {})
        ciks = source.get("ciks", [])
        names = source.get("display_names", [])
        file_date = source.get("file_date", "")

        for i, cik in enumerate(ciks):
            cik_clean = cik.lstrip("0")
            if cik_clean not in seen_ciks:
                display = names[i] if i < len(names) else f"CIK {cik}"
                # Strip the " (CIK 0001234567)" suffix from display name
                name_clean = re.sub(r'\s*\(CIK\s+\d+\)\s*$', '', display).strip()
                seen_ciks[cik_clean] = {
                    "cik": cik_clean,
                    "name": name_clean,
                    "latest_filing_date": file_date,
                }

    results = list(seen_ciks.values())[:max_results]
    return results


# ── CUSIP → Ticker mapping ─────────────────────────────────────

CUSIP_MAP = {
    # ── Mega caps ────────────────────────────────────────────
    "037833100": "AAPL",  "594918104": "MSFT",  "02079K305": "GOOG",
    "02079K107": "GOOGL", "023135106": "AMZN",  "88160R101": "TSLA",
    "30303M102": "META",  "67066G104": "NVDA",  "11135F101": "BRK.B",
    # ── Financials ──────────────────────────────────────────
    "46625H100": "JPM",   "92826C839": "V",     "172967424": "C",
    "05722G100": "BAC",   "06050510B": "BAC",   "060505104": "BAC",
    "38141G104": "GS",    "025816109": "AXP",   "17275R102": "C",
    "126408103": "COF",   "084670702": "BK",    "806857108": "SCHW",
    "741503403": "PNC",   "949746101": "WFC",   "61747YEA3": "MS",
    "617446448": "MS",    "58933Y105": "MET",   "02005N100": "ALLY",
    "45866F104": "ICE",   "053332102": "AIG",   "57636Q104": "MA",
    "09247X101": "BLK",   "09260D107": "BLK",
    "902973304": "USB",   "89832Q109": "TFC",
    # ── Healthcare ──────────────────────────────────────────
    "478160104": "JNJ",   "91324P102": "UNH",   "571903202": "MRK",
    "002824100": "ABT",   "00287Y109": "ABBV",  "404119982": "HCA",
    "718172109": "PFE",   "585055106": "MDT",   "03027X100": "AMGN",
    "375558103": "GILD",  "125523100": "CVS",   "75886F107": "REGN",
    "91529Y106": "UTHR",
    # ── Consumer ────────────────────────────────────────────
    "931142103": "WMT",   "742718109": "PG",    "191216100": "KO",
    "713448108": "PEP",   "855244109": "SBUX",  "780259305": "RH",
    "500754106": "KHC",   "254687106": "DIS",   "40412C101": "HLT",
    "549282101": "LOW",   "437076102": "HD",    "532457108": "LLY",
    "418056108": "HAL",   "742718109": "PG",
    # ── Energy ──────────────────────────────────────────────
    "166764100": "CVX",   "30231G102": "XOM",   "682680103": "OXY",
    "81762P102": "SU",    "20825C104": "COP",
    # ── Tech ────────────────────────────────────────────────
    "00724F101": "ADBE",  "458140100": "INTC",  "74834L100": "QCOM",
    "68389X105": "ORCL",  "79466L302": "CRM",   "29364G103": "SNOW",
    "90184L102": "TWLO",  "72352L106": "PINS",  "98956P102": "ZM",
    "16411R208": "CHTR",  "205887102": "CMCSA", "822582102": "SHEL",
    "464287457": "JD",    "607059104": "MCO",   "124805102": "CB",
    "00206R102": "T",     "92343V104": "VZ",    "874054109": "TMUS",
    "035420103": "AON",   "150677103": "CE",
    # ── Industrials / other ─────────────────────────────────
    "097023105": "BA",    "369604103": "GE",    "260543103": "DVA",
    "88579Y101": "MMM",   "46120E602": "ITOCY", "29786A106": "ETFC",
    "149123101": "CAT",   "500754106": "KHC",
    # ── Chinese ADRs ────────────────────────────────────────
    "01609W102": "BABA",  "62914V106": "NIO",   "74767V109": "BIDU",
    "722304102": "PDD",   "69608A108": "PLTR",
    # ── Palantir, misc popular holdings ─────────────────────
    "596680103": "MRVL",  "55354G100": "MRVL",
    "693475105": "PLTR",  "72919P202": "PLTR",
    "49427F108": "KGC",   "29271R100": "ENPH",
    "595112103": "MVST",  "87612G101": "TGT",   "92556V106": "VICI",
    "G8110Q166": "SHEL",
    # ── Berkshire-specific holdings ─────────────────────────
    "615369105": "MCO",   "501044101": "KR",    "829933100": "SIRI",
    "21036P108": "STZ",   "25754A201": "DPZ",   "422806208": "HEI",
    "526057104": "LEN",   "526057302": "LEN",   "546347105": "LPX",
    "73278L105": "POOL",  "650111107": "NYT",   "62944T105": "NVR",
    "47233W109": "JEF",   "512816109": "LAMR",
    "047726302": "BATRA", "25243Q205": "DEO",
    "530909100": "LLYVK", "530909308": "LLYVA",
    "531229755": "FWONK", "G0176J109": "ALLE",
    "G0403H108": "AON",   "G9001E102": "LILAK", "G9001E128": "LILA",
    # ── Additional popular S&P 500 ─────────────────────────
    "172967424": "C",     "92343V104": "VZ",
    "17888H103": "CTAS",  "22160K105": "COST",  "92532F100": "VRTX",
    "92826C839": "V",     "57060D108": "MKTX",  "345370860": "F",
    "370334104": "GM",    "539830109": "LMT",   "68268W103": "ON",
    "78467J100": "SPG",   "26210C104": "DRI",   "29444U700": "EQIX",
}


# ── Company name → Ticker mapping (fallback) ──────────────────

COMPANY_TICKER_MAP: dict[str, str] = {
    "APPLE": "AAPL", "MICROSOFT": "MSFT", "AMAZON": "AMZN",
    "ALPHABET": "GOOGL", "TESLA": "TSLA", "META PLATFORMS": "META",
    "NVIDIA": "NVDA", "BERKSHIRE": "BRK.B",
    "JPMORGAN": "JPM", "BANK OF AMERICA": "BAC", "BANK AMERICA": "BAC",
    "WELLS FARGO": "WFC", "MORGAN STANLEY": "MS",
    "GOLDMAN SACHS": "GS", "CITIGROUP": "C", "AMERICAN EXPRESS": "AXP",
    "VISA": "V", "MASTERCARD": "MA", "PAYPAL": "PYPL",
    "JOHNSON & JOHNSON": "JNJ", "UNITEDHEALTH": "UNH",
    "PROCTER & GAMBLE": "PG", "PROCTER": "PG",
    "COCA COLA": "KO", "COCA-COLA": "KO", "PEPSICO": "PEP",
    "WALT DISNEY": "DIS", "CHEVRON": "CVX", "EXXON": "XOM",
    "EXXON MOBIL": "XOM",
    "PFIZER": "PFE", "MERCK": "MRK", "ABBVIE": "ABBV",
    "ELI LILLY": "LLY", "ABBOTT": "ABT", "BRISTOL-MYERS": "BMY",
    "INTEL": "INTC", "QUALCOMM": "QCOM", "ADOBE": "ADBE",
    "ORACLE": "ORCL", "SALESFORCE": "CRM", "CISCO": "CSCO",
    "BOEING": "BA", "CATERPILLAR": "CAT", "GENERAL ELECTRIC": "GE",
    "3M": "MMM", "HONEYWELL": "HON",
    "HOME DEPOT": "HD", "LOWES": "LOW", "LOWE'S": "LOW",
    "WALMART": "WMT", "WAL-MART": "WMT", "COSTCO": "COST",
    "STARBUCKS": "SBUX", "MCDONALDS": "MCD", "MCDONALD": "MCD",
    "AT&T": "T", "VERIZON": "VZ", "T-MOBILE": "TMUS",
    "COMCAST": "CMCSA", "NETFLIX": "NFLX",
    "ALIBABA": "BABA", "JD.COM": "JD", "JD COM": "JD",
    "PALANTIR": "PLTR", "SNOWFLAKE": "SNOW",
    "OCCIDENTAL": "OXY", "CONOCOPHILLIPS": "COP",
    "BLACKROCK": "BLK", "CHARLES SCHWAB": "SCHW",
    "CAPITAL ONE": "COF", "US BANCORP": "USB",
    "DAVITA": "DVA", "KRAFT HEINZ": "KHC",
    "CHARTER COMM": "CHTR", "CHARTER": "CHTR",
    "TARGET": "TGT", "UBER": "UBER",
    "ADVANCED MICRO": "AMD", "APPLIED MATERIAL": "AMAT",
    "BROADCOM": "AVGO", "TEXAS INSTRUMENT": "TXN",
    "SERVICENOW": "NOW", "INTUITIVE SURGICAL": "ISRG",
    "DEERE": "DE", "JOHN DEERE": "DE",
    "PROGRESSIVE": "PGR", "CHUBB": "CB", "ALLSTATE": "ALL",
    "CIGNA": "CI", "HUMANA": "HUM", "CVS HEALTH": "CVS",
    "REGENERON": "REGN", "AMGEN": "AMGN", "GILEAD": "GILD",
    "VERTEX": "VRTX", "MODERNA": "MRNA",
    "UNITED THERAP": "UTHR", "UNITED THERAPEUTICS": "UTHR",
    "KINROSS": "KGC", "KINROSS GOLD": "KGC",
    "MICROVAST": "MVST",
    "VERIS RESIDENTIAL": "VRE", "VERIS": "VRE",
    "MARVELL": "MRVL", "CROWDSTRIKE": "CRWD",
    "ARISTA": "ANET", "PALO ALTO": "PANW",
    "DATADOG": "DDOG", "FORTINET": "FTNT",
    "ENPHASE": "ENPH", "SHOPIFY": "SHOP",
    "BLOCK": "XYZ", "SQUARE": "XYZ",
    "COINBASE": "COIN", "ROBINHOOD": "HOOD",
    "AIRBNB": "ABNB", "DOORDASH": "DASH",
    "SPOTIFY": "SPOT", "SNAP": "SNAP", "PINTEREST": "PINS",
    "GENERAL MOTORS": "GM", "FORD": "F",
    "LOCKHEED": "LMT", "RAYTHEON": "RTX", "NORTHROP": "NOC",
    "SHELL": "SHEL", "BP": "BP", "TOTALENERGIES": "TTE",
    "NUCOR": "NUE", "FREEPORT": "FCX",
    "CORNING": "GLW", "EMERSON": "EMR",
    "HALLIBURTON": "HAL", "SCHLUMBERGER": "SLB",
    "DUKE ENERGY": "DUK", "NEXTERA": "NEE", "SOUTHERN": "SO",
    "DOMINION": "D", "SEMPRA": "SRE",
    "AMERICAN TOWER": "AMT", "CROWN CASTLE": "CCI",
    "PROLOGIS": "PLD", "REALTY INCOME": "O",
    "SIMON PROPERTY": "SPG",
    # ── Additional 13F common names ────────────────────────
    "KROGER": "KR", "SIRIUS": "SIRI", "SIRIUS XM": "SIRI",
    "CONSTELLATION BRANDS": "STZ", "CONSTELLATION": "STZ",
    "DOMINOS": "DPZ", "DOMINO'S": "DPZ", "DOMINOS PIZZA": "DPZ",
    "HEICO": "HEI", "LENNAR": "LEN", "LOUISIANA": "LPX",
    "LOUISIANA PAC": "LPX", "POOL": "POOL",
    "NEW YORK TIMES": "NYT", "NVR": "NVR",
    "JEFFERIES": "JEF", "LAMAR": "LAMR",
    "MOODYS": "MCO", "MOODY": "MCO", "MOODY'S": "MCO",
    "ALLEGION": "ALLE", "DIAGEO": "DEO",
    "AON": "AON", "LIBERTY LIVE": "LLYVK", "LIBERTY MEDIA": "FWONK",
    "LIBERTY LATIN": "LILAK", "ATLANTA BRAVES": "BATRA",
    "CINTAS": "CTAS", "EQUINIX": "EQIX",
    "DANAHER": "DHR", "THERMO FISHER": "TMO",
    "ACCENTURE": "ACN", "AUTOMATIC DATA": "ADP",
    "BOOKING": "BKNG", "INTUIT": "INTU",
    "MONDELEZ": "MDLZ", "COLGATE": "CL",
    "ESTEE LAUDER": "EL", "PHILIP MORRIS": "PM",
    "ALTRIA": "MO", "CONSTELLATION ENERGY": "CEG",
    "LINDE": "LIN", "AIR PRODUCTS": "APD",
    "SHERWIN": "SHW", "SHERWIN-WILLIAMS": "SHW",
    "UNION PACIFIC": "UNP", "CSX": "CSX",
    "FEDEX": "FDX", "UNITED PARCEL": "UPS", "UPS": "UPS",
    "MARSH": "MMC", "MARSH & MCLENNAN": "MMC",
    "BERKSHIRE HATHAWAY": "BRK.B",
    "MEDTRONIC": "MDT", "ZOETIS": "ZTS",
    "ILLUMINA": "ILMN", "EDWARDS LIFESCIENCE": "EW",
    "STRYKER": "SYK", "BOSTON SCIENTIFIC": "BSX",
    "BECTON": "BDX", "BAXTER": "BAX",
    "PINDUODUO": "PDD", "TENCENT": "TCEHY",
}


def _company_name_to_ticker(name: str) -> str:
    """Try to resolve company name to ticker via COMPANY_TICKER_MAP."""
    upper = name.upper().strip()
    # Try exact match first
    if upper in COMPANY_TICKER_MAP:
        return COMPANY_TICKER_MAP[upper]
    # Try matching the start of the name against map keys (sorted longest first)
    for key in sorted(COMPANY_TICKER_MAP, key=len, reverse=True):
        if upper.startswith(key):
            return COMPANY_TICKER_MAP[key]
    return ""


def _cusip_to_ticker(cusip: str) -> str:
    """Map CUSIP to ticker. Return empty string if unknown."""
    return CUSIP_MAP.get(cusip, "")


# ── SEC EDGAR API ───────────────────────────────────────────────


def _get_latest_13f(cik: str) -> dict[str, str] | None:
    """
    Find the latest 13F-HR filing for a CIK.
    Returns dict with accession, date, or None.
    """
    padded = cik.zfill(10)
    url = f"{SEC_BASE}/submissions/CIK{padded}.json"

    try:
        resp = httpx.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.error("SEC submissions fetch failed for CIK %s: %s", cik, e)
        return None

    recent = data.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    accessions = recent.get("accessionNumber", [])
    dates = recent.get("filingDate", [])

    for i, form in enumerate(forms):
        if form in ("13F-HR", "13F-HR/A"):
            return {
                "accession": accessions[i],
                "date": dates[i],
                "cik": cik,
            }
    return None


def _get_infotable_xml(cik: str, accession: str) -> str | None:
    """
    Download the 13F information table XML from a filing.

    Strategy:
    1. Fetch the filing index page from www.sec.gov
    2. Find the non-primary XML file (the info table)
    3. Download and return its content
    """
    accession_nodash = accession.replace("-", "")

    # Fetch filing index page
    index_url = f"{SEC_WWW}/Archives/edgar/data/{cik}/{accession}-index.htm"
    try:
        resp = httpx.get(index_url, headers=HEADERS, timeout=15, follow_redirects=True)
        resp.raise_for_status()
    except Exception as e:
        logger.error("Failed to fetch filing index: %s", e)
        return None

    # Parse XML file links from the index page
    xml_links = re.findall(
        r'href="(/Archives/edgar/data/[^"]+\.xml)"',
        resp.text,
        re.IGNORECASE,
    )

    # Filter out primary_doc.xml and xslForm paths — we want the raw data XML
    infotable_links = [
        link for link in xml_links
        if "primary_doc" not in link and "xslForm" not in link
    ]

    if not infotable_links:
        # Fallback: take any non-primary XML
        infotable_links = [
            link for link in xml_links if "primary_doc" not in link.split("/")[-1]
        ]

    if not infotable_links:
        logger.error("No info table XML found in filing index at %s", index_url)
        return None

    # Download the info table XML
    xml_url = f"{SEC_WWW}{infotable_links[0]}"
    time.sleep(0.2)  # Rate limit
    try:
        resp = httpx.get(xml_url, headers=HEADERS, timeout=30, follow_redirects=True)
        resp.raise_for_status()
        return resp.text
    except Exception as e:
        logger.error("Failed to download info table XML: %s", e)
        return None


def _parse_13f_xml(xml_content: str) -> list[dict[str, Any]]:
    """
    Parse 13F information table XML into a list of holdings.

    The XML has namespace: http://www.sec.gov/edgar/document/thirteenf/informationtable
    Each <infoTable> entry contains one position.
    Values are in dollars (not thousands) in modern filings.
    Multiple entries for the same CUSIP are aggregated.
    """
    # Strip namespace declarations AND namespace prefixes on tags/attributes
    xml_clean = re.sub(r'\s+xmlns(?::\w+)?="[^"]*"', '', xml_content)
    xml_clean = re.sub(r'<\?xml[^?]*\?>', '', xml_clean)
    xml_clean = re.sub(r'<(/?)\w+:', r'<\1', xml_clean)        # <ns1:tag> → <tag>
    xml_clean = re.sub(r'\s+\w+:(\w+)=', r' \1=', xml_clean)   # xsi:attr= → attr=
    xml_clean = xml_clean.strip()

    try:
        root = ET.fromstring(xml_clean)
    except ET.ParseError as e:
        logger.error("13F XML parse error: %s", e)
        return []

    # Find all infoTable entries
    entries = root.findall(".//infoTable")
    if not entries:
        entries = list(root.iter())
        entries = [
            e for e in entries
            if any(c.tag == "nameOfIssuer" for c in e)
        ]

    # Parse each entry
    raw_positions = []
    for entry in entries:
        pos = {}
        for child in entry:
            tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag

            if tag == "nameOfIssuer":
                pos["company_name"] = (child.text or "").strip()
            elif tag == "cusip":
                pos["cusip"] = (child.text or "").strip()
            elif tag == "value":
                try:
                    pos["value"] = float(child.text or 0)
                except ValueError:
                    pos["value"] = 0
            elif tag == "shrsOrPrnAmt":
                for sub in child:
                    stag = sub.tag.split("}")[-1] if "}" in sub.tag else sub.tag
                    if stag == "sshPrnamt":
                        try:
                            pos["shares"] = float(sub.text or 0)
                        except ValueError:
                            pos["shares"] = 0

        if pos.get("cusip"):
            raw_positions.append(pos)

    # Aggregate by CUSIP (13F may have multiple entries for same stock)
    aggregated: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"company_name": "", "cusip": "", "shares": 0, "value": 0}
    )
    for pos in raw_positions:
        cusip = pos["cusip"]
        aggregated[cusip]["company_name"] = pos.get("company_name", "")
        aggregated[cusip]["cusip"] = cusip
        aggregated[cusip]["shares"] += pos.get("shares", 0)
        aggregated[cusip]["value"] += pos.get("value", 0)

    return list(aggregated.values())


def ingest_fund(fund_key: str) -> dict[str, Any]:
    """
    Ingest a hedge fund's latest 13F filing from SEC EDGAR.

    Parameters
    ----------
    fund_key : str
        Name from KNOWN_FUNDS.

    Returns
    -------
    dict with status, fund_name, num_holdings, top_5
    """
    # Find fund info
    fund_info = None
    matched_key = None
    for k, v in KNOWN_FUNDS.items():
        if k.lower() == fund_key.lower():
            fund_info = v
            matched_key = k
            break
    if not fund_info:
        # Partial match
        for k, v in KNOWN_FUNDS.items():
            if fund_key.lower() in k.lower():
                fund_info = v
                matched_key = k
                break

    if not fund_info:
        # Dynamic lookup: search SEC EDGAR for this fund
        logger.info("Fund '%s' not in known list, searching SEC EDGAR...", fund_key)
        search_results = search_fund_cik(fund_key, max_results=1)
        if search_results:
            best = search_results[0]
            fund_info = {"cik": best["cik"]}
            matched_key = best["name"]
            logger.info("Found via SEC search: %s (CIK: %s)", matched_key, best["cik"])
        else:
            return {
                "error": f"Fund '{fund_key}' not found in known list or SEC EDGAR search. "
                         f"Known funds: {list_known_funds()}. "
                         f"You can also try searching with 'search_fund' tool first."
            }

    cik = fund_info["cik"]
    logger.info("Ingesting 13F for %s (CIK: %s)", matched_key, cik)

    # Step 1: Find latest 13F
    filing = _get_latest_13f(cik)
    if not filing:
        return {"error": f"No 13F filing found for {matched_key}"}

    logger.info("Found 13F dated %s, accession %s", filing["date"], filing["accession"])

    # Step 2: Download info table XML
    time.sleep(0.2)
    xml_content = _get_infotable_xml(cik, filing["accession"])
    if not xml_content:
        return {"error": f"Could not download info table XML for {matched_key}"}

    # Step 3: Parse holdings
    raw_holdings = _parse_13f_xml(xml_content)
    if not raw_holdings:
        return {"error": f"No holdings parsed from 13F filing for {matched_key}"}

    # Step 4: Resolve tickers and compute weights
    total_value = sum(h.get("value", 0) for h in raw_holdings)

    # First pass: map CUSIP to ticker
    ticker_agg: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"company_name": "", "shares": 0, "value": 0}
    )
    for h in raw_holdings:
        cusip = h.get("cusip", "")
        ticker = _cusip_to_ticker(cusip)
        if not ticker:
            # Fallback: try company name → ticker mapping
            name = h.get("company_name", "")
            ticker = _company_name_to_ticker(name)
        if not ticker:
            # Still unresolved — mark with ? prefix so it can be filtered
            name = h.get("company_name", "UNK")
            ticker = f"?{name[:20].upper()}"

        # Normalize ticker for yfinance compatibility (e.g. BRK.B → BRK-B)
        if not ticker.startswith("?"):
            ticker = normalize_ticker(ticker)

        ticker_agg[ticker]["company_name"] = h.get("company_name", "")
        ticker_agg[ticker]["shares"] += h.get("shares", 0)
        ticker_agg[ticker]["value"] += h.get("value", 0)

    # Second pass: build final list with weights, filtering unresolved tickers
    processed = []
    unresolved_count = 0
    unresolved_value = 0.0
    for ticker, data in ticker_agg.items():
        if ticker.startswith("?"):
            unresolved_count += 1
            unresolved_value += data["value"]
            continue
        weight = data["value"] / total_value if total_value > 0 else 0
        processed.append({
            "ticker": ticker,
            "company_name": data["company_name"],
            "shares": data["shares"],
            "value": data["value"],
            "weight": round(weight, 6),
            "sector": "",
            "asset_type": "equity",
        })

    if unresolved_count:
        logger.warning(
            "Filtered %d holdings with unresolved tickers (%.1f%% of value)",
            unresolved_count,
            (unresolved_value / total_value * 100) if total_value else 0,
        )

    # Re-normalize weights after filtering
    resolved_total = sum(h["value"] for h in processed)
    if resolved_total > 0:
        for h in processed:
            h["weight"] = round(h["value"] / resolved_total, 6)

    # Sort by value descending
    processed.sort(key=lambda x: x["value"], reverse=True)

    # Step 5: Store in DB
    fund_id = upsert_fund(
        name=matched_key,
        cik=cik,
        filing_date=filing["date"],
        total_value=total_value,
        num_holdings=len(processed),
    )
    upsert_holdings(fund_id, processed)

    return {
        "status": "success",
        "fund_name": matched_key,
        "filing_date": filing["date"],
        "total_value_usd": total_value,
        "num_holdings": len(processed),
        "top_5": [
            {
                "ticker": h["ticker"],
                "company": h["company_name"],
                "value": f"${h['value']:,.0f}",
                "weight": f"{h['weight']:.2%}",
            }
            for h in processed[:5]
        ],
    }


def ingest_multiple_funds(fund_keys: list[str]) -> list[dict[str, Any]]:
    """Ingest multiple funds with rate-limiting."""
    results = []
    for key in fund_keys:
        result = ingest_fund(key)
        results.append(result)
        time.sleep(0.5)
    return results
