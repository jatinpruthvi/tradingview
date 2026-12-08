"""NSE thematic sector classification & relative strength vs NIFTY 50.

Adapted from ``heysanjeevv/market-lab`` (MIT, ``sx/universe.py`` and
``sm/feed.py``). Maps NSE equities into actionable trading sectors (splitting
crowded buckets like Financial Services -> Bank / NBFC / Insurance / Cap Mkts
and Industrials -> Defence / Railways / Cap Goods / Infra), then computes 1D,
1W, 1M and 3M sector returns relative to ``NIFTY 50`` (``^NSEI``).
"""

from __future__ import annotations

import csv
import io
import logging
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from ..data.nse import NIFTY500_CSV, NseSource, yahoo_symbol

log = logging.getLogger(__name__)

# Curated thematic overrides (mirrors market-lab's trading sector buckets)
_THEMATIC_SETS: Tuple[Tuple[frozenset[str], str], ...] = (
    (frozenset({
        "SBILIFE", "HDFCLIFE", "ICICIPRULI", "ICICIGI", "LICI",
        "POLICYBZR", "NIACL", "GICRE", "STARHEALTH",
    }), "Insurance"),
    (frozenset({
        "BSE", "MCX", "CDSL", "CAMS", "ANGELONE", "KFINTECH", "NUVAMA",
        "360ONE", "HDFCAMC", "NAM-INDIA", "MOTILALOFS", "IIFL", "UTIAMC", "ABSLAMC",
    }), "Cap Markets"),
    (frozenset({
        "SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "INDIANB",
        "BANKINDIA", "IOB", "UCOBANK", "CENTRALBK", "MAHABANK",
    }), "PSU Bank"),
    (frozenset({
        "HDFCBANK", "ICICIBANK", "AXISBANK", "KOTAKBANK", "INDUSINDBK",
        "FEDERALBNK", "IDFCFIRSTB", "BANDHANBNK", "AUBANK", "RBLBANK",
        "YESBANK", "CUB",
    }), "Bank"),
    (frozenset({
        "HAL", "BEL", "BDL", "MAZDOCK", "COCHINSHIP", "GRSE", "BEML",
        "DATAPATTNS", "SOLARINDS", "ASTRAMICRO", "PARAS", "MIDHANI",
    }), "Defence"),
    (frozenset({
        "IRCTC", "IRFC", "RVNL", "RAILTEL", "IRCON", "RITES",
        "TITAGARH", "JWL", "TEXRAIL", "HBLENGINE",
    }), "Railways"),
    (frozenset({
        "SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "LUPIN", "AUROPHARMA",
        "ZYDUSLIFE", "ALKEM", "TORNTPHARM", "BIOCON", "GLENMARK", "LAURUSLABS",
        "MANKIND", "IPCALAB", "GRANULES", "PPLPHARMA", "AJANTPHARM",
        "NATCOPHARM", "ABBOTINDIA",
    }), "Pharma"),
    (frozenset({
        "DELHIVERY", "CONCOR", "BLUEDART", "TCI", "ADANIPORTS",
        "GMRAIRPORT", "INDIGO", "JSWINFRA",
    }), "Logistics"),
    (frozenset({
        "BHARTIARTL", "IDEA", "INDUSTOWER", "TATACOMM", "HFCL", "TEJASNET",
    }), "Telecom"),
)

_NSE_INDUSTRY_TO_SECTOR: Dict[str, str] = {
    "Oil Gas & Consumable Fuels": "Energy",
    "Power": "Energy",
    "Consumer Durables": "Cons Durables",
    "Consumer Services": "Tourism",
    "Textiles": "Cons Durables",
    "Capital Goods": "Infra",
    "Construction": "Infra",
    "Metals & Mining": "Metal",
    "Construction Materials": "Cement",
    "Automobile and Auto Components": "Auto",
    "Healthcare": "Healthcare",
    "Chemicals": "Chemicals",
    "Realty": "Realty",
    "Information Technology": "IT",
    "Fast Moving Consumer Goods": "FMCG",
    "Telecommunication": "Telecom",
    "Services": "Logistics",
    "Media Entertainment & Publication": "Media",
    "Financial Services": "Fin Services",
}

_TV_SECTOR_TO_CANONICAL: Dict[str, str] = {
    "finance": "Fin Services",
    "technology services": "IT",
    "electronic technology": "Cons Durables",
    "health technology": "Pharma",
    "health services": "Healthcare",
    "consumer non-durables": "FMCG",
    "consumer durables": "Cons Durables",
    "consumer services": "Tourism",
    "energy minerals": "Energy",
    "utilities": "Energy",
    "non-energy minerals": "Metal",
    "industrial services": "Infra",
    "producer manufacturing": "Infra",
    "process industries": "Chemicals",
    "communications": "Telecom",
    "transportation": "Logistics",
    "retail trade": "Cons Durables",
    "commercial services": "IT",
    "distribution services": "Logistics",
}

#: Trading sector -> NSE index name (matches ``allIndices`` and ``INDIA_INDEX_SYMBOLS``)
SECTOR_INDEX_MAP: Dict[str, str] = {
    "Bank": "NIFTY BANK",
    "PSU Bank": "NIFTY PSU BANK",
    "Fin Services": "NIFTY FINANCIAL SERVICES",
    "Insurance": "NIFTY FINANCIAL SERVICES",
    "Cap Markets": "NIFTY CAPITAL MARKETS",
    "IT": "NIFTY IT",
    "Auto": "NIFTY AUTO",
    "Pharma": "NIFTY PHARMA",
    "Healthcare": "NIFTY HEALTHCARE INDEX",
    "FMCG": "NIFTY FMCG",
    "Metal": "NIFTY METAL",
    "Realty": "NIFTY REALTY",
    "Energy": "NIFTY ENERGY",
    "Infra": "NIFTY INFRASTRUCTURE",
    "Media": "NIFTY MEDIA",
    "Cons Durables": "NIFTY CONSUMER DURABLES",
    "Defence": "NIFTY INDIA DEFENCE",
    "Railways": "NIFTY INDIA RAILWAYS PSU",
    "Chemicals": "NIFTY CHEMICALS",
    "Cement": "NIFTY CEMENT",
    "Tourism": "NIFTY INDIA TOURISM",
}

#: Benchmarkable sectors whose index bars are available on Yahoo Finance
TRACKED_SECTOR_INDICES: Tuple[Tuple[str, str], ...] = (
    ("Bank", "NIFTY BANK"),
    ("PSU Bank", "NIFTY PSU BANK"),
    ("Fin Services", "NIFTY FINANCIAL SERVICES"),
    ("IT", "NIFTY IT"),
    ("Auto", "NIFTY AUTO"),
    ("Pharma", "NIFTY PHARMA"),
    ("Healthcare", "NIFTY HEALTHCARE INDEX"),
    ("FMCG", "NIFTY FMCG"),
    ("Metal", "NIFTY METAL"),
    ("Realty", "NIFTY REALTY"),
    ("Energy", "NIFTY ENERGY"),
    ("Infra", "NIFTY INFRASTRUCTURE"),
    ("Media", "NIFTY MEDIA"),
    ("Cons Durables", "NIFTY CONSUMER DURABLES"),
)

_IND_LOCK = threading.Lock()
_IND_CACHE: Dict[str, Any] = {"fetched_at": 0.0, "map": {}}
_IND_TTL_SEC = 12 * 3600.0


def load_nse_industry_map(
    nse_source: Optional[NseSource] = None,
    *,
    use_cache: bool = True,
) -> Dict[str, str]:
    """Fetch ``Symbol -> NSE Industry`` from the Nifty 500 CSV (cached 12h)."""
    if use_cache:
        with _IND_LOCK:
            if _IND_CACHE["map"] and (time.time() - _IND_CACHE["fetched_at"]) < _IND_TTL_SEC:
                return dict(_IND_CACHE["map"])

    src = nse_source or NseSource()
    try:
        raw = src.http.get(NIFTY500_CSV).decode("utf-8", "replace")
        out = {
            (r.get("Symbol") or "").strip().upper(): (r.get("Industry") or "").strip()
            for r in csv.DictReader(io.StringIO(raw))
            if (r.get("Symbol") or "").strip()
        }
    except Exception as exc:  # noqa: BLE001
        log.debug("Nifty 500 industry CSV fetch failed (%s)", exc)
        return dict(_IND_CACHE["map"]) if use_cache else {}

    if use_cache and out:
        with _IND_LOCK:
            _IND_CACHE["fetched_at"] = time.time()
            _IND_CACHE["map"] = dict(out)
    return out


def classify_trading_sector(
    symbol: str,
    *,
    nse_industry: Optional[str] = None,
    basic_industry: Optional[str] = None,
    tv_sector: Optional[str] = None,
) -> str:
    """Resolve an NSE ticker to its canonical trading sector."""
    sym = str(symbol).replace(".NS", "").upper().strip()
    if sym in ("NIFTY", "NIFTY50", "NIFTY 50", "FINNIFTY", "MIDCPNIFTY"):
        return "Index"
    if sym == "BANKNIFTY":
        return "Bank"

    for group_syms, label in _THEMATIC_SETS:
        if sym in group_syms:
            return label

    bi = (basic_industry or "").lower()
    if "cement" in bi:
        return "Cement"
    if "public sector bank" in bi:
        return "PSU Bank"
    if "bank" in bi:
        return "Bank"
    if "pharmaceutical" in bi:
        return "Pharma"
    if "life insurance" in bi or "general insurance" in bi:
        return "Insurance"
    if "aerospace" in bi or "defense" in bi:
        return "Defence"

    if nse_industry:
        if nse_industry == "Financial Services":
            return "Bank" if sym.endswith("BANK") else "Fin Services"
        if nse_industry == "Healthcare":
            return "Pharma" if "pharma" in bi else "Healthcare"
        mapped = _NSE_INDUSTRY_TO_SECTOR.get(nse_industry)
        if mapped:
            return mapped

    if tv_sector:
        t = tv_sector.strip()
        if t in SECTOR_INDEX_MAP:
            return t
        mapped = _TV_SECTOR_TO_CANONICAL.get(t.lower())
        if mapped:
            return mapped
        return t

    return "Others"


def sector_index_for(sector: Optional[str]) -> Optional[str]:
    """Return the benchmark NSE index name for a trading sector, if any."""
    if not sector:
        return None
    return SECTOR_INDEX_MAP.get(sector)


def _period_return_pct(closes: pd.Series, periods: int) -> Optional[float]:
    c = pd.to_numeric(closes, errors="coerce").dropna()
    if len(c) <= periods:
        return None
    base = float(c.iloc[-1 - periods])
    last = float(c.iloc[-1])
    if base <= 0:
        return None
    return round((last / base - 1.0) * 100.0, 2)


def compute_sector_rs(
    store: Any,
    *,
    nse_source: Optional[NseSource] = None,
    indices_df: Optional[pd.DataFrame] = None,
    sectors: Optional[Iterable[Tuple[str, str]]] = None,
    use_cache: bool = True,
    source: str = "yahoo_chart",
) -> List[Dict[str, Any]]:
    """Compute 1D, 1W, 1M and 3M sector index performance relative to NIFTY 50."""
    target_sectors = list(sectors or TRACKED_SECTOR_INDICES)

    live_map: Dict[str, float] = {}
    if indices_df is None and nse_source is not None:
        try:
            indices_df = nse_source.indices()
        except Exception:  # noqa: BLE001
            indices_df = None
    if indices_df is not None and not indices_df.empty and "index" in indices_df.columns:
        for _, r in indices_df.iterrows():
            nm = str(r.get("index") or "").upper().strip()
            pct = r.get("pct_change")
            if nm and pct is not None and pd.notna(pct):
                live_map[nm] = float(pct)

    def _load_closes(idx_name: str) -> Optional[pd.Series]:
        y_sym = yahoo_symbol(idx_name, "indian_equities")
        try:
            df = store.ohlcv(y_sym, "1d", use_cache=use_cache, source=source)
            if df is not None and not df.empty and "close" in df.columns:
                return df["close"]
        except Exception as exc:  # noqa: BLE001
            log.debug("sector RS daily fetch failed for %s (%s): %s", idx_name, y_sym, exc)
        return None

    nifty_c = _load_closes("NIFTY 50")
    n_1d = live_map.get("NIFTY 50")
    if n_1d is None and nifty_c is not None:
        n_1d = _period_return_pct(nifty_c, 1)
    n_1w = _period_return_pct(nifty_c, 5) if nifty_c is not None else None
    n_1m = _period_return_pct(nifty_c, 21) if nifty_c is not None else None
    n_3m = _period_return_pct(nifty_c, 63) if nifty_c is not None else None

    rows: List[Dict[str, Any]] = []
    for sec_name, idx_name in target_sectors:
        c = _load_closes(idx_name)
        r1d = live_map.get(idx_name.upper())
        if r1d is None and c is not None:
            r1d = _period_return_pct(c, 1)
        r1w = _period_return_pct(c, 5) if c is not None else None
        r1m = _period_return_pct(c, 21) if c is not None else None
        r3m = _period_return_pct(c, 63) if c is not None else None

        rs1d = round(r1d - n_1d, 2) if (r1d is not None and n_1d is not None) else None
        rs1w = round(r1w - n_1w, 2) if (r1w is not None and n_1w is not None) else None
        rs1m = round(r1m - n_1m, 2) if (r1m is not None and n_1m is not None) else None
        rs3m = round(r3m - n_3m, 2) if (r3m is not None and n_3m is not None) else None

        ref = rs1w if rs1w is not None else rs1d
        if ref is None:
            status = "UNKNOWN"
        elif ref >= 0.5 and (rs1d is None or rs1d >= -0.5):
            status = "LEADING"
        elif ref <= -0.5 and (rs1d is None or rs1d <= 0.5):
            status = "LAGGING"
        else:
            status = "NEUTRAL"

        rows.append({
            "sector": sec_name,
            "index": idx_name,
            "ret_1d": r1d,
            "ret_1w": r1w,
            "ret_1m": r1m,
            "ret_3m": r3m,
            "rs_vs_nifty_1d": rs1d,
            "rs_vs_nifty_1w": rs1w,
            "rs_vs_nifty_1m": rs1m,
            "rs_vs_nifty_3m": rs3m,
            "status": status,
        })

    rows.sort(
        key=lambda r: (
            r["rs_vs_nifty_1w"] if r["rs_vs_nifty_1w"] is not None
            else (r["rs_vs_nifty_1d"] if r["rs_vs_nifty_1d"] is not None else -999.0)
        ),
        reverse=True,
    )
    return rows


def build_symbol_sector_context(
    symbols: Iterable[str],
    store: Any,
    *,
    nse_source: Optional[NseSource] = None,
    sector_overrides: Optional[Dict[str, str]] = None,
    use_cache: bool = True,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Return ``({symbol: {sector, sector_status, sector_rs_1d, sector_rs_1w}}, sector_table)``."""
    ind_map = load_nse_industry_map(nse_source, use_cache=True) if nse_source is not None else {}
    sec_rows = compute_sector_rs(store, nse_source=nse_source, use_cache=use_cache)
    by_sector = {r["sector"]: r for r in sec_rows}

    ctx: Dict[str, Dict[str, Any]] = {}
    for sym in symbols:
        s_clean = str(sym).replace(".NS", "").upper().strip()
        tv_sec = (sector_overrides or {}).get(s_clean)
        sec = classify_trading_sector(
            s_clean,
            nse_industry=ind_map.get(s_clean),
            tv_sector=tv_sec,
        )
        # Try parent index map if thematic sector maps to a tracked index (e.g. Insurance -> Fin Services)
        info = by_sector.get(sec)
        if info is None:
            idx_nm = sector_index_for(sec)
            if idx_nm:
                info = next((r for r in sec_rows if r["index"] == idx_nm), None)
        ctx[s_clean] = {
            "sector": sec,
            "sector_status": info["status"] if info else None,
            "sector_rs_1d": info["rs_vs_nifty_1d"] if info else None,
            "sector_rs_1w": info["rs_vs_nifty_1w"] if info else None,
            "sector_rs_1m": info["rs_vs_nifty_1m"] if info else None,
        }
    return ctx, sec_rows
