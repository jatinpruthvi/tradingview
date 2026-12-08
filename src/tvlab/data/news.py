"""India market & stock headlines via Google News RSS, tagged for event risk.

Adapted from ``heysanjeevv/market-lab`` (MIT, ``sx/news.py``). Fetches public
India-edition RSS feeds using the Python standard library (``urllib`` +
``xml.etree.ElementTree``), deduplicates titles, and tags headlines into:

- ``RESULTS`` — quarterly earnings, profit, revenue, EBITDA announcements
- ``POLICY``  — RBI, SEBI, ministry, budget, tariff, GST, USFDA/FDA, bans, subsidies
- ``NEWS``    — general corporate/sector news

This gives intraday option-buying and delivery swing scans an explicit event-risk
head-up beyond static earnings calendars (for example, sudden USFDA notices on
pharma names or RBI circulars on banks/NBFCs).
"""

from __future__ import annotations

import logging
import re
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional, Tuple

from .nse import Http

log = logging.getLogger(__name__)

GOOGLE_NEWS_RSS = (
    "https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
)

RESULTS_RE = re.compile(
    r"\b(q[1-4]|quarter|results?|profit|earnings|revenue|ebitda|net income|fy2\d)\b",
    re.I,
)
POLICY_RE = re.compile(
    r"\b(rbi|sebi|government|govt|ministry|policy|budget|tariff|gst|duty|"
    r"cabinet|regulat\w*|ban|subsid\w*|import|export curb|centre|minister|usfda|fda)\b",
    re.I,
)

SECTOR_NEWS_QUERIES: Dict[str, str] = {
    "Railways": "railway stocks OR IRCTC OR RVNL OR IRFC",
    "Energy": "power stocks OR oil gas stocks india OR coal india OR ntpc",
    "Infra": "infrastructure stocks india OR L&T order",
    "Cons Durables": "consumer durables stocks india OR dixon OR voltas OR havells",
    "Metal": "metal stocks india OR tata steel OR hindalco OR jsw steel",
    "Tourism": "hotel stocks india OR indigo OR tourism stocks",
    "Defence": "defence stocks india OR HAL OR BEL OR mazagon dock",
    "Auto": "auto stocks india OR maruti OR tata motors sales",
    "Chemicals": "chemical stocks india",
    "PSU Bank": "psu bank stocks OR SBI OR bank of baroda",
    "Cap Markets": "BSE share OR CDSL OR MCX OR capital market stocks",
    "Realty": "realty stocks india OR DLF OR godrej properties",
    "FMCG": "fmcg stocks india OR HUL OR ITC OR nestle india",
    "Fin Services": "nbfc stocks india OR bajaj finance",
    "Healthcare": "hospital stocks india OR apollo hospitals OR max healthcare",
    "IT": "IT stocks india OR infosys OR tcs OR wipro",
    "Bank": "bank stocks india OR HDFC bank OR ICICI bank",
    "Pharma": "pharma stocks india OR sun pharma OR usfda",
    "Media": "media stocks india OR zee OR sun tv OR PVR",
    "Cement": "cement stocks india OR ultratech OR ambuja",
}

_CACHE_TTL_SEC = 900.0
_CACHE_LOCK = threading.Lock()
_CACHE: Dict[Tuple[str, int], Tuple[float, List[Dict[str, Any]]]] = {}


def clear_news_cache() -> None:
    """Clear the in-memory Google News RSS cache (primarily for tests)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def tag_headline(title: str) -> str:
    """Classify a headline as ``RESULTS``, ``POLICY``, or ``NEWS``."""
    if RESULTS_RE.search(title or ""):
        return "RESULTS"
    if POLICY_RE.search(title or ""):
        return "POLICY"
    return "NEWS"


def parse_news_rss(
    xml_bytes: bytes,
    *,
    days: int = 30,
    limit: int = 20,
    now_utc: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Parse Google News RSS XML bytes into sorted, deduplicated headline dicts."""
    root = ET.fromstring(xml_bytes)
    ref_now = now_utc or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    cutoff = ref_now - timedelta(days=max(1, int(days)))

    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for it in root.iter("item"):
        src = (it.findtext("source") or "").strip()
        title = (it.findtext("title") or "").strip()
        if not title:
            continue
        if src and title.endswith(" - " + src):
            title = title[: -len(src) - 3].strip()
        key = title.lower()[:60]
        if key in seen:
            continue
        seen.add(key)

        pub_raw = it.findtext("pubDate")
        if not pub_raw:
            continue
        try:
            pub_dt = parsedate_to_datetime(pub_raw)
        except Exception:  # noqa: BLE001
            continue
        if pub_dt.tzinfo is None:
            pub_dt = pub_dt.replace(tzinfo=timezone.utc)
        if pub_dt < cutoff:
            continue

        age_hours = round(max(0.0, (ref_now - pub_dt).total_seconds() / 3600.0), 1)
        out.append({
            "time": pub_dt.isoformat(),
            "age_hours": age_hours,
            "title": title,
            "source": src,
            "link": (it.findtext("link") or "").strip(),
            "tag": tag_headline(title),
        })

    out.sort(key=lambda x: x["time"], reverse=True)
    return out[:max(1, int(limit))]


def search_news(
    query: str,
    *,
    days: int = 30,
    limit: int = 20,
    http: Optional[Http] = None,
    use_cache: bool = True,
    now_utc: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Query Google News RSS (India edition) with 15-minute in-memory caching."""
    q = str(query or "").strip()
    if not q:
        return []
    cache_key = (q, int(days))
    if use_cache:
        with _CACHE_LOCK:
            cached = _CACHE.get(cache_key)
            if cached is not None and (time.time() - cached[0]) < _CACHE_TTL_SEC:
                return list(cached[1][:limit])

    client = http or Http()
    encoded_q = urllib.parse.quote(f"{q} when:{int(days)}d")
    url = GOOGLE_NEWS_RSS.format(q=encoded_q)
    try:
        raw = client.get(url)
        items = parse_news_rss(raw, days=days, limit=max(limit, 20), now_utc=now_utc)
    except Exception as exc:  # noqa: BLE001
        log.debug("Google News RSS fetch failed for %r (%s)", q, exc)
        with _CACHE_LOCK:
            fallback = _CACHE.get(cache_key)
            return list(fallback[1][:limit]) if fallback else []

    if use_cache:
        with _CACHE_LOCK:
            _CACHE[cache_key] = (time.time(), items)
    return items[:limit]


def fetch_stock_news(
    symbol: str,
    company: Optional[str] = None,
    *,
    days: int = 14,
    limit: int = 8,
    http: Optional[Http] = None,
    use_cache: bool = True,
    now_utc: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Fetch recent India headlines for an NSE stock symbol / company name."""
    sym = str(symbol).replace(".NS", "").upper().strip()
    short = re.sub(
        r"\b(limited|ltd\.?|corporation|corp\.?|india|industries)\b",
        "",
        company or sym,
        flags=re.I,
    ).strip(" .,")
    if short and short.upper() != sym:
        query = f'"{short}" OR "{sym} NSE"'
    else:
        query = f'"{sym}" stock OR "{sym} NSE"'
    return search_news(
        query, days=days, limit=limit, http=http, use_cache=use_cache, now_utc=now_utc,
    )


def fetch_sector_news(
    sector: str,
    *,
    days: int = 14,
    limit: int = 10,
    http: Optional[Http] = None,
    use_cache: bool = True,
    now_utc: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Fetch recent India headlines for a sector name."""
    q = SECTOR_NEWS_QUERIES.get(sector, f"{sector} stocks india")
    return search_news(
        q, days=days, limit=limit, http=http, use_cache=use_cache, now_utc=now_utc,
    )


def fetch_market_news(
    *,
    days: int = 7,
    limit: int = 15,
    http: Optional[Http] = None,
    use_cache: bool = True,
    now_utc: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Fetch broad Indian equity market headlines (Nifty / Sensex)."""
    return search_news(
        'sensex OR nifty OR "stock market" india',
        days=days, limit=limit, http=http, use_cache=use_cache, now_utc=now_utc,
    )


@dataclass(frozen=True)
class NewsCatalystSummary:
    """Compact summary of recent stock/sector news for pre-trade risk awareness."""

    total: int = 0
    results_count: int = 0
    policy_count: int = 0
    top_tag: Optional[str] = None          # "RESULTS" | "POLICY" | "NEWS"
    latest_title: Optional[str] = None
    latest_age_hours: Optional[float] = None
    alert: Optional[str] = None
    headlines: List[Dict[str, Any]] = field(default_factory=list)


def summarize_news_catalysts(
    headlines: List[Dict[str, Any]],
    *,
    recent_hours: float = 72.0,
) -> NewsCatalystSummary:
    """Summarize parsed headlines, highlighting fresh ``RESULTS`` or ``POLICY`` risks."""
    if not headlines:
        return NewsCatalystSummary()

    recent = [
        h for h in headlines
        if h.get("age_hours") is None or float(h["age_hours"]) <= float(recent_hours)
    ]
    pool = recent or headlines
    res_items = [h for h in pool if h.get("tag") == "RESULTS"]
    pol_items = [h for h in pool if h.get("tag") == "POLICY"]

    top_item = (res_items[0] if res_items else (pol_items[0] if pol_items else pool[0]))
    top_tag = str(top_item.get("tag") or "NEWS")
    title = str(top_item.get("title") or "")
    age_h = top_item.get("age_hours")

    alert: Optional[str] = None
    if res_items or pol_items:
        age_lbl = (
            f"{age_h:.0f}h ago"
            if (age_h is not None and age_h < 48.0)
            else (f"{age_h / 24.0:.1f}d ago" if age_h is not None else "recent")
        )
        short_title = title[:88] + ("..." if len(title) > 88 else "")
        alert = f"{top_tag} ({age_lbl}): {short_title}"

    return NewsCatalystSummary(
        total=len(headlines),
        results_count=len(res_items),
        policy_count=len(pol_items),
        top_tag=top_tag,
        latest_title=title or None,
        latest_age_hours=float(age_h) if age_h is not None else None,
        alert=alert,
        headlines=headlines[:5],
    )
