"""Unified global scan combining all live tvlab NSE scanners in one pass.

Pulls shared market data once and emits one structured report covering:
1. Index Option-Chain Positioning (``NIFTY``, ``BANKNIFTY``: COA, EOR/EOS, PCR, ΔOI)
2. Intraday Option Buying (``ORB`` + ``NIFTY DONCHIAN``) in both **Strong** and **Weak** modes + Short-Covering watch
3. Top-500 ``1W-1M`` Equity Delivery COMBO (Weekly NIFTY 500 fundamentals + ``DONCHIAN_20`` / ``SMC_SWEEP``)
4. Swing-to-Options F&O Overlay (monthly 0.65-delta CE quotes for delivery ``* PICK`` stocks that have F&O chains)
5. Optional ``+1%..+8%`` BTST Futures Watch (informational; futures ~8.2 bp vs cash ~31 bp)
"""

from __future__ import annotations

import logging
import threading
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..backtest.option_costs import resolve_lot_size
from ..config import AppConfig
from ..data.fundamentals import FundamentalSnapshot
from ..data.nse import IST
from ..data.option_chain import (
    ChainHttp,
    chain_record,
    contract_expiries,
    ltp_features,
    pick_expiry,
    snapshot_ltp,
)
from ..data.store import DataStore
from .delivery_swing import (
    DEFAULT_WEEKLY_WATCHLIST,
    DeliveryScanConfig,
    DeliverySwingCandidate,
    DeliveryWatchlistConfig,
    scan_delivery_swing,
)
from .high_scan import (
    HighFilterConfig,
    HighScanCandidate,
    scan_high_momentum,
)
from .options_scan import (
    DEFAULT_INDEX_SCAN_SYMBOLS,
    INDEX_YF_MAP,
    OptionFilterConfig,
    OptionScanCandidate,
    _derive_wall_flow,
    pick_option_contract,
    scan_live_options,
    select_active_fo_symbols,
)

log = logging.getLogger(__name__)


class _CachedChainHttp:
    """Thread-safe in-memory wrapper over ``ChainHttp`` so one global run never fetches a chain twice."""

    def __init__(self, inner: ChainHttp) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self._cache: Dict[str, Any] = {}

    def get_json(self, url: str, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            if url in self._cache:
                return self._cache[url]
        val = self._inner.get_json(url, *args, **kwargs)
        with self._lock:
            self._cache[url] = val
        return val

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _SharedNseSource:
    """Thread-safe in-memory wrapper over ``NseSource`` for single-pass global scans."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self._mw_cache: Dict[str, Any] = {}
        self._indices_cache: Optional[Any] = None
        self._holidays_cache: Optional[Any] = None
        self._symbols_cache: Optional[List[str]] = None

    def market_watch(self, index: Optional[str] = None) -> List[Dict[str, Any]]:
        key = str(index or "")
        with self._lock:
            if key in self._mw_cache:
                return list(self._mw_cache[key])
        val = self._inner.market_watch(index)
        with self._lock:
            self._mw_cache[key] = list(val or [])
        return list(val or [])

    def indices(self) -> Any:
        with self._lock:
            if self._indices_cache is not None:
                return self._indices_cache
        val = self._inner.indices()
        with self._lock:
            self._indices_cache = val
        return val

    def trading_holidays(self) -> Any:
        with self._lock:
            if self._holidays_cache is not None:
                return set(self._holidays_cache)
        val = self._inner.trading_holidays()
        with self._lock:
            self._holidays_cache = set(val)
        return set(val)

    def list_symbols(self) -> List[str]:
        with self._lock:
            if self._symbols_cache is not None:
                return list(self._symbols_cache)
        val = self._inner.list_symbols()
        with self._lock:
            self._symbols_cache = list(val)
        return list(val)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _SharedBarStore:
    """Thread-safe in-memory OHLCV + NseSource cache shared across all scanners in one global pass.

    Eliminates redundant Yahoo ``5m``/``1d`` and NSE ``market_watch`` calls when
    bifurcating results across STRONG, WEAK, HIGH, DELIVERY, SWING_OPT and Sector RS.
    """

    def __init__(self, inner: Any, shared_nse: Optional[_SharedNseSource] = None) -> None:
        self._inner = inner
        self._shared_nse = shared_nse
        self._lock = threading.Lock()
        self._bars: Dict[Tuple[str, str, str, str, str], pd.DataFrame] = {}

    def ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        start: Optional[str] = None,
        end: Optional[str] = None,
        limit: Optional[int] = None,
        use_cache: bool = False,
        source: Optional[str] = None,
    ) -> pd.DataFrame:
        norm_sym = str(symbol).strip().upper()
        if norm_sym.endswith(".NS"):
            norm_sym = norm_sym[:-3]
        key = (norm_sym, str(timeframe), str(start or ""), str(end or ""), str(limit or ""))
        full_key = (norm_sym, str(timeframe), "", "", "")
        with self._lock:
            if key in self._bars:
                return self._bars[key]
            # Slice full cached series (e.g. 365d default) when a sub-window is asked
            if (start or end) and not limit and full_key in self._bars:
                base = self._bars[full_key]
                if not base.empty and isinstance(base.index, pd.DatetimeIndex):
                    sliced = base
                    if start:
                        st_ts = pd.Timestamp(start)
                        if sliced.index.tz is not None and st_ts.tzinfo is None:
                            st_ts = st_ts.tz_localize(sliced.index.tz)
                        elif sliced.index.tz is None and st_ts.tzinfo is not None:
                            st_ts = st_ts.tz_localize(None)
                        sliced = sliced[sliced.index >= st_ts]
                    if end:
                        en_ts = pd.Timestamp(end)
                        if sliced.index.tz is not None and en_ts.tzinfo is None:
                            en_ts = en_ts.tz_localize(sliced.index.tz)
                        elif sliced.index.tz is None and en_ts.tzinfo is not None:
                            en_ts = en_ts.tz_localize(None)
                        sliced = sliced[sliced.index <= en_ts]
                    if not sliced.empty:
                        return sliced

        kw: Dict[str, Any] = {"use_cache": use_cache}
        if start is not None:
            kw["start"] = start
        if end is not None:
            kw["end"] = end
        if limit is not None:
            kw["limit"] = limit
        if source is not None:
            kw["source"] = source
        df = self._inner.ohlcv(symbol, timeframe, **kw)
        if df is not None and not df.empty:
            with self._lock:
                self._bars[key] = df
        return df

    def __getattr__(self, name: str) -> Any:
        if name == "source":
            raw_source = getattr(self._inner, "source")

            def _wrapped_source(src_name: Optional[str] = None) -> Any:
                src_obj = raw_source(src_name)
                if src_name == "nse" and self._shared_nse is None:
                    self._shared_nse = _SharedNseSource(src_obj)
                    return self._shared_nse
                if src_name == "nse" and self._shared_nse is not None:
                    return self._shared_nse
                return src_obj

            return _wrapped_source
        return getattr(self._inner, name)


@dataclass(frozen=True)
class SwingOptionOverlay:
    """Monthly F&O option quote attached to a 1W-1M delivery ``* PICK`` when available."""

    symbol: str
    setup: str
    spot: float
    fo_eligible: bool
    expiry: Optional[str] = None
    dte: Optional[int] = None
    strike: Optional[float] = None
    option_ltp: Optional[float] = None
    spread_pct: Optional[float] = None
    option_volume: int = 0
    option_oi: int = 0
    delta: Optional[float] = None
    atm_iv: Optional[float] = None
    rv20: Optional[float] = None
    iv_rv_ratio: Optional[float] = None
    oi_pcr: Optional[float] = None
    vol_pcr: Optional[float] = None
    wall_flow: Optional[str] = None
    lot_size: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GlobalScanReport:
    """Consolidated snapshot across all tvlab NSE option & equity scanners."""

    as_of_ist: str
    index_ltp: List[Dict[str, Any]] = field(default_factory=list)
    options_strong_approved: List[OptionScanCandidate] = field(default_factory=list)
    options_weak_approved: List[OptionScanCandidate] = field(default_factory=list)
    options_short_covering: List[OptionScanCandidate] = field(default_factory=list)
    options_near_misses: List[OptionScanCandidate] = field(default_factory=list)
    options_all_weak: List[OptionScanCandidate] = field(default_factory=list)
    high_approved: List[HighScanCandidate] = field(default_factory=list)
    high_near_misses: List[HighScanCandidate] = field(default_factory=list)
    high_all: List[HighScanCandidate] = field(default_factory=list)
    delivery_selected: List[DeliverySwingCandidate] = field(default_factory=list)
    delivery_approved: List[DeliverySwingCandidate] = field(default_factory=list)
    delivery_vetoed: List[DeliverySwingCandidate] = field(default_factory=list)
    delivery_meta: Dict[str, Any] = field(default_factory=dict)
    swing_option_overlays: List[SwingOptionOverlay] = field(default_factory=list)
    btst_watch: List[Dict[str, Any]] = field(default_factory=list)
    sector_rs: List[Dict[str, Any]] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "as_of_ist": self.as_of_ist,
            "index_ltp": self.index_ltp,
            "sector_rs": self.sector_rs,
            "options": {
                "strong_approved": [c.to_dict() for c in self.options_strong_approved],
                "weak_approved": [c.to_dict() for c in self.options_weak_approved],
                "high_approved": [c.to_dict() for c in self.high_approved],
                "short_covering": [c.to_dict() for c in self.options_short_covering],
                "near_misses": [c.to_dict() for c in self.options_near_misses],
                "high_near_misses": [c.to_dict() for c in self.high_near_misses],
                "total_evaluated": len(self.options_all_weak),
                "high_total_evaluated": len(self.high_all),
            },
            "delivery": {
                "meta": self.delivery_meta,
                "selected": [c.to_dict() for c in self.delivery_selected],
                "approved": [c.to_dict() for c in self.delivery_approved],
                "vetoed_count": len(self.delivery_vetoed),
            },
            "swing_option_overlays": [s.to_dict() for s in self.swing_option_overlays],
            "btst_watch": self.btst_watch,
            "errors": self.errors,
        }


def _build_swing_option_overlays(
    picks: Sequence[DeliverySwingCandidate],
    *,
    store: DataStore,
    http: ChainHttp,
    as_of_date: date,
    use_cache: bool,
) -> List[SwingOptionOverlay]:
    """Attach monthly (14+ DTE) 0.65-delta CE chains for delivery ``* PICK`` stocks."""
    if not picks:
        return []
    out: List[SwingOptionOverlay] = []
    start_str = (as_of_date - timedelta(days=90)).isoformat()

    for c in picks:
        sym = c.symbol
        try:
            exps = contract_expiries(http, sym)
            expiry, dte = pick_expiry(exps or [], today=as_of_date, min_dte=14)
            if not expiry:
                out.append(SwingOptionOverlay(symbol=sym, setup=c.setup, spot=c.close, fo_eligible=False))
                continue
            rec = chain_record(http, sym, expiry)
            if not rec or not (rec.get("data") or []):
                out.append(SwingOptionOverlay(symbol=sym, setup=c.setup, spot=c.close, fo_eligible=False))
                continue

            rv20_pct: Optional[float] = None
            try:
                df1d = store.ohlcv(f"{sym}.NS", "1d", start=start_str, use_cache=True, source="yahoo_chart")
                if len(df1d) >= 22:
                    rets = np.log(df1d["close"] / df1d["close"].shift(1)).dropna()
                    rv20_pct = round(float(rets.iloc[-20:].std() * np.sqrt(252.0) * 100.0), 2)
            except Exception:  # noqa: BLE001
                rv20_pct = None

            rv_frac = (rv20_pct / 100.0) if (rv20_pct and rv20_pct > 0) else 0.30
            opt = pick_option_contract(
                rec, c.close, dte or 20, rv_frac, 1,
                target_delta=0.65, symbol=sym,
                prefer_liquid=True, min_volume=500, min_oi=500, max_spread_pct=1.5,
            )
            ltp = ltp_features(rec) or {}
            if not opt:
                out.append(SwingOptionOverlay(symbol=sym, setup=c.setup, spot=c.close, fo_eligible=True, expiry=expiry, dte=dte))
                continue
            atm_iv = opt.get("atm_iv")
            iv_rv = round(float(atm_iv) / rv20_pct, 2) if (atm_iv and rv20_pct and rv20_pct > 0) else None
            out.append(SwingOptionOverlay(
                symbol=sym,
                setup=c.setup,
                spot=c.close,
                fo_eligible=True,
                expiry=expiry,
                dte=dte,
                strike=opt.get("strike"),
                option_ltp=opt.get("ltp"),
                spread_pct=opt.get("spread_pct"),
                option_volume=int(opt.get("volume") or 0),
                option_oi=int(opt.get("oi") or 0),
                delta=opt.get("delta"),
                atm_iv=atm_iv,
                rv20=rv20_pct,
                iv_rv_ratio=iv_rv,
                oi_pcr=ltp.get("oi_pcr"),
                vol_pcr=ltp.get("vol_pcr"),
                wall_flow=_derive_wall_flow(1, ltp),
                lot_size=resolve_lot_size(sym, rec, opt),
            ))
        except Exception as exc:  # noqa: BLE001
            log.debug("%s swing-option overlay skipped (%s)", sym, exc)
            out.append(SwingOptionOverlay(symbol=sym, setup=c.setup, spot=c.close, fo_eligible=False))
    return out


def _btst_watch_from_quotes(
    fo_symbols: Sequence[str],
    feed: Any,
    *,
    now: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """The same +1%..+8% watch, priced from live Fyers quotes.

    Inside 15:15-15:25 the cached NSE bars are yesterday's print, so the watch
    built from them reports a day-old move and cannot sit in the entry window it
    is written for. The quote feed carries today's last price and yesterday's
    official close, which is exactly the two prices the rule compares.

    ``now`` is the scan clock, not ``Quote.ts``: the quote's ``tt`` is the
    session's date (measured: 00:00 UTC on every entry), so it says nothing
    about when the last price was hit and must not be printed as one.
    """
    names = [str(s) for s in fo_symbols if str(s).upper() != "NIFTY"]
    if not names:
        return []
    stamp = (now or datetime.now(IST)).astimezone(IST).strftime("%H:%M")
    rows: List[Dict[str, Any]] = []
    for q in feed.quotes(names).values():
        prev = float(q.prev_close or 0.0)
        last = float(q.ltp or 0.0)
        if prev <= 0 or last <= 0:
            continue
        chg = (last / prev - 1.0) * 100.0
        if not (1.0 <= chg <= 8.0):
            continue
        rows.append({
            "symbol": q.short_name,
            "prev_close": round(prev, 2),
            "current": round(last, 2),
            "chg_pct": round(chg, 2),
            "as_of_ist": stamp,
        })
    return sorted(rows, key=lambda r: -r["chg_pct"])


def _compute_btst_watch(
    fo_symbols: Sequence[str],
    *,
    store: DataStore,
    as_of_date: date,
    quote_feed: Optional[Any] = None,
    now_ist: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Return Top-40 F&O stocks currently up +1%..+8% vs yesterday's close (informational).

    ``quote_feed`` is the live Fyers feed, used when the caller has one: on the
    15:15-15:25 window it is the only source carrying today's print. Without
    it (or if it fails) the watch falls back to the cached NSE bars, which say
    so through their timestamps rather than silently looking current.
    """
    if quote_feed is not None:
        try:
            return _btst_watch_from_quotes(fo_symbols, quote_feed, now=now_ist)
        except Exception as exc:  # noqa: BLE001 - the watch is informational
            log.warning("BTST watch: live quotes failed (%s); trying batch spark", exc)

    # Batch Yahoo spark fast-path: 20 symbols per HTTP call gives live LTP vs prev_close
    # without waiting on 40 sequential store.ohlcv() reads.
    names = [str(s) for s in fo_symbols if str(s).upper() != "NIFTY"]
    if names and hasattr(store, "source"):
        try:
            ysrc = store.source("yahoo_chart")
            if hasattr(ysrc, "fetch_spark"):
                sp = ysrc.fetch_spark(names, interval="1m", range_str="1d")
                stamp = (now_ist or datetime.now(IST)).astimezone(IST).strftime("%H:%M")
                spark_rows: List[Dict[str, Any]] = []
                for sym, rec in sp.items():
                    prev = rec.get("prev_close")
                    cur = rec.get("ltp")
                    if not (prev and cur and prev > 0 and cur > 0):
                        continue
                    chg = (float(cur) / float(prev) - 1.0) * 100.0
                    if 1.0 <= chg <= 8.0:
                        spark_rows.append({
                            "symbol": sym,
                            "prev_close": round(float(prev), 2),
                            "current": round(float(cur), 2),
                            "chg_pct": round(chg, 2),
                            "as_of_ist": stamp,
                        })
                if spark_rows:
                    return sorted(spark_rows, key=lambda r: -r["chg_pct"])
        except Exception as exc:  # noqa: BLE001
            log.debug("BTST watch: Yahoo spark fallback skipped (%s)", exc)

    rows: List[Dict[str, Any]] = []
    for sym in fo_symbols:
        if sym == "NIFTY":
            continue
        try:
            df5 = store.ohlcv(f"{sym}.NS", "5m", use_cache=True, source="nse")
            df1d = store.ohlcv(f"{sym}.NS", "1d", use_cache=True, source="nse")
            if df5.empty or df1d.empty:
                continue
            idx = df5.index.tz_convert(IST) if df5.index.tz is not None else df5.index
            latest_day = idx.normalize().max()
            cur = float(df5[idx.normalize() == latest_day]["close"].iloc[-1])
            d_idx = df1d.index.tz_convert(IST) if df1d.index.tz is not None else df1d.index
            prior = df1d[d_idx.normalize() < latest_day]
            if prior.empty:
                continue
            prev_c = float(prior["close"].iloc[-1])
            if prev_c <= 0:
                continue
            chg = (cur / prev_c - 1.0) * 100.0
            if 1.0 <= chg <= 8.0:
                rows.append({
                    "symbol": sym,
                    "prev_close": round(prev_c, 2),
                    "current": round(cur, 2),
                    "chg_pct": round(chg, 2),
                    "as_of_ist": idx[-1].strftime("%H:%M"),
                })
        except Exception:  # noqa: BLE001
            continue
    return sorted(rows, key=lambda r: -r["chg_pct"])


def run_global_scan(
    cfg_intraday: AppConfig,
    cfg_delivery: AppConfig,
    *,
    store: Optional[DataStore] = None,
    http: Optional[ChainHttp] = None,
    top_fo: int = 100,
    delivery_symbols: Optional[Sequence[str]] = None,
    option_symbols: Optional[Sequence[str]] = None,
    high_symbols: Optional[Sequence[str]] = None,
    capital: float = 100_000.0,
    max_slots: int = 8,
    max_per_sector: int = 2,
    refresh_weekly: bool = False,
    include_live_bar: bool = False,
    with_btst: bool = False,
    include_swing_options: bool = True,
    use_cache: bool = False,
    watchlist_path: Path = DEFAULT_WEEKLY_WATCHLIST,
    nse_source: Any = None,
    quote_feed: Optional[Any] = None,
    fundamentals_fetcher: Optional[Callable[..., Dict[str, FundamentalSnapshot]]] = None,
    now_ist: Optional[datetime] = None,
    index_symbols: Optional[Sequence[str]] = None,
    include_sector_rs: bool = False,
    include_news: bool = False,
    include_high: bool = True,
) -> GlobalScanReport:
    """Execute all live tvlab scanners once and return a unified :class:`GlobalScanReport`."""
    now = now_ist or datetime.now(IST)
    today = now.date()
    raw_st = store or DataStore(cfg_intraday)
    shared_nse: Any = _SharedNseSource(nse_source) if nse_source is not None else None
    st: Any = _SharedBarStore(raw_st, shared_nse=shared_nse)
    raw_http = http or ChainHttp()
    cached_http: Any = _CachedChainHttp(raw_http)
    eff_nse = shared_nse
    if eff_nse is None and hasattr(st, "source"):
        try:
            eff_nse = st.source("nse")
        except Exception:  # noqa: BLE001
            eff_nse = None
    errors: Dict[str, str] = {}
    idx_list = tuple(index_symbols) if index_symbols is not None else DEFAULT_INDEX_SCAN_SYMBOLS

    # 1. Index Option-Chain Positioning (all configured NSE indices)
    index_ltp: List[Dict[str, Any]] = []
    nifty_writer_bias: Optional[int] = None
    for idx_sym in idx_list:
        try:
            row = snapshot_ltp(cached_http, idx_sym, today=today, min_dte=0)
            bias_val = row.get("net_writer_bias")
            if isinstance(bias_val, (int, float)):
                b_int = int(bias_val)
                row["writer_bias_note"] = (
                    "SUPPORTS CE / CAPS PE" if b_int > 0 else ("CAPS CE / FAVORS PE" if b_int < 0 else "NEUTRAL")
                )
                if idx_sym == "NIFTY":
                    nifty_writer_bias = b_int
            else:
                row["writer_bias_note"] = "NEUTRAL"
            index_ltp.append(row)
        except Exception as exc:  # noqa: BLE001
            errors[f"index_ltp:{idx_sym}"] = f"{type(exc).__name__}: {exc}"

    # 2. Intraday Options Scan (Strong + Weak) sharing cached bars & chains
    opt_syms = (
        [str(s).replace(".NS", "").upper() for s in option_symbols]
        if option_symbols
        else (select_active_fo_symbols(
            cfg_intraday, top_n=top_fo, store=st, nse_source=eff_nse, indices=idx_list,
        ) if not use_cache else None)
    )

    sector_table: List[Dict[str, Any]] = []
    sector_ctx: Dict[str, Dict[str, Any]] = {}
    if include_sector_rs:
        try:
            from .sector import build_symbol_sector_context  # noqa: PLC0415

            sector_ctx, sector_table = build_symbol_sector_context(
                opt_syms or (), st, nse_source=eff_nse, use_cache=use_cache,
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("global scan sector RS skipped (%s)", exc)

    strong_rows: List[OptionScanCandidate] = []
    weak_rows: List[OptionScanCandidate] = []
    try:
        strong_rows, err_s = scan_live_options(
            cfg_intraday, opt_syms, store=st, http=cached_http,
            rules=OptionFilterConfig(
                capital=capital,
                include_sector_rs=include_sector_rs,
                include_news=include_news,
            ),
            use_cache=use_cache, signal_engine="both", top_fo=0 if opt_syms else top_fo,
            nse_source=eff_nse, index_net_writer_bias=nifty_writer_bias,
            sector_context=sector_ctx or None,
        )
        for k, v in err_s.items():
            errors[f"options:{k}"] = v
    except Exception as exc:  # noqa: BLE001
        errors["options_strong"] = f"{type(exc).__name__}: {exc}"

    try:
        # Reuse warm _SharedBarStore & _CachedChainHttp from Pass 1 so Pass 2 makes 0 extra API calls
        weak_rows, _ = scan_live_options(
            cfg_intraday, opt_syms, store=st, http=cached_http,
            rules=OptionFilterConfig.weak(
                capital=capital,
                include_sector_rs=include_sector_rs,
                include_news=include_news,
            ),
            use_cache=True if not use_cache and strong_rows else use_cache,
            signal_engine="both", top_fo=0 if opt_syms else top_fo,
            nse_source=eff_nse, index_net_writer_bias=nifty_writer_bias,
            sector_context=sector_ctx or None,
        )
    except Exception as exc:  # noqa: BLE001
        errors["options_weak"] = f"{type(exc).__name__}: {exc}"

    strong_approved = [r for r in strong_rows if r.approved]
    strong_keys = {(r.symbol, r.setup) for r in strong_approved}
    weak_approved = [r for r in weak_rows if r.approved and (r.symbol, r.setup) not in strong_keys]
    short_covering = [
        r for r in weak_rows
        if r.wall_flow in ("CALL_SHORT_COVERING", "PUT_SHORT_COVERING") and r.option_ltp is not None
    ]
    near_misses = [
        r for r in weak_rows
        if (not r.approved) and r.option_ltp is not None and len(r.vetoes) <= 3
    ]

    # 2b. High-Convexity Option Breakout Scan (-high: RS >= 90% + CALL_SHORT_COVERING)
    high_all: List[HighScanCandidate] = []
    high_approved: List[HighScanCandidate] = []
    high_near_misses: List[HighScanCandidate] = []
    if include_high:
        try:
            eff_high_syms = high_symbols
            if eff_high_syms is None and option_symbols and (eff_nse is None and not hasattr(st, "source")):
                eff_high_syms = [s for s in opt_syms if s not in INDEX_YF_MAP] if opt_syms else None
            idx_side_shared = next(
                (r.index_intraday_side for r in (strong_rows or weak_rows) if r.index_intraday_side != 0),
                None,
            )
            high_all, err_h = scan_high_momentum(
                cfg_intraday,
                eff_high_syms,
                store=st,
                http=cached_http,
                rules=HighFilterConfig(
                    top_fo=top_fo,
                    capital=capital,
                    include_sector_rs=include_sector_rs,
                    include_news=include_news,
                ),
                today=today,
                now_ist=now,
                use_cache=use_cache,
                nse_source=eff_nse,
                sector_context=sector_ctx or None,
                index_intraday_side=idx_side_shared,
                index_net_writer_bias=nifty_writer_bias,
            )
            high_approved = [r for r in high_all if r.approved]
            high_near_misses = [
                r for r in high_all
                if (not r.approved) and r.option_ltp is not None and len(r.vetoes) <= 2
            ]
            for k, v in err_h.items():
                errors[f"high:{k}"] = v
        except Exception as exc:  # noqa: BLE001
            errors["high"] = f"{type(exc).__name__}: {exc}"

    # 3. Top-500 1W-1M Delivery Swing COMBO Scan
    deliv_selected: List[DeliverySwingCandidate] = []
    deliv_approved: List[DeliverySwingCandidate] = []
    deliv_vetoed: List[DeliverySwingCandidate] = []
    deliv_meta: Dict[str, Any] = {}
    try:
        scfg = DeliveryScanConfig(capital=capital, max_slots=max_slots, max_per_sector=max_per_sector)
        deliv_rows, deliv_meta = scan_delivery_swing(
            cfg_delivery, delivery_symbols, store=st, use_cache=use_cache,
            watchlist_path=watchlist_path, refresh_weekly=refresh_weekly,
            watchlist_cfg=DeliveryWatchlistConfig(), scan_cfg=scfg,
            nse_source=eff_nse, fundamentals_fetcher=fundamentals_fetcher,
            now_ist=now, include_live_bar=include_live_bar,
            include_sector_rs=include_sector_rs,
            include_news=include_news,
            sector_rows=sector_table or None,
        )
        deliv_selected = [r for r in deliv_rows if r.portfolio_selected]
        deliv_approved = [r for r in deliv_rows if r.approved and not r.portfolio_selected]
        deliv_vetoed = [r for r in deliv_rows if not r.approved]
        for k, v in (deliv_meta.get("errors") or {}).items():
            errors[f"delivery:{k}"] = v
    except Exception as exc:  # noqa: BLE001
        errors["delivery"] = f"{type(exc).__name__}: {exc}"

    # 4. Swing-to-Options F&O Overlay on Delivery * PICKs
    overlays: List[SwingOptionOverlay] = []
    if include_swing_options and deliv_selected:
        overlays = _build_swing_option_overlays(
            deliv_selected, store=st, http=cached_http, as_of_date=today, use_cache=use_cache,
        )

    # 5. Optional BTST Futures Watch (+1%..+8% intraday)
    btst_watch: List[Dict[str, Any]] = []
    if with_btst and opt_syms:
        btst_watch = _compute_btst_watch(opt_syms, store=st, as_of_date=today,
                                        quote_feed=quote_feed, now_ist=now)

    return GlobalScanReport(
        as_of_ist=now.strftime("%Y-%m-%d %H:%M"),
        index_ltp=index_ltp,
        options_strong_approved=strong_approved,
        options_weak_approved=weak_approved,
        options_short_covering=short_covering,
        options_near_misses=near_misses,
        options_all_weak=weak_rows,
        high_approved=high_approved,
        high_near_misses=high_near_misses,
        high_all=high_all,
        delivery_selected=deliv_selected,
        delivery_approved=deliv_approved,
        delivery_vetoed=deliv_vetoed,
        delivery_meta=deliv_meta,
        swing_option_overlays=overlays,
        btst_watch=btst_watch,
        sector_rs=sector_table,
        errors=errors,
    )
