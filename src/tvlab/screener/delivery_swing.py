"""Top-500 weekly fundamental screener & 1W-1M daily delivery COMBO scanner.

The 238-name numbers in the original docstring were a claim, not a committed
result. Reproduced 2026-12-03 on 241 liquid survivors at 40 bp round-trip cost
they are +3.4% CAGR / -31.4% DD in the 2021-2024 design window and +15.5% CAGR /
-9.0% DD in the 2025-2026 hold-out - i.e. the design fails the preset's own
kill criterion and the hold-out claim matches this reconstruction's gross (0 bp)
result. See ``config/presets/indian_delivery_swing.REPORT.md``; do not read this
docstring as a validation.

Two-stage weekly + daily workflow
---------------------------------
1. **Weekly fundamental & sector-aware filter** (:func:`refresh_weekly_watchlist`):
   Pulls ``NIFTY 500`` from NSE and fundamentals from TradingView (via
   ``tvscreener``), fixes the Indian Financials trap (skips FCF/D:E/CR for banks,
   NBFCs, and insurers) and the 97.6% missing ``free_cash_flow`` field on NSE,
   enforces ``MCap >= ₹3,000 Cr``, ``ROE >= 10%``, non-shrinking sales/EPS, and a
   7-day earnings blackout, then caches the approved list for 7 days.
2. **Daily 1W-1M COMBO signal scan** (:func:`scan_delivery_swing`):
   Checks ``>= ₹15 Cr/day`` turnover, computes causal 125d-to-5d Relative
   Strength ranks and universe ``EMA(50)`` breadth, and evaluates:
   - ``DONCHIAN_20`` (approved when ``RS Top 20%`` AND ``Breadth >= 45%``)
   - ``SMC_SWEEP`` (daily liquidity sweep + BOS/CHoCH, approved in all regimes)
   Outputs exact next-open reference & no-chase limit zone, ATR stop-loss,
   2.5R target, max holding days (25d / 30d), slot sizing, and sector caps.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import AppConfig, REPO_ROOT
from ..data.fundamentals import FundamentalSnapshot, fetch_fundamentals
from ..data.nse import IST, NseSource
from ..data.store import DataStore
from ..strategy import get

log = logging.getLogger(__name__)

DEFAULT_WEEKLY_WATCHLIST: Path = REPO_ROOT / "data" / "watchlists" / "nifty500_delivery_weekly.json"

#: Statutory cash delivery round-trip ~26 bp + 14 bp mid/smallcap slip = 40 bp total.
DELIVERY_RT_BPS: float = 40.0


@dataclass(frozen=True)
class DeliveryWatchlistConfig:
    """Sector-aware weekly fundamental quality gates for NIFTY 500 delivery."""

    nse_index: str = "NIFTY 500"
    min_market_cap_cr: float = 3_000.0   # ₹3,000 Cr (3e10 INR)
    min_roe_pct: float = 10.0            # 10% (TradingView reports decimals, 0.10)
    max_debt_to_equity: float = 2.0      # non-financials only
    min_current_ratio: float = 1.0       # non-financials only
    require_any_growth: bool = True      # skip stocks with BOTH EPS & Revenue YoY <= 0
    earnings_blackout_days: int = 7      # exclude if earnings within 7 days ahead
    watchlist_ttl_days: int = 7
    nse_fallback: bool = True            # fill TradingView gaps via direct NSE filings/quotes


@dataclass(frozen=True)
class DeliveryScanConfig:
    """Signal, liquidity, breadth, RS, and portfolio sizing thresholds."""

    min_turnover_cr: float = 15.0        # >= ₹15 Cr median 20d daily traded value
    rs_lookback_days: int = 125
    rs_skip_days: int = 5
    rs_min_pct: float = 80.0             # RS Top 20% (80th+ percentile)
    breadth_ema: int = 50
    breadth_min_pct: float = 45.0        # >= 45% of universe above EMA(50)
    donchian_period: int = 20
    donchian_exit_period: int = 10
    donchian_atr_period: int = 14
    donchian_atr_stop: float = 2.0
    donchian_r_mult: float = 2.5
    donchian_trend_ema: int = 50
    donchian_max_hold_days: int = 25
    smc_swing_length: int = 12
    smc_atr_period: int = 14
    smc_atr_stop: float = 1.8
    smc_r_mult: float = 2.5
    smc_bias_ema: int = 50
    smc_bias_adx_min: float = 22.0
    smc_max_hold_days: int = 30
    max_open_gap_pct: float = 1.5        # max acceptable gap above ref close at next open
    capital: float = 100_000.0
    max_slots: int = 8
    max_per_sector: int = 2
    rt_cost_bps: float = DELIVERY_RT_BPS


@dataclass(frozen=True)
class DeliverySwingCandidate:
    """One evaluated daily 1W-1M equity delivery candidate."""

    symbol: str
    as_of_date: str
    setup: str                           # "DONCHIAN_20" | "SMC_SWEEP"
    sector: str
    is_financial: bool
    close: float
    entry_ref: float
    entry_max_open: float
    stop_price: float
    target_price: float
    stop_pct: float
    target_pct: float
    max_hold_days: int
    rs_pct: Optional[float] = None
    mom_125_5_pct: Optional[float] = None
    breadth_pct: Optional[float] = None
    turnover_cr: Optional[float] = None
    mcap_cr: Optional[float] = None
    roe_pct: Optional[float] = None
    days_to_earnings: Optional[int] = None
    sector_rs_1m: Optional[float] = None
    sector_status: Optional[str] = None
    news_alert: Optional[str] = None
    recommended_shares: int = 0
    slot_notional_inr: float = 0.0
    est_rt_cost_inr: float = 0.0
    approved: bool = False
    portfolio_selected: bool = False
    vetoes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["vetoes"] = list(self.vetoes)
        return d


def is_financial_sector(sector: Optional[str]) -> bool:
    """True for banks, NBFCs, insurance, and financial services."""
    s = (sector or "").lower()
    return any(tok in s for tok in ("finance", "bank", "financial", "insurance"))


def _days_to_earnings(next_earnings: Any, as_of: date) -> Optional[int]:
    if next_earnings is None:
        return None
    try:
        ed = next_earnings.date() if hasattr(next_earnings, "date") else pd.Timestamp(next_earnings).date()
        return (ed - as_of).days
    except Exception:  # noqa: BLE001
        return None


def evaluate_weekly_fundamentals(
    symbol: str,
    snap: Optional[FundamentalSnapshot],
    *,
    as_of: date,
    cfg: Optional[DeliveryWatchlistConfig] = None,
) -> Dict[str, Any]:
    """Apply sector-aware weekly fundamental quality gates to one symbol."""
    cfg = cfg or DeliveryWatchlistConfig()
    if snap is None:
        return {"symbol": symbol, "passed": False, "reasons": ["missing_snapshot"]}

    fin = is_financial_sector(snap.sector)
    mcap_cr = round(float(snap.market_cap) / 1e7, 1) if snap.market_cap is not None else None
    roe_pct = round(float(snap.roe) * 100.0, 2) if snap.roe is not None else None
    eps_g = round(float(snap.eps_growth_yoy) * 100.0, 2) if snap.eps_growth_yoy is not None else None
    rev_g = round(float(snap.revenue_growth_yoy) * 100.0, 2) if snap.revenue_growth_yoy is not None else None
    de = round(float(snap.debt_to_equity), 2) if snap.debt_to_equity is not None else None
    cr = round(float(snap.current_ratio), 2) if snap.current_ratio is not None else None
    pe = round(float(snap.pe_ttm), 2) if snap.pe_ttm is not None else None
    dte_earn = _days_to_earnings(snap.next_earnings, as_of)

    reasons: List[str] = []
    if mcap_cr is None or mcap_cr < cfg.min_market_cap_cr:
        reasons.append(f"mcap<{cfg.min_market_cap_cr:.0f}Cr")
    if roe_pct is None or roe_pct < cfg.min_roe_pct:
        reasons.append(f"roe<{cfg.min_roe_pct:.0f}%_or_na")
    if cfg.require_any_growth:
        # Reject only when BOTH EPS and revenue growth are reported and non-positive
        if (eps_g is not None and eps_g <= 0.0) and (rev_g is not None and rev_g <= 0.0):
            reasons.append("shrinking_eps_and_sales")
    if not fin:
        if de is None or de > cfg.max_debt_to_equity:
            reasons.append(f"de>{cfg.max_debt_to_equity:.1f}_or_na")
        if cr is None or cr < cfg.min_current_ratio:
            reasons.append(f"cr<{cfg.min_current_ratio:.1f}_or_na")
    if dte_earn is not None and -1 <= dte_earn <= cfg.earnings_blackout_days:
        reasons.append(f"earnings_in_{dte_earn}d")

    return {
        "symbol": symbol,
        "sector": snap.sector or "Unknown",
        "is_financial": fin,
        "mcap_cr": mcap_cr,
        "roe_pct": roe_pct,
        "pe_ttm": pe,
        "eps_growth_yoy_pct": eps_g,
        "rev_growth_yoy_pct": rev_g,
        "debt_to_equity": de,
        "current_ratio": cr,
        "days_to_earnings": dte_earn,
        "passed": len(reasons) == 0,
        "reasons": reasons,
    }


def refresh_weekly_watchlist(
    *,
    cfg: Optional[DeliveryWatchlistConfig] = None,
    out_path: Optional[Path] = DEFAULT_WEEKLY_WATCHLIST,
    nse_source: Any = None,
    fundamentals_fetcher: Optional[Callable[..., Dict[str, FundamentalSnapshot]]] = None,
    today: Optional[date] = None,
) -> Dict[str, Any]:
    """Pull NIFTY 500 + live fundamentals, apply sector-aware gates, and save weekly JSON."""
    cfg = cfg or DeliveryWatchlistConfig()
    as_of = today or datetime.now(IST).date()

    src = nse_source if nse_source is not None else NseSource(index=cfg.nse_index)
    mw_rows = src.market_watch(cfg.nse_index)
    syms: List[str] = []
    seen = set()
    for r in mw_rows or []:
        sym = str(r.get("symbol") or "").replace(".NS", "").upper().strip()
        if not sym or sym.startswith("NIFTY") or sym in seen:
            continue
        seen.add(sym)
        syms.append(sym)
    syms.sort()

    if fundamentals_fetcher is not None:
        snaps = fundamentals_fetcher(syms, market="indian_equities", max_symbols=max(600, len(syms) + 50))
    else:
        snaps = fetch_fundamentals(
            syms,
            market="indian_equities",
            max_symbols=max(600, len(syms) + 50),
            nse_fallback=cfg.nse_fallback,
            nse_source=src,
        )

    evaluated: List[Dict[str, Any]] = []
    veto_summary: Dict[str, int] = {}
    for sym in syms:
        res = evaluate_weekly_fundamentals(sym, snaps.get(sym), as_of=as_of, cfg=cfg)
        evaluated.append(res)
        for reason in res["reasons"]:
            key = reason.split("_in_")[0]
            veto_summary[key] = veto_summary.get(key, 0) + 1

    passed = [r for r in evaluated if r["passed"]]
    payload: Dict[str, Any] = {
        "as_of_date": as_of.isoformat(),
        "valid_until": (as_of + timedelta(days=cfg.watchlist_ttl_days)).isoformat(),
        "nse_index": cfg.nse_index,
        "total_symbols": len(syms),
        "snapshots_fetched": len(snaps),
        "passed_count": len(passed),
        "finance_passed": sum(1 for r in passed if r["is_financial"]),
        "non_finance_passed": sum(1 for r in passed if not r["is_financial"]),
        "veto_summary": dict(sorted(veto_summary.items(), key=lambda kv: -kv[1])),
        "passed": passed,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_weekly_watchlist(
    path: Path = DEFAULT_WEEKLY_WATCHLIST,
    *,
    today: Optional[date] = None,
) -> Optional[Dict[str, Any]]:
    """Return cached weekly watchlist if present and not expired; else None."""
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        as_of = today or datetime.now(IST).date()
        valid_until = date.fromisoformat(str(payload.get("valid_until") or ""))
        if as_of > valid_until:
            return None
        if not payload.get("passed"):
            return None
        return payload
    except Exception:  # noqa: BLE001
        return None


def _trim_forming_daily_bar(
    df: pd.DataFrame,
    *,
    now_ist: datetime,
    include_live_bar: bool,
) -> pd.DataFrame:
    """Drop today's incomplete daily candle before 15:30 IST unless ``include_live_bar``."""
    if include_live_bar or df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return df
    if now_ist.hour > 15 or (now_ist.hour == 15 and now_ist.minute >= 30):
        return df
    idx_ist = df.index.tz_convert(IST) if df.index.tz is not None else df.index
    if idx_ist[-1].date() == now_ist.date() and len(df) > 1:
        return df.iloc[:-1]
    return df


def select_portfolio_picks(
    candidates: Sequence[DeliverySwingCandidate],
    *,
    max_slots: int = 8,
    max_per_sector: int = 2,
) -> List[DeliverySwingCandidate]:
    """Mark top ``max_slots`` approved picks respecting ``max_per_sector`` cap."""
    approved_sorted = sorted(
        [c for c in candidates if c.approved],
        key=lambda c: (
            -(c.rs_pct if c.rs_pct is not None else -1.0),
            0 if c.setup == "DONCHIAN_20" else 1,
            c.symbol,
        ),
    )
    selected_keys = set()
    sec_counts: Dict[str, int] = {}
    taken_syms = set()
    for c in approved_sorted:
        if len(taken_syms) >= max_slots:
            break
        if c.symbol in taken_syms:
            continue
        sec_n = sec_counts.get(c.sector, 0)
        if max_per_sector > 0 and sec_n >= max_per_sector:
            continue
        taken_syms.add(c.symbol)
        sec_counts[c.sector] = sec_n + 1
        selected_keys.add((c.symbol, c.setup))

    out: List[DeliverySwingCandidate] = []
    for c in candidates:
        is_sel = (c.symbol, c.setup) in selected_keys
        if is_sel == c.portfolio_selected:
            out.append(c)
        else:
            d = asdict(c)
            d["portfolio_selected"] = is_sel
            d["vetoes"] = tuple(c.vetoes)
            out.append(DeliverySwingCandidate(**d))
    return sorted(
        out,
        key=lambda c: (
            0 if c.portfolio_selected else (1 if c.approved else 2),
            -(c.rs_pct if c.rs_pct is not None else -1.0),
            len(c.vetoes),
            c.symbol,
        ),
    )


def scan_delivery_swing(
    cfg: AppConfig,
    symbols: Optional[Sequence[str]] = None,
    *,
    store: Optional[DataStore] = None,
    source: Optional[str] = None,
    use_cache: bool = False,
    watchlist_path: Path = DEFAULT_WEEKLY_WATCHLIST,
    refresh_weekly: bool = False,
    watchlist_cfg: Optional[DeliveryWatchlistConfig] = None,
    scan_cfg: Optional[DeliveryScanConfig] = None,
    nse_source: Any = None,
    fundamentals_fetcher: Optional[Callable[..., Dict[str, FundamentalSnapshot]]] = None,
    now_ist: Optional[datetime] = None,
    include_live_bar: bool = False,
    max_workers: int = 10,
    include_sector_rs: bool = False,
    include_news: bool = False,
    sector_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    news_http: Optional[Any] = None,
) -> Tuple[List[DeliverySwingCandidate], Dict[str, Any]]:
    """Run the validated Top-500 1W-1M daily delivery COMBO scanner.

    Returns ``(candidates, metadata)`` where ``metadata`` summarizes breadth,
    watchlist age/counts, bar basis date, and per-symbol fetch errors.
    """
    scfg = scan_cfg or DeliveryScanConfig()
    wcfg = watchlist_cfg or DeliveryWatchlistConfig()
    st = store or DataStore(cfg)
    now = now_ist or datetime.now(IST)
    today = now.date()

    # 1. Resolve symbols + fundamental metadata from weekly watchlist
    fund_meta: Dict[str, Dict[str, Any]] = {}
    wl_info: Dict[str, Any] = {}
    if symbols:
        target_syms = [str(s).replace(".NS", "").upper().strip() for s in symbols if str(s).strip()]
    else:
        wl = None if refresh_weekly else load_weekly_watchlist(watchlist_path, today=today)
        if wl is None:
            wl = refresh_weekly_watchlist(
                cfg=wcfg,
                out_path=watchlist_path,
                nse_source=nse_source,
                fundamentals_fetcher=fundamentals_fetcher,
                today=today,
            )
        wl_info = {
            "as_of_date": wl.get("as_of_date"),
            "valid_until": wl.get("valid_until"),
            "total_symbols": wl.get("total_symbols"),
            "passed_count": wl.get("passed_count"),
        }
        for row in wl.get("passed", []):
            fund_meta[row["symbol"]] = row
        target_syms = [row["symbol"] for row in wl.get("passed", [])]

    # 2. Fetch ~365 calendar days (~250 daily bars) concurrently
    start_str = (today - timedelta(days=365)).isoformat()
    bar_src = source or "yahoo_chart"
    frames: Dict[str, pd.DataFrame] = {}
    errors: Dict[str, str] = {}

    def _load_one(sym: str) -> Tuple[str, Optional[pd.DataFrame], Optional[str]]:
        try:
            df = st.ohlcv(f"{sym}.NS", "1d", start=start_str, use_cache=use_cache, source=bar_src)
            df = _trim_forming_daily_bar(df, now_ist=now, include_live_bar=include_live_bar)
            if df.empty or len(df) < 130:
                return sym, None, f"insufficient_1d_bars({len(df)})"
            return sym, df, None
        except Exception as exc:  # noqa: BLE001
            return sym, None, f"{type(exc).__name__}: {exc}"

    if max_workers > 1 and len(target_syms) > 2:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(target_syms))) as pool:
            for sym, df, err in pool.map(_load_one, target_syms):
                if err:
                    errors[sym] = err
                elif df is not None:
                    frames[sym] = df
    else:
        for sym in target_syms:
            _, df, err = _load_one(sym)
            if err:
                errors[sym] = err
            elif df is not None:
                frames[sym] = df

    if not frames:
        return [], {
            "watchlist": wl_info,
            "universe_loaded": 0,
            "breadth_pct": None,
            "breadth_ok": False,
            "as_of_date": None,
            "errors": errors,
        }

    # 3. Cross-sectional causal RS Rank (t-1 shifted) & Market Breadth (% > EMA50)
    closes = pd.DataFrame({s: df["close"] for s, df in frames.items()}).sort_index()
    mom_raw = closes.shift(scfg.rs_skip_days) / closes.shift(scfg.rs_lookback_days) - 1.0
    rs_ranks = mom_raw.rank(axis=1, pct=True) * 100.0
    ema50_all = closes.ewm(span=scfg.breadth_ema, adjust=False).mean()
    breadth_ser = (closes > ema50_all).mean(axis=1) * 100.0

    # Causal t-1 shift to match validated backtest exactly (fallback to latest if needed)
    rs_row = rs_ranks.shift(1).iloc[-1] if len(rs_ranks) >= 2 else rs_ranks.iloc[-1]
    mom_row = (mom_raw.shift(1).iloc[-1] * 100.0) if len(mom_raw) >= 2 else (mom_raw.iloc[-1] * 100.0)
    breadth_val = float(breadth_ser.shift(1).iloc[-1]) if len(breadth_ser) >= 2 else float(breadth_ser.iloc[-1])
    breadth_pct = round(breadth_val, 1) if np.isfinite(breadth_val) else None
    breadth_ok = breadth_pct is not None and breadth_pct >= scfg.breadth_min_pct

    # 4. Evaluate DONCHIAN_20 and SMC_SWEEP across every loaded symbol
    strat_don = get("donchian_breakout")({
        "donchian_period": scfg.donchian_period,
        "exit_period": scfg.donchian_exit_period,
        "atr_period": scfg.donchian_atr_period,
        "atr_stop_mult": scfg.donchian_atr_stop,
        "r_multiple": scfg.donchian_r_mult,
        "trend_ema": scfg.donchian_trend_ema,
        "require_trend_filter": True,
        "max_bars_in_trade": scfg.donchian_max_hold_days,
    })
    strat_smc = get("smc_trend")({
        "swing_length": scfg.smc_swing_length,
        "atr_period": scfg.smc_atr_period,
        "atr_stop_mult": scfg.smc_atr_stop,
        "r_multiple": scfg.smc_r_mult,
        "bias_ema": scfg.smc_bias_ema,
        "bias_mode": "ema_slope",
        "bias_adx_min": scfg.smc_bias_adx_min,
        "entry_mode": "sweep",
        "max_bars_in_trade": scfg.smc_max_hold_days,
    })

    raw_candidates: List[DeliverySwingCandidate] = []
    latest_date: Optional[str] = None
    bar_dates: Dict[str, str] = {}
    for sym, df in frames.items():
        as_of_bar = df.index[-1]
        b_str = (
            as_of_bar.tz_convert(IST).date().isoformat()
            if getattr(as_of_bar, "tzinfo", None) is not None
            else pd.Timestamp(as_of_bar).date().isoformat()
        )
        bar_dates[sym] = b_str
        if latest_date is None or b_str > latest_date:
            latest_date = b_str

    slot_cap = scfg.capital / max(scfg.max_slots, 1)

    for sym, df in frames.items():
        bar_date_str = bar_dates[sym]
        close_px = float(df["close"].iloc[-1])
        med_turnover_cr = round(float((df["close"] * df["volume"]).iloc[-20:].median()) / 1e7, 2)
        rs_val = round(float(rs_row[sym]), 1) if (sym in rs_row and pd.notna(rs_row[sym])) else None
        mom_val = round(float(mom_row[sym]), 1) if (sym in mom_row and pd.notna(mom_row[sym])) else None

        meta = fund_meta.get(sym, {})
        sector = str(meta.get("sector") or "Unknown")
        is_fin = bool(meta.get("is_financial", False))
        mcap_cr = meta.get("mcap_cr")
        roe_pct = meta.get("roe_pct")
        dte_earn = meta.get("days_to_earnings")

        for setup_name, strat, max_hold, needs_rs_br in (
            ("DONCHIAN_20", strat_don, scfg.donchian_max_hold_days, True),
            ("SMC_SWEEP", strat_smc, scfg.smc_max_hold_days, False),
        ):
            sig_df = strat.signals(df)
            last_sig = int(np.sign(float(sig_df["signal"].iloc[-1])))
            if last_sig <= 0:
                continue

            stop_px = float(sig_df["stop"].iloc[-1])
            tgt_px = float(sig_df["target"].iloc[-1])
            if not (np.isfinite(stop_px) and stop_px > 0 and stop_px < close_px):
                continue

            vetoes: List[str] = []
            if latest_date and bar_date_str < latest_date:
                vetoes.append(f"stale_daily_bar({bar_date_str}<{latest_date})")
            if med_turnover_cr < scfg.min_turnover_cr:
                vetoes.append(f"low_turnover({med_turnover_cr:.1f}Cr<{scfg.min_turnover_cr:.0f}Cr)")
            if dte_earn is not None and -1 <= int(dte_earn) <= wcfg.earnings_blackout_days:
                vetoes.append(f"earnings_in_{dte_earn}d")
            if needs_rs_br:
                if rs_val is None or rs_val < scfg.rs_min_pct:
                    vetoes.append(f"rs_below_top20({rs_val if rs_val is not None else 'na'}<{scfg.rs_min_pct:.0f})")
                if not breadth_ok:
                    vetoes.append(f"weak_breadth({breadth_pct if breadth_pct is not None else 'na'}%<{scfg.breadth_min_pct:.0f}%)")

            shares = int(slot_cap // close_px) if close_px > 0 else 0
            actual_notional = round(shares * close_px, 2)
            est_cost = round(actual_notional * (scfg.rt_cost_bps / 10_000.0), 2)
            stop_pct = round((close_px - stop_px) / close_px * 100.0, 2)
            tgt_pct = round((tgt_px - close_px) / close_px * 100.0, 2) if np.isfinite(tgt_px) else 0.0

            raw_candidates.append(DeliverySwingCandidate(
                symbol=sym,
                as_of_date=bar_date_str,
                setup=setup_name,
                sector=sector,
                is_financial=is_fin,
                close=round(close_px, 2),
                entry_ref=round(close_px, 2),
                entry_max_open=round(close_px * (1.0 + scfg.max_open_gap_pct / 100.0), 2),
                stop_price=round(stop_px, 2),
                target_price=round(tgt_px, 2) if np.isfinite(tgt_px) else round(close_px * 1.15, 2),
                stop_pct=stop_pct,
                target_pct=tgt_pct,
                max_hold_days=max_hold,
                rs_pct=rs_val,
                mom_125_5_pct=mom_val,
                breadth_pct=breadth_pct,
                turnover_cr=med_turnover_cr,
                mcap_cr=mcap_cr,
                roe_pct=roe_pct,
                days_to_earnings=dte_earn,
                recommended_shares=shares,
                slot_notional_inr=actual_notional,
                est_rt_cost_inr=est_cost,
                approved=len(vetoes) == 0,
                vetoes=tuple(vetoes),
            ))

    ranked = select_portfolio_picks(
        raw_candidates,
        max_slots=scfg.max_slots,
        max_per_sector=scfg.max_per_sector,
    )

    # Optional advisory enrichment: sector relative strength + Google News RSS catalyst check
    sec_table: List[Mapping[str, Any]] = list(sector_rows or [])
    if not sec_table and include_sector_rs:
        try:
            from .sector import compute_sector_rs  # noqa: PLC0415

            sec_table = compute_sector_rs(st, nse_source=nse_source, use_cache=use_cache)
        except Exception as exc:  # noqa: BLE001
            log.debug("delivery sector RS unavailable (%s)", exc)

    if sec_table or include_news:
        by_sec: Dict[str, Mapping[str, Any]] = {
            str(r["sector"]): r for r in sec_table if r.get("sector")
        }
        enriched: List[DeliverySwingCandidate] = []
        news_seen: Dict[str, Optional[str]] = {}
        for c in ranked:
            upd: Dict[str, Any] = {}
            if by_sec and c.approved:
                try:
                    from .sector import classify_trading_sector, sector_index_for  # noqa: PLC0415

                    canon = classify_trading_sector(c.symbol, tv_sector=c.sector)
                    info = by_sec.get(canon)
                    if info is None:
                        idx_nm = sector_index_for(canon)
                        if idx_nm:
                            info = next((r for r in sec_table if r.get("index") == idx_nm), None)
                    if info is not None:
                        upd["sector_status"] = info.get("status")
                        upd["sector_rs_1m"] = info.get("rs_vs_nifty_1m")
                except Exception:  # noqa: BLE001
                    pass
            if include_news and c.portfolio_selected:
                if c.symbol not in news_seen:
                    alert = None
                    try:
                        from ..data.news import fetch_stock_news, summarize_news_catalysts  # noqa: PLC0415

                        hl = fetch_stock_news(c.symbol, days=7, limit=5, http=news_http)
                        alert = summarize_news_catalysts(hl).alert
                    except Exception as exc:  # noqa: BLE001
                        log.debug("%s delivery news fetch failed (%s)", c.symbol, exc)
                    news_seen[c.symbol] = alert
                if news_seen[c.symbol]:
                    upd["news_alert"] = news_seen[c.symbol]
            enriched.append(replace(c, **upd) if upd else c)
        ranked = enriched

    return ranked, {
        "watchlist": wl_info,
        "universe_loaded": len(frames),
        "breadth_pct": breadth_pct,
        "breadth_min_pct": scfg.breadth_min_pct,
        "breadth_ok": breadth_ok,
        "as_of_date": latest_date,
        "live_bar": include_live_bar,
        "errors": errors,
    }
