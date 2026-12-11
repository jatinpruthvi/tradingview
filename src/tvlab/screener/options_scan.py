"""Live ORB + Option-Chain screener enforcing the 5 execution rules.

Rules codified from live NSE 5m + Option-Chain analysis
-------------------------------------------------------
1. **No late chase**: when entering after the breakout bar, require
   ``min_entry_r <= cur_r <= max_entry_r`` (default ``-0.25R .. +0.35R``).
2. **STRONG wall proximity veto**: do not buy Calls within ``1.5%`` below a
   ``STRONG`` Call Resistance strike, or Puts within ``1.5%`` above a
   ``STRONG`` Put Support strike.
3. **HTF + Index direction alignment**: option buying requires daily ``HTF_1d``
   alignment (and rejects Puts when both stock and index daily HTF are +1,
   or Calls when both are -1).
4. **Option liquidity & spread floor**: require ``volume >= 3,000``,
   ``OI >= 2,000``, and ``spread_pct <= 0.60%``.
5. **Volatility cheapness ranking**: veto ``iv_rv_ratio > 1.05`` and rank
   approved contracts by lowest ``iv_rv_ratio`` (cheapest vol vs RV20).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..backtest.option_costs import (
    ChargesConfig,
    estimate_option_rt_cost,
    minimum_viable_stop,
    premium_stop_pct_for_delta,
    resolve_lot_size,
    size_option_lots,
    vol_regime_size_multiplier,
)
from ..backtest.options_sim import (
    bs_delta,
    bs_price,
    causal_session_rv,
    rv_percentile,
    strike_for_delta,
)
from ..config import REPO_ROOT, AppConfig
from ..data.delivery import DeliveryFetch, fetch_delivery
from ..data.dhan_chain import DhanChainAdapter
from ..data.nse import IST
from ..data.option_chain import (
    ChainHttp,
    _quote_prices,
    _top_qtys,
    assess_chain_health,
    chain_record,
    contract_expiries,
    leg_iv,
    load_panel,
    ltp_features,
    pick_expiry,
)
from ..data.store import DataStore
from ..strategy import get
from ..strategy.base import trend_filter

log = logging.getLogger(__name__)

DEFAULT_INDEX_SCAN_SYMBOLS: Tuple[str, ...] = (
    "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50",
)

DEFAULT_OPTION_SCAN_SYMBOLS: Tuple[str, ...] = DEFAULT_INDEX_SCAN_SYMBOLS + (
    "HDFCBANK", "RELIANCE", "INFY", "ICICIBANK", "AXISBANK",
    "TCS", "SBIN", "HINDALCO", "TATASTEEL", "BAJFINANCE",
    "M&M", "BHARTIARTL", "LT", "KOTAKBANK", "SUNPHARMA",
)

INDEX_YF_MAP: Dict[str, str] = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
    "MIDCPNIFTY": "NIFTY_MID_SELECT.NS",
    "NIFTYNXT50": "^NSMIDCP",
    "SENSEX": "^BSESN",
}


@dataclass(frozen=True)
class OptionFilterConfig:
    """Explicit, inspectable thresholds for the live option-buying rules."""

    min_range_pct: float = 0.005
    max_entry_tod: str = "11:30"
    max_scan_tod: Optional[str] = "14:15"
    #: 0.75 is the value the `limit_entry_no_chase` variant measured. 0.50 was
    #: never measured and vetoed breakouts the study kept - see
    #: docs/SIGNAL_QUALITY_PLAN.md item 1.
    max_chase_ratio: Optional[float] = 0.75
    #: "midpoint_on_wide" is what config/presets/indian_orb_mis.yaml sets and what
    #: the `midpoint_on_wide` variant measured. A pure "midpoint" stop halves R,
    #: and every threshold in this class is expressed in R of this stop, so it is a
    #: different rule: it now lives in the variant suite instead of being a silent
    #: default. See item 1.
    stop_mode: str = "midpoint_on_wide"
    confirm_close: bool = True
    min_entry_r: float = -0.25
    max_entry_r: float = 0.35
    min_strong_wall_dist_pct: float = 1.5
    require_htf_alignment: bool = True
    min_option_volume: int = 3_000
    min_option_oi: int = 2_000
    max_spread_pct: float = 0.60
    stock_min_option_volume: Optional[int] = None
    stock_min_option_oi: Optional[int] = None
    stock_max_spread_pct: Optional[float] = None
    prefer_liquid_strike: bool = False
    max_iv_rv_ratio: float = 1.05
    min_rv20_pct: Optional[float] = 11.0
    max_rv20_pct_index: Optional[float] = 22.0
    target_delta: float = 0.60
    min_dte_index: int = 5
    min_dte_stock: int = 7
    min_dte_swing: int = 14
    premium_stop_pct: float = 0.40
    premium_target_mult: float = 2.0
    max_prev_delivery_pct: Optional[float] = None
    min_top_book_lots: float = 2.0
    min_stop_spread_mult: float = 2.0
    tick_size: float = 0.05
    max_cost_pct_of_prem: float = 3.0
    losing_time_stop_fraction: float = 0.0
    block_opposing_wall_flow: bool = False
    block_counter_index_tape: bool = False
    block_opposing_coa: bool = True
    min_sector_rs_1d: Optional[float] = 0.0
    capital: float = 100_000.0
    risk_per_trade: float = 0.02
    max_premium_pct: float = 0.15
    charges: ChargesConfig = field(default_factory=ChargesConfig)
    include_delivery: bool = True
    #: Moneyness-aware premium stop: rescale the flat premium-stop fraction by the
    #: entry delta so the stop is constant in spot-equivalent terms across OTM/ITM.
    moneyness_aware_stop: bool = False
    #: Vol-regime sizing: scale ``risk_per_trade`` by IV/RV richness before lot
    #: sizing (cheap vol -> ``vol_size_max``, rich vol -> ``vol_size_min``). Off by
    #: default. Anchors are IV/RV ratios; ``max_iv_rv_ratio`` remains the hard veto,
    #: so sizing only ever acts below that ceiling.
    vol_regime_sizing: bool = False
    vol_size_min: float = 0.5
    vol_size_max: float = 1.5
    vol_size_cheap_iv_rv: float = 0.90
    vol_size_rich_iv_rv: float = 1.05
    #: Live IV-percentile gate: veto when the current ATM IV ranks above this
    #: fraction of the trailing daily panel history (0..1). Off by default because
    #: NSE publishes no IV history - the panel has to accumulate sessions first,
    #: and a warmup shortfall leaves the gate inert rather than vetoing.
    max_iv_pctile: Optional[float] = None
    iv_pctile_window: int = 60
    iv_pctile_min_sessions: int = 5
    #: Advisory sector relative strength (1D / 1W vs NIFTY 50) + Google News RSS
    #: catalyst alerts (RESULTS / POLICY). Opt-in so offline tests never hit the network.
    include_sector_rs: bool = False
    include_news: bool = False

    def effective_liquidity_floors(self, is_index: bool) -> Tuple[int, int, float]:
        """Return ``(min_volume, min_oi, max_spread_pct)`` for index vs stock contracts."""
        if is_index:
            return self.min_option_volume, self.min_option_oi, self.max_spread_pct
        return (
            self.stock_min_option_volume if self.stock_min_option_volume is not None else self.min_option_volume,
            self.stock_min_option_oi if self.stock_min_option_oi is not None else self.min_option_oi,
            self.stock_max_spread_pct if self.stock_max_spread_pct is not None else self.max_spread_pct,
        )

    @classmethod
    def weak(cls, **overrides: Any) -> "OptionFilterConfig":
        """Opt-in relaxed live liquidity/strike preset for monthly stock options.

        Keeps all measured ORB entry/stop/HTF/IV rules untouched while calibrating
        option-chain volume, OI, spread, and 0.45-0.70 delta strike selection for
        27+ DTE monthly equity options (and early-morning 14-DTE index flows).
        """
        params: Dict[str, Any] = {
            "min_option_volume": 1_000,
            "min_option_oi": 2_000,
            "max_spread_pct": 0.80,
            "stock_min_option_volume": 750,
            "stock_min_option_oi": 750,
            "stock_max_spread_pct": 1.25,
            "prefer_liquid_strike": True,
            "block_opposing_wall_flow": True,
            "block_counter_index_tape": True,
        }
        params.update(overrides)
        return cls(**params)


@dataclass(frozen=True)
class OptionScanCandidate:
    """One evaluated option-buying candidate with full rule audit."""

    symbol: str
    as_of_ist: str
    spot: float
    or_low: float
    or_high: float
    or_pct: float
    action: str = "-"                  # "BUY CE" | "BUY PE" | "-"
    orb_time: Optional[str] = None
    breakout_level: Optional[float] = None
    underlying_stop: Optional[float] = None
    cur_r: Optional[float] = None
    stopped: bool = False
    htf_trend: int = 0
    index_htf_trend: int = 0
    index_intraday_side: int = 0
    expiry: Optional[str] = None
    dte: Optional[int] = None
    strike: Optional[float] = None
    option_type: Optional[str] = None  # "CE" | "PE"
    option_ltp: Optional[float] = None
    bid: Optional[float] = None
    ask: Optional[float] = None
    spread_pct: Optional[float] = None
    option_volume: int = 0
    option_oi: int = 0
    delta: Optional[float] = None
    strike_iv: Optional[float] = None
    atm_iv: Optional[float] = None
    rv20: Optional[float] = None
    iv_rv_ratio: Optional[float] = None
    #: Rank (0..1) of the current ATM IV within the trailing chain-panel history.
    #: ``None`` when the gate is off or the panel has not warmed up.
    iv_pctile_rank: Optional[float] = None
    sup_strike: Optional[float] = None
    sup_state: Optional[str] = None
    res_strike: Optional[float] = None
    res_state: Optional[str] = None
    coa_regime: Optional[str] = None
    oi_pcr: Optional[float] = None
    vol_pcr: Optional[float] = None
    ce_oi_chg: Optional[int] = None
    pe_oi_chg: Optional[int] = None
    net_writer_bias: Optional[int] = None
    index_net_writer_bias: Optional[int] = None
    wall_flow: Optional[str] = None
    eos: Optional[float] = None
    eor: Optional[float] = None
    strong_wall_dist_pct: Optional[float] = None
    premium_stop: Optional[float] = None
    premium_target: Optional[float] = None
    spot_entry_low: Optional[float] = None
    spot_entry_high: Optional[float] = None
    opt_entry_low: Optional[float] = None
    opt_entry_high: Optional[float] = None
    opt_entry_limit: Optional[float] = None
    opt_fill_status: Optional[str] = None   # "marketable" | "passive" | "unknown"
    entry_prem_stop: Optional[float] = None
    entry_prem_target: Optional[float] = None
    prev_delivery_pct: Optional[float] = None
    delivery_quantile: Optional[float] = None
    lot_size: Optional[int] = None
    bid_qty: int = 0
    ask_qty: int = 0
    top_book_lots: Optional[float] = None
    est_rt_cost_inr: Optional[float] = None
    cost_pct_of_prem: Optional[float] = None
    recommended_lots: Optional[int] = None
    viable_stop_points: Optional[float] = None
    losing_time_stop_ist: Optional[str] = None
    iv_source: Optional[str] = None
    feed_health: Optional[str] = None
    setup: str = "ORB"
    sector: Optional[str] = None
    sector_rs_1d: Optional[float] = None
    sector_rs_1w: Optional[float] = None
    sector_status: Optional[str] = None
    news_tag: Optional[str] = None
    news_alert: Optional[str] = None
    approved: bool = False
    vetoes: Tuple[str, ...] = field(default_factory=tuple)
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["vetoes"] = list(self.vetoes)
        return d


def _derive_wall_flow(side: int, ltp: Mapping[str, Any]) -> Optional[str]:
    """Classify advisory option-chain writer flow / short-covering for ``side``."""
    if side == 0 or not ltp:
        return None
    ce_chg = ltp.get("ce_oi_chg")
    pe_chg = ltp.get("pe_oi_chg")
    res_chg = ltp.get("res_oi_chg")
    sup_chg = ltp.get("sup_oi_chg")
    if ce_chg is None and pe_chg is None and res_chg is None and sup_chg is None:
        return None
    ce_c = int(ce_chg or 0)
    pe_c = int(pe_chg or 0)
    if side > 0:
        if res_chg is not None and int(res_chg) < 0:
            return "CALL_SHORT_COVERING" if pe_c >= 0 else "CALL_UNWINDING"
        if pe_c > 0 and pe_c > ce_c:
            return "PUT_SUPPORT_BUILD"
        if (res_chg is not None and int(res_chg) > 0) and ce_c > max(0, pe_c):
            return "CALL_WRITING_CAP"
        return "NEUTRAL"
    if sup_chg is not None and int(sup_chg) < 0:
        return "PUT_SHORT_COVERING" if ce_c >= 0 else "PUT_UNWINDING"
    if ce_c > 0 and ce_c > pe_c:
        return "CALL_RESISTANCE_BUILD"
    if (sup_chg is not None and int(sup_chg) > 0) and pe_c > max(0, ce_c):
        return "PUT_WRITING_FLOOR"
    return "NEUTRAL"


def iv_percentile_from_panel(
    panel: pd.DataFrame,
    symbol: str,
    current_iv: Optional[float],
    *,
    as_of: Optional[date] = None,
    window: int = 60,
    min_sessions: int = 5,
) -> Optional[float]:
    """Rank a live ATM IV against the chain panel's recorded daily history.

    The simulator's S1 gate ranks causal RV20 against its own trailing history;
    the live equivalent ranks today's ATM IV against previous sessions' recorded
    ``atm_iv``. The current day is excluded from the history so the rank stays
    causal even when a snapshot for today has already been written. Returns
    ``None`` during warmup or when the panel is unavailable, which callers treat
    as gate-inert rather than gate-veto.
    """
    if panel is None or panel.empty or current_iv is None:
        return None
    if not {"as_of", "symbol", "atm_iv"}.issubset(panel.columns):
        return None
    try:
        iv = float(current_iv)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(iv) or iv <= 0:
        return None

    wanted = str(symbol).replace(".NS", "").upper().strip()
    syms = (
        panel["symbol"].astype(str)
        .str.replace(".NS", "", regex=False)
        .str.upper().str.strip()
    )
    frame = panel.loc[syms == wanted, ["as_of", "atm_iv"]].copy()
    if as_of is not None:
        # ISO dates compare correctly as strings; excluding today keeps the rank
        # a function of completed sessions only.
        frame = frame[frame["as_of"].astype(str) < as_of.isoformat()]
    frame["atm_iv"] = pd.to_numeric(frame["atm_iv"], errors="coerce")
    history = (
        frame.dropna(subset=["atm_iv"])
        .groupby("as_of", as_index=False)["atm_iv"].mean()
        .sort_values("as_of")["atm_iv"]
        .tolist()
    )
    return rv_percentile(iv, history, window=window, min_periods=min_sessions)


def _round_tick(price: float, tick: float = 0.05) -> float:
    t = max(float(tick), 1e-4)
    return round(max(t, round(float(price) / t) * t), 2)


def _extract_hhmm(as_of_ist: Optional[str]) -> Optional[str]:
    """Parse ``HH:MM`` from either ``'15:02'`` or ``'2026-12-02 15:02'``."""
    s = str(as_of_ist or "").strip()
    if not s:
        return None
    token = s.split()[-1]
    parts = token.split(":")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return f"{int(parts[0]):02d}:{int(parts[1]):02d}"
    return None


def _is_after_tod(as_of_ist: Optional[str], max_tod: Optional[str]) -> bool:
    """True when ``as_of_ist`` parses to a clock time strictly later than ``max_tod``."""
    hhmm = _extract_hhmm(as_of_ist)
    cutoff = _extract_hhmm(max_tod)
    return bool(hhmm and cutoff and hhmm > cutoff)


def _compute_entry_exit_plan(
    *,
    spot: float,
    side: int,
    breakout_level: Optional[float],
    underlying_stop: Optional[float],
    cur_r: Optional[float],
    opt_ltp: Optional[float],
    bid: Optional[float],
    ask: Optional[float],
    strike: Optional[float],
    dte: Optional[int],
    vol_pct: Optional[float],
    delta: Optional[float],
    cfg: OptionFilterConfig,
) -> Dict[str, Optional[float]]:
    """Compute exact spot & option limit entry zone and limit-anchored exit prices."""
    blank: Dict[str, Optional[float]] = {
        "spot_entry_low": None, "spot_entry_high": None,
        "opt_entry_low": None, "opt_entry_high": None,
        "opt_entry_limit": None, "entry_prem_stop": None, "entry_prem_target": None,
        "opt_fill_status": None,
    }
    if side not in (1, -1) or breakout_level is None or underlying_stop is None:
        return blank
    risk = abs(float(breakout_level) - float(underlying_stop))
    if risk <= 0:
        return blank

    spot_0r = float(breakout_level)
    spot_maxr = float(breakout_level) + side * cfg.max_entry_r * risk
    spot_low = round(min(spot_0r, spot_maxr), 2)
    spot_high = round(max(spot_0r, spot_maxr), 2)

    if not opt_ltp or float(opt_ltp) <= 0:
        return {**blank, "spot_entry_low": spot_low, "spot_entry_high": spot_high}

    stop_pct = (
        premium_stop_pct_for_delta(
            float(delta or 0.0), base_pct=cfg.premium_stop_pct, ref_delta=cfg.target_delta,
        )
        if (cfg.moneyness_aware_stop and delta) else cfg.premium_stop_pct
    )

    ltp_f = float(opt_ltp)
    tick = cfg.tick_size
    t_yrs = max(int(dte or 5), 1) / 365.0
    vol_frac = (float(vol_pct) / 100.0) if (vol_pct and float(vol_pct) > 0) else 0.0

    def _opt_at_spot(target_spot: float) -> float:
        if strike and strike > 0 and vol_frac > 0 and spot > 0:
            bs_now = bs_price(spot, float(strike), t_yrs, vol_frac, side)
            bs_tgt = bs_price(target_spot, float(strike), t_yrs, vol_frac, side)
            return _round_tick(max(tick, ltp_f + (bs_tgt - bs_now)), tick)
        d_est = float(delta) if delta is not None else (0.60 * side)
        return _round_tick(max(tick, ltp_f + d_est * (target_spot - spot)), tick)

    p0 = _opt_at_spot(spot_0r)
    pmax = _opt_at_spot(spot_maxr)
    opt_low = min(p0, pmax)
    opt_high = max(p0, pmax)

    is_extended = cur_r is not None and np.isfinite(cur_r) and cur_r > cfg.max_entry_r
    if is_extended:
        entry_limit = opt_high
    elif bid and ask and float(ask) > float(bid) > 0:
        mid_plus = _round_tick(0.5 * (float(bid) + float(ask)) + tick, tick)
        entry_limit = _round_tick(min(float(ask), max(float(bid), mid_plus)), tick)
    else:
        entry_limit = _round_tick(ltp_f, tick)

    # A passive limit only fills if the market comes to it. Reporting which kind
    # of limit this is stops the plan from presenting an unfilled level as an
    # achieved entry price (docs/SIGNAL_QUALITY_PLAN.md item 8).
    if bid and ask and float(ask) > 0:
        fill_status = "marketable" if entry_limit >= float(ask) - 1e-9 else "passive"
    else:
        fill_status = "unknown"

    return {
        "spot_entry_low": spot_low,
        "spot_entry_high": spot_high,
        "opt_entry_low": opt_low,
        "opt_entry_high": opt_high,
        "opt_fill_status": fill_status,
        "opt_entry_limit": entry_limit,
        "entry_prem_stop": _round_tick(entry_limit * (1.0 - stop_pct), tick),
        "entry_prem_target": _round_tick(entry_limit * cfg.premium_target_mult, tick),
    }


def _losing_time_stop_hhmm(as_of_ist: str, fraction: float, exit_tod: str = "15:25") -> Optional[str]:
    if fraction <= 0:
        return None
    try:
        eh, em = map(int, as_of_ist.split(":")[:2])
        xh, xm = map(int, exit_tod.split(":")[:2])
    except (TypeError, ValueError):
        return None
    e_min = eh * 60 + em
    x_min = xh * 60 + xm
    if e_min >= x_min:
        return None
    cut_min = e_min + max(1, int(round((x_min - e_min) * float(fraction))))
    cut_min = min(cut_min, x_min)
    return f"{cut_min // 60:02d}:{cut_min % 60:02d}"


def _prev_delivery_stats(
    symbol: str,
    as_of_date: date,
    daily_df: pd.DataFrame,
    *,
    use_cache: bool,
    include_delivery: bool,
    fetch: Optional[DeliveryFetch] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Return strictly causal prior-session ``(delivery_pct, trailing_quantile)``."""
    if not include_delivery or symbol == "NIFTY":
        return None, None

    ser: Optional[pd.Series] = None
    if "_delivery_pct" in daily_df.columns and isinstance(daily_df.index, pd.DatetimeIndex):
        idx = daily_df.index.tz_convert(IST).tz_localize(None) if daily_df.index.tz is not None else daily_df.index
        s_raw = pd.Series(pd.to_numeric(daily_df["_delivery_pct"], errors="coerce").to_numpy(), index=idx.normalize())
        ser = s_raw.groupby(level=0).last().sort_index()
    elif not use_cache:
        try:
            deliv_df = fetch_delivery(
                symbol,
                as_of_date - timedelta(days=90),
                as_of_date - timedelta(days=1),
                fetch=fetch,
            )
            if not deliv_df.empty:
                ser = pd.to_numeric(deliv_df["delivery_pct"], errors="coerce").dropna().sort_index()
        except Exception as exc:  # noqa: BLE001
            log.debug("%s delivery fetch skipped (%s)", symbol, exc)

    if ser is None or ser.empty:
        return None, None
    prior = ser[ser.index.date < as_of_date].dropna()
    if prior.empty:
        return None, None
    last_val = float(prior.iloc[-1])
    tail = prior.iloc[-60:]
    q = round(float((tail <= last_val).mean()), 2) if len(tail) >= 5 else None
    return round(last_val, 2), q


def pick_option_contract(
    record: Dict[str, Any],
    spot: float,
    dte: int,
    rv20_frac: float,
    side: int,
    target_delta: float = 0.60,
    rate: float = 0.065,
    symbol: str = "",
    lot_map: Optional[Mapping[str, int]] = None,
    prefer_liquid: bool = False,
    min_volume: int = 0,
    min_oi: int = 0,
    max_spread_pct: float = 100.0,
    delta_band: Tuple[float, float] = (0.45, 0.70),
) -> Optional[Dict[str, Any]]:
    """Select the listed CE/PE strike closest to ``target_delta`` from a chain."""
    rows = record.get("data") or []
    if not rows or spot <= 0:
        return None

    t_yrs = max(int(dte), 1) / 365.0
    leg_key = "CE" if side > 0 else "PE"
    atm_row = min(rows, key=lambda r: abs(float(r.get("strikePrice") or 0) - spot))
    atm_k = float(atm_row.get("strikePrice") or spot)
    atm_ivs: List[float] = []
    atm_sources: List[str] = []
    for k_side, s_sign in (("CE", 1), ("PE", -1)):
        v, src = leg_iv(atm_row.get(k_side), spot=spot, strike=atm_k, dte=max(int(dte), 1), side=s_sign, rate=rate)
        if v:
            atm_ivs.append(v)
            atm_sources.append(src)
    atm_iv_pct = float(np.mean(atm_ivs)) if atm_ivs else None
    vol = (atm_iv_pct / 100.0) if atm_iv_pct else max(rv20_frac, 0.10)
    ideal_k = strike_for_delta(spot, t_yrs, vol, target_delta, side, rate=rate)

    candidates = []
    for r in rows:
        k = float(r.get("strikePrice") or 0)
        leg = r.get(leg_key) or {}
        ltp, bid_c, ask_c = _quote_prices(leg)
        oi = int(leg.get("openInterest") or 0)
        vol_t = int(leg.get("totalTradedVolume") or 0)
        if k > 0 and ltp > 0:
            spr_c = ((ask_c - bid_c) / ltp * 100.0) if (bid_c > 0 and ask_c > bid_c) else None
            d_c = abs(bs_delta(spot, k, t_yrs, vol, side, rate=rate))
            candidates.append((abs(k - ideal_k), k, leg, ltp, oi, vol_t, spr_c, d_c))
    if not candidates:
        return None

    if not prefer_liquid:
        _, strike, leg, ltp, oi, vol_t, _, _ = min(candidates, key=lambda x: x[0])
    else:
        lo_d, hi_d = delta_band
        in_band = [c for c in candidates if lo_d <= c[7] <= hi_d] or candidates

        def _liq_rank(c: Tuple[Any, ...]) -> Tuple[Any, ...]:
            _, k_c, _, _, oi_c, vol_c, spr_c, d_c = c
            ok = (
                vol_c >= min_volume
                and oi_c >= min_oi
                and (spr_c is None or spr_c <= max_spread_pct)
            )
            if ok:
                return (0, round(abs(d_c - target_delta), 3), spr_c if spr_c is not None else 99.9, -vol_c, k_c)
            return (1, spr_c if spr_c is not None else 99.9, -min(vol_c, 50_000), -min(oi_c, 50_000), abs(d_c - target_delta), k_c)

        _, strike, leg, ltp, oi, vol_t, _, _ = min(in_band, key=_liq_rank)
    iv_leg, leg_src = leg_iv(leg, spot=spot, strike=strike, dte=max(int(dte), 1), side=side, rate=rate)
    if iv_leg is None:
        iv_leg = atm_iv_pct or (rv20_frac * 100.0)
        leg_src = "exchange" if ("exchange" in atm_sources) else ("derived" if atm_iv_pct else "rv_fallback")
    elif "exchange" in atm_sources:
        leg_src = "exchange"
    delta_est = bs_delta(spot, strike, t_yrs, iv_leg / 100.0, side, rate=rate)
    _, bid, ask = _quote_prices(leg)
    bid_qty, ask_qty = _top_qtys(leg)
    spread_pct = ((ask - bid) / ltp * 100.0) if (bid > 0 and ask > bid and ltp > 0) else None
    lot_size = resolve_lot_size(symbol, record=record, leg=leg, lot_map=lot_map)
    top_lots = (
        round(min(bid_qty / lot_size, ask_qty / lot_size), 2)
        if (lot_size and lot_size > 0 and bid_qty > 0 and ask_qty > 0)
        else None
    )
    return {
        "option_type": leg_key,
        "strike": strike,
        "ltp": round(ltp, 2),
        "bid": round(bid, 2) if bid > 0 else None,
        "ask": round(ask, 2) if ask > 0 else None,
        "spread_pct": round(spread_pct, 2) if spread_pct is not None else None,
        "oi": oi,
        "volume": vol_t,
        "strike_iv": round(iv_leg, 2),
        "atm_iv": round(atm_iv_pct, 2) if atm_iv_pct is not None else None,
        "iv_source": leg_src,
        "delta": round(delta_est, 2),
        "lot_size": lot_size,
        "bid_qty": bid_qty,
        "ask_qty": ask_qty,
        "top_book_lots": top_lots,
    }


def evaluate_option_candidate(
    *,
    symbol: str,
    as_of_ist: str,
    spot: float,
    or_low: float,
    or_high: float,
    side: int,
    orb_time: Optional[str],
    breakout_level: Optional[float],
    underlying_stop: Optional[float],
    cur_r: Optional[float],
    stopped: bool,
    htf_trend: int,
    index_htf_trend: int,
    rv20_pct: float,
    expiry: Optional[str] = None,
    dte: Optional[int] = None,
    option: Optional[Dict[str, Any]] = None,
    ltp: Optional[Dict[str, Any]] = None,
    rules: Optional[OptionFilterConfig] = None,
    prev_delivery_pct: Optional[float] = None,
    delivery_quantile: Optional[float] = None,
    feed_health: Optional[str] = None,
    setup: str = "ORB",
    chain_skipped: bool = False,
    index_net_writer_bias: Optional[int] = None,
    index_intraday_side: int = 0,
    iv_pctile_rank: Optional[float] = None,
    chain_panel: Optional[pd.DataFrame] = None,
    as_of: Optional[date] = None,
    sector: Optional[str] = None,
    sector_rs_1d: Optional[float] = None,
    sector_rs_1w: Optional[float] = None,
    sector_status: Optional[str] = None,
    news_tag: Optional[str] = None,
    news_alert: Optional[str] = None,
) -> OptionScanCandidate:
    """Apply all live-execution rules to one candidate and score it."""
    cfg = rules or OptionFilterConfig()
    is_index = symbol.upper() in INDEX_YF_MAP
    rmid = 0.5 * (or_high + or_low)
    or_pct = round((or_high - or_low) / rmid * 100.0, 2) if rmid > 0 else 0.0
    action = "BUY CE" if side > 0 else ("BUY PE" if side < 0 else "-")
    vetoes: List[str] = []

    if side == 0 or orb_time is None:
        vetoes.append("no_orb_signal" if setup == "ORB" else f"no_{setup.lower()}_signal")
    elif stopped:
        vetoes.append("orb_stopped" if setup == "ORB" else f"{setup.lower()}_stopped")

    as_of_hhmm = _extract_hhmm(as_of_ist)
    if side != 0 and cfg.max_scan_tod and as_of_hhmm and _is_after_tod(as_of_hhmm, cfg.max_scan_tod):
        vetoes.append(f"late_session_cutoff({as_of_hhmm}>{cfg.max_scan_tod})")

    # Rule 5b: Causal volatility regime gate
    if side != 0 and np.isfinite(rv20_pct):
        if cfg.min_rv20_pct is not None and rv20_pct < cfg.min_rv20_pct:
            vetoes.append(f"low_rv20({rv20_pct:.1f}%<{cfg.min_rv20_pct:.1f}%)")
        if is_index and cfg.max_rv20_pct_index is not None and rv20_pct > cfg.max_rv20_pct_index:
            vetoes.append(f"high_idx_rv20({rv20_pct:.1f}%>{cfg.max_rv20_pct_index:.1f}%)")

    # Rule 1: Extension / chase guard
    if side != 0 and cur_r is not None and np.isfinite(cur_r):
        if cur_r > cfg.max_entry_r:
            vetoes.append(f"extended_entry({cur_r:+.2f}R>{cfg.max_entry_r:+.2f}R)")
        elif cur_r < cfg.min_entry_r:
            vetoes.append(f"failing_entry({cur_r:+.2f}R<{cfg.min_entry_r:+.2f}R)")

    # Rule 3: Daily HTF + Index HTF alignment
    if side != 0 and cfg.require_htf_alignment:
        if htf_trend != side:
            vetoes.append(f"htf_mismatch(htf={htf_trend:+d})")
        if index_htf_trend != 0 and index_htf_trend != side:
            vetoes.append(f"counter_index_htf(idx={index_htf_trend:+d})")

    # Rule 6: Causal yesterday delivery % range-expansion gate
    if (
        side != 0
        and cfg.max_prev_delivery_pct is not None
        and prev_delivery_pct is not None
        and np.isfinite(prev_delivery_pct)
        and prev_delivery_pct > cfg.max_prev_delivery_pct
    ):
        vetoes.append(f"high_prev_delivery({prev_delivery_pct:.1f}%>{cfg.max_prev_delivery_pct:.1f}%)")

    # Rule 2: LTP STRONG wall proximity veto (only when the wall lies ahead of spot)
    ltp = ltp or {}
    coa_reg = str(ltp.get("coa_regime") or "").upper()
    if side != 0 and cfg.block_opposing_coa:
        if (side > 0 and coa_reg == "BEARISH") or (side < 0 and coa_reg == "BULLISH"):
            vetoes.append(f"opposing_coa_regime({coa_reg})")
    if side != 0 and cfg.min_sector_rs_1d is not None and sector_rs_1d is not None:
        sec1d = float(sector_rs_1d)
        min_sec = float(cfg.min_sector_rs_1d)
        if side > 0 and sec1d < min_sec:
            vetoes.append(f"lagging_intraday_sector({sec1d:+.2f}%<{min_sec:+.1f}%)")
        elif side < 0 and sec1d > -min_sec:
            vetoes.append(f"strong_intraday_sector_for_pe({sec1d:+.2f}%>{-min_sec:+.1f}%)")
    wall_flow = _derive_wall_flow(side, ltp)
    if side != 0 and cfg.block_opposing_wall_flow:
        if side > 0 and wall_flow == "CALL_WRITING_CAP":
            vetoes.append("opposing_wall_flow(CALL_WRITING_CAP)")
        elif side < 0 and wall_flow == "PUT_WRITING_FLOOR":
            vetoes.append("opposing_wall_flow(PUT_WRITING_FLOOR)")

    if side != 0 and cfg.block_counter_index_tape and not is_index:
        if index_intraday_side != 0 and index_intraday_side != side:
            vetoes.append(f"counter_index_intraday(idx={index_intraday_side:+d})")
        if index_net_writer_bias is not None and (
            (side > 0 and index_net_writer_bias < 0) or (side < 0 and index_net_writer_bias > 0)
        ):
            vetoes.append(f"counter_index_writer_bias({index_net_writer_bias:+d})")

    sup_k = ltp.get("sup_strike")
    sup_st = ltp.get("sup_state")
    res_k = ltp.get("res_strike")
    res_st = ltp.get("res_state")
    strong_dist: Optional[float] = None
    if side > 0 and res_k and res_st == "STRONG" and spot > 0:
        strong_dist = round((float(res_k) - spot) / spot * 100.0, 2)
        if 0.0 <= strong_dist < cfg.min_strong_wall_dist_pct:
            vetoes.append(f"strong_call_wall_near({strong_dist:.2f}%<{cfg.min_strong_wall_dist_pct:.1f}%)")
    elif side < 0 and sup_k and sup_st == "STRONG" and spot > 0:
        strong_dist = round((spot - float(sup_k)) / spot * 100.0, 2)
        if 0.0 <= strong_dist < cfg.min_strong_wall_dist_pct:
            vetoes.append(f"strong_put_wall_near({strong_dist:.2f}%<{cfg.min_strong_wall_dist_pct:.1f}%)")

    # Rule 4 & 5: Option liquidity, spread, top-book depth, stop viability, cost, & IV/RV20
    opt = option or {}
    opt_ltp = opt.get("ltp")
    opt_vol = int(opt.get("volume") or 0)
    opt_oi = int(opt.get("oi") or 0)
    spread = opt.get("spread_pct")
    atm_iv = opt.get("atm_iv")
    bid = opt.get("bid")
    ask = opt.get("ask")
    lot_size = opt.get("lot_size")
    bid_qty = int(opt.get("bid_qty") or 0)
    ask_qty = int(opt.get("ask_qty") or 0)
    top_book_lots = opt.get("top_book_lots")
    if top_book_lots is None and lot_size and lot_size > 0 and bid_qty > 0 and ask_qty > 0:
        top_book_lots = round(min(bid_qty / lot_size, ask_qty / lot_size), 2)
    iv_rv = round(float(atm_iv) / rv20_pct, 2) if (atm_iv and rv20_pct > 0) else None
    eff_min_vol, eff_min_oi, eff_max_spread = cfg.effective_liquidity_floors(is_index)

    viable_stop_pts: Optional[float] = None
    est_rt_cost_inr: Optional[float] = None
    cost_pct_of_prem: Optional[float] = None
    rec_lots: Optional[int] = None
    eff_iv_pctile: Optional[float] = (
        round(float(iv_pctile_rank), 4) if iv_pctile_rank is not None else None
    )

    stop_pct = (
        premium_stop_pct_for_delta(
            float(opt.get("delta") or 0.0), base_pct=cfg.premium_stop_pct, ref_delta=cfg.target_delta,
        )
        if (cfg.moneyness_aware_stop and opt.get("delta")) else cfg.premium_stop_pct
    )

    if not option:
        if side != 0 and not (chain_skipped and vetoes):
            vetoes.append("no_option_quote")
    else:
        if opt_vol < eff_min_vol:
            vetoes.append(f"low_option_volume({opt_vol}<{eff_min_vol})")
        if opt_oi < eff_min_oi:
            vetoes.append(f"low_option_oi({opt_oi}<{eff_min_oi})")
        if spread is not None and float(spread) > eff_max_spread:
            vetoes.append(f"wide_option_spread({spread:.2f}%>{eff_max_spread:.2f}%)")
        if cfg.max_iv_rv_ratio is not None and iv_rv is not None and iv_rv > cfg.max_iv_rv_ratio:
            vetoes.append(f"iv_too_rich(iv_rv={iv_rv:.2f}>{cfg.max_iv_rv_ratio:.2f})")
        if (
            eff_iv_pctile is None
            and cfg.max_iv_pctile is not None
            and chain_panel is not None
            and atm_iv is not None
        ):
            rank = iv_percentile_from_panel(
                chain_panel,
                symbol,
                atm_iv,
                as_of=as_of,
                window=cfg.iv_pctile_window,
                min_sessions=cfg.iv_pctile_min_sessions,
            )
            if rank is not None:
                eff_iv_pctile = round(float(rank), 4)
        if (
            cfg.max_iv_pctile is not None
            and eff_iv_pctile is not None
            and eff_iv_pctile > cfg.max_iv_pctile
        ):
            vetoes.append(f"high_iv_pctile({eff_iv_pctile:.2f}>{cfg.max_iv_pctile:.2f})")

        # Rule 4b: Top-book depth floor
        if top_book_lots is not None and top_book_lots < cfg.min_top_book_lots:
            vetoes.append(f"thin_top_book({top_book_lots:.1f}<{cfg.min_top_book_lots:.1f}lots)")

        # Rule 4c: Stop must clear 2 * spread + 2 * tick noise
        spread_pts = (float(ask) - float(bid)) if (bid and ask and float(ask) > float(bid)) else 0.0
        if opt_ltp and float(opt_ltp) > 0:
            viable_stop_pts = round(max(cfg.min_stop_spread_mult * spread_pts + 2.0 * cfg.tick_size, 0.0), 2)
            hard_stop_pts = float(opt_ltp) * stop_pct
            if spread_pts > 0 and hard_stop_pts < viable_stop_pts:
                vetoes.append(f"stop_inside_spread({hard_stop_pts:.2f}<{viable_stop_pts:.2f})")

        # Rule 4d: Statutory rupee cost drag & lot sizing
        if lot_size and lot_size > 0 and opt_ltp and float(opt_ltp) > 0:
            risk_per_trade = cfg.risk_per_trade
            if cfg.vol_regime_sizing:
                # Cheap IV/RV -> size up, rich -> size down; absent IV is neutral.
                # The IV/RV veto above still caps how rich a candidate can be.
                risk_per_trade *= vol_regime_size_multiplier(
                    iv_rv,
                    cheap_at=cfg.vol_size_cheap_iv_rv,
                    rich_at=cfg.vol_size_rich_iv_rv,
                    min_mult=cfg.vol_size_min,
                    max_mult=cfg.vol_size_max,
                )
            ls_res = size_option_lots(
                equity=cfg.capital,
                entry_premium=float(opt_ltp),
                premium_stop_pct=stop_pct,
                max_premium_pct=cfg.max_premium_pct,
                risk_per_trade=risk_per_trade,
                lot_size=int(lot_size),
                spread_points=spread_pts,
                tick_size=cfg.tick_size,
                charges=cfg.charges,
            )
            rec_lots = ls_res.lots
            est_rt_cost_inr = round(ls_res.est_rt_cost_inr, 2)
            cost_pct_of_prem = round(ls_res.cost_pct_of_prem, 2)
            if ls_res.cost_pct_of_prem > cfg.max_cost_pct_of_prem:
                vetoes.append(f"excessive_cost_drag({ls_res.cost_pct_of_prem:.2f}%>{cfg.max_cost_pct_of_prem:.1f}%)")
        elif opt_ltp and float(opt_ltp) > 0:
            bd, pct = estimate_option_rt_cost(float(opt_ltp), float(opt_ltp), 1, charges=cfg.charges)
            est_rt_cost_inr = round(bd.total, 2)
            cost_pct_of_prem = None

    approved = len(vetoes) == 0
    prem_stop = round(float(opt_ltp) * (1.0 - stop_pct), 2) if opt_ltp else None
    prem_tgt = round(float(opt_ltp) * cfg.premium_target_mult, 2) if opt_ltp else None
    losing_ts = _losing_time_stop_hhmm(as_of_ist, cfg.losing_time_stop_fraction) if side != 0 else None
    plan = _compute_entry_exit_plan(
        spot=spot,
        side=side,
        breakout_level=breakout_level,
        underlying_stop=underlying_stop,
        cur_r=cur_r,
        opt_ltp=opt_ltp,
        bid=bid,
        ask=ask,
        strike=opt.get("strike"),
        dte=dte,
        vol_pct=opt.get("strike_iv") or atm_iv or rv20_pct,
        delta=opt.get("delta"),
        cfg=cfg,
    )

    # Score approved setups higher, ranking by deepest IV/RV discount + entry discipline
    if approved and iv_rv is not None:
        r_pen = abs(float(cur_r or 0.0))
        score = round(max(0.0, 2.0 - iv_rv) * 100.0 - r_pen * 10.0 + np.log1p(opt_vol), 3)
    elif approved:
        score = round(50.0 + np.log1p(opt_vol), 3)
    else:
        score = round(-float(len(vetoes)), 3)

    return OptionScanCandidate(
        symbol=symbol,
        as_of_ist=as_of_ist,
        spot=round(spot, 2),
        or_low=round(or_low, 2),
        or_high=round(or_high, 2),
        or_pct=or_pct,
        action=action,
        orb_time=orb_time,
        breakout_level=round(breakout_level, 2) if breakout_level is not None else None,
        underlying_stop=round(underlying_stop, 2) if underlying_stop is not None else None,
        cur_r=round(cur_r, 2) if cur_r is not None else None,
        stopped=stopped,
        htf_trend=htf_trend,
        index_htf_trend=index_htf_trend,
        index_intraday_side=index_intraday_side,
        expiry=expiry,
        dte=dte,
        strike=opt.get("strike"),
        option_type=opt.get("option_type"),
        option_ltp=opt_ltp,
        bid=bid,
        ask=ask,
        spread_pct=spread,
        option_volume=opt_vol,
        option_oi=opt_oi,
        delta=opt.get("delta"),
        strike_iv=opt.get("strike_iv"),
        atm_iv=atm_iv,
        rv20=round(rv20_pct, 2),
        iv_rv_ratio=iv_rv,
        iv_pctile_rank=eff_iv_pctile,
        sup_strike=sup_k,
        sup_state=sup_st,
        res_strike=res_k,
        res_state=res_st,
        coa_regime=ltp.get("coa_regime"),
        oi_pcr=ltp.get("oi_pcr"),
        vol_pcr=ltp.get("vol_pcr"),
        ce_oi_chg=ltp.get("ce_oi_chg"),
        pe_oi_chg=ltp.get("pe_oi_chg"),
        net_writer_bias=ltp.get("net_writer_bias"),
        index_net_writer_bias=index_net_writer_bias,
        wall_flow=wall_flow,
        eos=ltp.get("eos"),
        eor=ltp.get("eor"),
        strong_wall_dist_pct=strong_dist,
        premium_stop=prem_stop,
        premium_target=prem_tgt,
        spot_entry_low=plan["spot_entry_low"],
        spot_entry_high=plan["spot_entry_high"],
        opt_entry_low=plan["opt_entry_low"],
        opt_entry_high=plan["opt_entry_high"],
        opt_entry_limit=plan["opt_entry_limit"],
        opt_fill_status=plan["opt_fill_status"],
        entry_prem_stop=plan["entry_prem_stop"],
        entry_prem_target=plan["entry_prem_target"],
        prev_delivery_pct=prev_delivery_pct,
        delivery_quantile=delivery_quantile,
        lot_size=lot_size,
        bid_qty=bid_qty,
        ask_qty=ask_qty,
        top_book_lots=top_book_lots,
        est_rt_cost_inr=est_rt_cost_inr,
        cost_pct_of_prem=cost_pct_of_prem,
        recommended_lots=rec_lots,
        viable_stop_points=viable_stop_pts,
        losing_time_stop_ist=losing_ts,
        iv_source=opt.get("iv_source"),
        feed_health=feed_health,
        setup=setup,
        sector=sector,
        sector_rs_1d=sector_rs_1d,
        sector_rs_1w=sector_rs_1w,
        sector_status=sector_status,
        news_tag=news_tag,
        news_alert=news_alert,
        approved=approved,
        vetoes=tuple(vetoes),
        score=score,
    )


def rank_option_candidates(candidates: Sequence[OptionScanCandidate]) -> List[OptionScanCandidate]:
    """Sort approved picks first by lowest ``iv_rv_ratio`` and highest liquidity."""
    return sorted(
        candidates,
        key=lambda c: (
            0 if c.approved else 1,
            c.iv_rv_ratio if c.iv_rv_ratio is not None else 9.99,
            abs(c.cur_r) if c.cur_r is not None else 9.99,
            -c.option_volume,
            c.symbol,
        ),
    )


def _fetch_chain_with_fallback(
    sym: str,
    *,
    as_of_date: date,
    min_dte: int,
    http: ChainHttp,
    dhan_client: Optional[DhanChainAdapter],
    chain_source: str,
) -> Tuple[Optional[str], Optional[int], Optional[Dict[str, Any]]]:
    """Fetch option-chain expiry & record from NSE or Dhan with ``auto`` fallback."""
    src_mode = chain_source.lower().strip()
    if src_mode in ("nse", "auto"):
        try:
            exps = contract_expiries(http, sym)
            expiry, dte = pick_expiry(exps, today=as_of_date, min_dte=min_dte)
            if expiry:
                rec = None
                for attempt in range(2):
                    try:
                        rec = chain_record(http, sym, expiry)
                        break
                    except Exception:
                        if attempt == 0:
                            import time
                            time.sleep(0.35)
                if rec:
                    return expiry, dte, rec
        except Exception as exc:  # noqa: BLE001
            log.debug("%s NSE chain failed (%s)", sym, exc)
            if src_mode == "nse":
                return None, None, None

    if src_mode in ("dhan", "auto") and dhan_client is not None and dhan_client.configured:
        try:
            exps = dhan_client.expiries_for_symbol(sym)
            expiry, dte = pick_expiry(exps, today=as_of_date, min_dte=min_dte)
            if expiry:
                rec = dhan_client.chain_record_for_symbol(sym, expiry)
                return expiry, dte, rec
        except Exception as exc:  # noqa: BLE001
            log.debug("%s Dhan chain failed (%s)", sym, exc)

    return None, None, None


def _extract_today_signal(
    sig_df: pd.DataFrame,
    dft: pd.DataFrame,
    today_mask: np.ndarray,
    idx_ist: pd.DatetimeIndex,
    last: float,
    rlo: float,
    rhi: float,
    setup_name: str,
) -> Tuple[int, Optional[str], Optional[float], Optional[float], Optional[float], bool]:
    """Extract today's signal side, entry time, trigger/stop levels, current R, and stop status."""
    t_sig = sig_df[today_mask]
    nz = np.flatnonzero(t_sig["signal"].to_numpy() != 0)
    if len(nz) == 0:
        return 0, None, None, None, None, False
    k = int(nz[0])
    side = int(np.sign(t_sig["signal"].iloc[k]))
    sig_time = idx_ist[today_mask][k].strftime("%H:%M")
    brk_lvl = (rhi if side > 0 else rlo) if setup_name == "ORB" else float(dft["close"].iloc[k])
    und_stop = float(t_sig["stop"].iloc[k])
    post = dft.iloc[k + 1 :]
    stopped = False
    if not post.empty and np.isfinite(und_stop):
        stopped = bool((post["low"] <= und_stop).any()) if side > 0 else bool((post["high"] >= und_stop).any())
    risk = abs(brk_lvl - und_stop) if np.isfinite(und_stop) else 0.0
    cur_r = None
    if risk > 0:
        cur_r = ((last - brk_lvl) / risk) if side > 0 else ((brk_lvl - last) / risk)
    return side, sig_time, brk_lvl, und_stop, cur_r, stopped


def select_active_fo_symbols(
    cfg: AppConfig,
    top_n: int = 40,
    *,
    store: Optional[DataStore] = None,
    nse_source: Any = None,
    indices: Sequence[str] = ("NIFTY",),
) -> List[str]:
    """Select ``indices`` plus top ``top_n`` liquid NSE F&O stocks by traded value.

    Uses a single ``market_watch('SECURITIES IN F&O')`` call and gracefully
    falls back to :data:`DEFAULT_OPTION_SCAN_SYMBOLS` if offline or blocked.
    """
    if top_n <= 0:
        return list(DEFAULT_OPTION_SCAN_SYMBOLS)
    try:
        src = nse_source
        if src is None:
            st = store or DataStore(cfg)
            src = st.source("nse")
        rows = src.market_watch("SECURITIES IN F&O")
        ranked = sorted(
            [
                r for r in (rows or [])
                if r.get("symbol") and str(r.get("series") or "EQ").upper() in ("EQ", "")
            ],
            key=lambda r: float(r.get("totalTradedValue") or 0.0),
            reverse=True,
        )
        out: List[str] = [str(x).replace(".NS", "").upper().strip() for x in indices if str(x).strip()]
        seen = set(out)
        n_idx = len(out)
        for r in ranked:
            s = str(r["symbol"]).replace(".NS", "").upper().strip()
            if not s or s in seen:
                continue
            seen.add(s)
            out.append(s)
            if len(out) >= n_idx + int(top_n):
                break
        if len(out) > n_idx:
            return out
    except Exception as exc:  # noqa: BLE001
        log.debug("active F&O list fallback (%s); using default symbols", exc)
    return list(DEFAULT_OPTION_SCAN_SYMBOLS)


def _should_fetch_chain(
    *,
    side: int,
    stopped: bool,
    htf_trend: int,
    index_htf_trend: int,
    rv20_pct: float,
    cur_r: Optional[float],
    is_idx: bool,
    rules: OptionFilterConfig,
) -> bool:
    """True only when spot/trend/RV pass so Stage-2 skips dead NSE chain calls."""
    if side == 0 or stopped:
        return False
    if rules.require_htf_alignment:
        if htf_trend != side:
            return False
        if index_htf_trend != 0 and index_htf_trend != side:
            return False
    if np.isfinite(rv20_pct):
        if rules.min_rv20_pct is not None and rv20_pct < rules.min_rv20_pct:
            return False
        if is_idx and rules.max_rv20_pct_index is not None and rv20_pct > rules.max_rv20_pct_index:
            return False
    if cur_r is not None and np.isfinite(cur_r):
        if cur_r < rules.min_entry_r:
            return False
        if cur_r > max(rules.max_entry_r + 1.0, 1.5):
            return False
    return True


def _stage1_scan_symbol(
    sym: str,
    *,
    store: DataStore,
    strat_orb: Any,
    strat_don: Any,
    engine: str,
    source: Optional[str],
    use_cache: bool,
    rules: OptionFilterConfig,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Stage 1: load 5m/1d bars and evaluate spot ORB/Donchian/HTF/RV without option-chain I/O."""
    is_idx = sym in INDEX_YF_MAP
    yf_sym = INDEX_YF_MAP.get(sym, f"{sym}.NS")
    bar_src = source or ("yahoo_chart" if is_idx else "nse")
    min_dte = rules.min_dte_index if is_idx else rules.min_dte_stock
    try:
        df5 = store.ohlcv(yf_sym, "5m", use_cache=use_cache, source=bar_src)
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"
    try:
        df1d: Optional[pd.DataFrame] = store.ohlcv(yf_sym, "1d", use_cache=use_cache, source=bar_src)
    except Exception as exc:  # noqa: BLE001
        # Some Yahoo index tickers (e.g. MIDCPNIFTY / NIFTY_MID_SELECT.NS) serve
        # 5m bars cleanly while 1d returns only 1 row; fall back to neutral HTF
        # instead of dropping the index from Stage 1.
        log.debug("%s 1d bars unavailable (%s); continuing without daily HTF", sym, exc)
        df1d = None

    idx_ist = df5.index.tz_convert(IST) if df5.index.tz is not None else df5.index
    latest_day = idx_ist.normalize().max()
    today_mask = idx_ist.normalize() == latest_day
    dft = df5[today_mask]
    if len(dft) < 4:
        return None, (
            f"session has {len(dft)} bar(s): the opening range needs 4 "
            f"(3 range bars + 1 to break them) - scan again after 09:30 IST"
        )

    rhi = float(dft["high"].iloc[:3].max())
    rlo = float(dft["low"].iloc[:3].min())
    last = float(dft["close"].iloc[-1])
    as_of_ist = idx_ist[today_mask][-1].strftime("%H:%M")

    rv_arr = causal_session_rv(df5, window_sessions=20)
    rv20_pct = float(rv_arr[-1] * 100.0)
    htf = int(trend_filter(df5, df1d, 50, 14, 18.0, mode="ema_slope", slope_lookback=5).iloc[-1])

    setups: List[Tuple[str, int, int, Optional[str], Optional[float], Optional[float], Optional[float], bool]] = []
    specs: List[Tuple[str, pd.DataFrame, int]] = []
    if engine in ("orb", "both"):
        specs.append(("ORB", strat_orb.signals(df5, df1d), min_dte))
    if strat_don is not None and (engine == "donchian" or is_idx):
        specs.append(("DONCHIAN", strat_don.signals(df5, df1d), max(min_dte, rules.min_dte_swing)))

    for setup_name, sig_df, setup_dte in specs:
        side, orb_time, brk_lvl, und_stop, cur_r, stopped = _extract_today_signal(
            sig_df, dft, today_mask, idx_ist, last, rlo, rhi, setup_name,
        )
        if engine == "both" and setup_name == "DONCHIAN" and side == 0:
            continue
        setups.append((setup_name, setup_dte, side, orb_time, brk_lvl, und_stop, cur_r, stopped))

    return {
        "symbol": sym,
        "is_idx": is_idx,
        "df1d": df1d,
        "rlo": rlo,
        "rhi": rhi,
        "last": last,
        "as_of_ist": as_of_ist,
        "rv20_pct": rv20_pct,
        "htf": htf,
        "setups": setups,
    }, None


def scan_live_options(
    cfg: AppConfig,
    symbols: Optional[Sequence[str]] = None,
    *,
    store: Optional[DataStore] = None,
    http: Optional[ChainHttp] = None,
    rules: Optional[OptionFilterConfig] = None,
    source: Optional[str] = None,
    today: Optional[date] = None,
    use_cache: bool = False,
    chain_source: str = "auto",
    dhan_client: Optional[DhanChainAdapter] = None,
    lot_map: Optional[Mapping[str, int]] = None,
    delivery_fetch: Optional[DeliveryFetch] = None,
    signal_engine: str = "orb",
    top_fo: int = 0,
    nse_source: Any = None,
    max_workers: int = 6,
    index_net_writer_bias: Optional[int] = None,
    index_intraday_side: Optional[int] = None,
    chain_panel: Optional[pd.DataFrame] = None,
    sector_context: Optional[Mapping[str, Mapping[str, Any]]] = None,
    news_http: Optional[Any] = None,
) -> Tuple[List[OptionScanCandidate], Dict[str, str]]:
    """Run the 2-stage ORB/Donchian + Option-Chain screener across NSE/index symbols."""
    rules = rules or OptionFilterConfig()
    store = store or DataStore(cfg)
    http = http or ChainHttp()
    dhan = dhan_client if dhan_client is not None else (
        DhanChainAdapter() if chain_source.lower() in ("dhan", "auto") else None
    )
    as_of_date = today or datetime.now(IST).date()
    engine = signal_engine.lower().strip()
    if rules.max_iv_pctile is not None and chain_panel is None:
        try:
            chain_panel = load_panel(REPO_ROOT / "data" / "option_chain" / "chain_features.parquet")
        except Exception as exc:  # noqa: BLE001
            log.debug("chain panel unavailable for IV percentile (%s); gate stays inert", exc)
            chain_panel = None

    if symbols:
        raw_syms = [str(s).replace(".NS", "").upper() for s in symbols]
    elif top_fo > 0 and not use_cache:
        raw_syms = select_active_fo_symbols(
            cfg, top_n=top_fo, store=store, nse_source=nse_source,
            indices=DEFAULT_INDEX_SCAN_SYMBOLS,
        )
    else:
        raw_syms = list(DEFAULT_OPTION_SCAN_SYMBOLS)

    strat_params: Dict[str, Any] = {
        "session_tz": "Asia/Kolkata",
        "exit_tod": "15:25",
        "min_range_pct": rules.min_range_pct,
        "max_entry_tod": rules.max_entry_tod,
        "stop_mode": rules.stop_mode,
        "confirm_close": rules.confirm_close,
        "allow_short": True,
    }
    if rules.max_chase_ratio is not None:
        strat_params["max_chase_ratio"] = rules.max_chase_ratio
    strat_orb = get("orb")(strat_params)
    strat_don = get("donchian_breakout")() if engine in ("donchian", "both") else None

    # Index daily HTF + intraday OR tape context (^NSEI)
    idx_htf = 0
    idx_intraday_side = int(index_intraday_side) if index_intraday_side is not None else 0
    try:
        idx_src = source or "yahoo_chart"
        idx_5m = store.ohlcv("^NSEI", "5m", use_cache=use_cache, source=idx_src)
        idx_1d = store.ohlcv("^NSEI", "1d", use_cache=use_cache, source=idx_src)
        idx_htf = int(trend_filter(idx_5m, idx_1d, 50, 14, 18.0, mode="ema_slope", slope_lookback=5).iloc[-1])
        if index_intraday_side is None and not idx_5m.empty:
            i_ist = idx_5m.index.tz_convert(IST) if idx_5m.index.tz is not None else idx_5m.index
            i_day = i_ist.normalize().max()
            i_today = idx_5m[i_ist.normalize() == i_day]
            if len(i_today) >= 4:
                i_rhi = float(i_today["high"].iloc[:3].max())
                i_rlo = float(i_today["low"].iloc[:3].min())
                i_last = float(i_today["close"].iloc[-1])
                idx_intraday_side = 1 if i_last > i_rhi else (-1 if i_last < i_rlo else 0)
    except Exception as exc:  # noqa: BLE001
        log.debug("index HTF fetch failed (%s); continuing with neutral index bias", exc)

    # Stage 1: fetch OHLCV bars and evaluate spot signals (concurrently when >2 names)
    stage1: Dict[str, Dict[str, Any]] = {}
    errors: Dict[str, str] = {}

    def _run_one(s: str) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
        res, err = _stage1_scan_symbol(
            s, store=store, strat_orb=strat_orb, strat_don=strat_don,
            engine=engine, source=source, use_cache=use_cache, rules=rules,
        )
        return s, res, err

    if max_workers > 1 and len(raw_syms) > 2:
        with ThreadPoolExecutor(max_workers=min(int(max_workers), len(raw_syms))) as pool:
            for s, res, err in pool.map(_run_one, raw_syms):
                if err:
                    errors[s] = err
                elif res is not None:
                    stage1[s] = res
    else:
        for s in raw_syms:
            _, res, err = _run_one(s)
            if err:
                errors[s] = err
            elif res is not None:
                stage1[s] = res

    # Optional sector relative strength context (one Nifty 500 CSV + sector index bars)
    sec_ctx: Mapping[str, Mapping[str, Any]] = sector_context or {}
    if not sec_ctx and rules.include_sector_rs:
        try:
            from .sector import build_symbol_sector_context  # noqa: PLC0415

            nse_src = nse_source
            if nse_src is None:
                try:
                    nse_src = store.source("nse")
                except Exception:  # noqa: BLE001
                    nse_src = None
            sec_ctx, _ = build_symbol_sector_context(
                raw_syms, store, nse_source=nse_src, use_cache=use_cache,
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("sector RS context unavailable (%s)", exc)

    # Stage 2: politely fetch delivery + option chains ONLY for Stage-1 survivors
    candidates: List[OptionScanCandidate] = []
    news_cache: Dict[str, Tuple[Optional[str], Optional[str]]] = {}
    idx_writer_bias = index_net_writer_bias
    idx_bias_checked = idx_writer_bias is not None
    for sym in raw_syms:
        st = stage1.get(sym)
        if st is None:
            continue
        is_idx = st["is_idx"]
        sec_info = sec_ctx.get(sym) or sec_ctx.get(sym.upper()) or {}
        prev_deliv: Optional[float] = None
        deliv_q: Optional[float] = None
        deliv_fetched = False
        chain_cache: Dict[int, Tuple[Optional[str], Optional[int], Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[str]]] = {}

        for setup_name, setup_dte, side, orb_time, brk_lvl, und_stop, cur_r, stopped in st["setups"]:
            want_chain = _should_fetch_chain(
                side=side, stopped=stopped, htf_trend=st["htf"],
                index_htf_trend=idx_htf, rv20_pct=st["rv20_pct"],
                cur_r=cur_r, is_idx=is_idx, rules=rules,
            )
            expiry: Optional[str] = None
            dte: Optional[int] = None
            rec: Optional[Dict[str, Any]] = None
            ltp_ctx: Optional[Dict[str, Any]] = None
            feed_state: Optional[str] = None

            if want_chain:
                if not deliv_fetched:
                    prev_deliv, deliv_q = _prev_delivery_stats(
                        sym, as_of_date, st["df1d"],
                        use_cache=use_cache,
                        include_delivery=rules.include_delivery and not is_idx,
                        fetch=delivery_fetch,
                    )
                    deliv_fetched = True
                if setup_dte not in chain_cache:
                    ex_p, dt_p, rec_p = _fetch_chain_with_fallback(
                        sym, as_of_date=as_of_date, min_dte=setup_dte,
                        http=http, dhan_client=dhan, chain_source=chain_source,
                    )
                    ltp_p = ltp_features(rec_p) if rec_p else None
                    fh_p = assess_chain_health(rec_p).state.value if rec_p else None
                    chain_cache[setup_dte] = (ex_p, dt_p, rec_p, ltp_p, fh_p)
                expiry, dte, rec, ltp_ctx, feed_state = chain_cache[setup_dte]
                if sym == "NIFTY" and ltp_ctx and ltp_ctx.get("net_writer_bias") is not None:
                    idx_writer_bias = int(ltp_ctx["net_writer_bias"])
                    idx_bias_checked = True
                elif not idx_bias_checked:
                    idx_bias_checked = True
                    try:
                        _, _, n_rec = _fetch_chain_with_fallback(
                            "NIFTY", as_of_date=as_of_date, min_dte=0,
                            http=http, dhan_client=dhan, chain_source=chain_source,
                        )
                        n_ltp = ltp_features(n_rec) if n_rec else None
                        if n_ltp and n_ltp.get("net_writer_bias") is not None:
                            idx_writer_bias = int(n_ltp["net_writer_bias"])
                    except Exception:  # noqa: BLE001
                        pass

            eff_vol, eff_oi, eff_spr = rules.effective_liquidity_floors(is_idx)
            opt_pick = (
                pick_option_contract(
                    rec, st["last"], dte or setup_dte, st["rv20_pct"] / 100.0,
                    side, target_delta=rules.target_delta,
                    symbol=sym, lot_map=lot_map,
                    prefer_liquid=rules.prefer_liquid_strike,
                    min_volume=eff_vol, min_oi=eff_oi, max_spread_pct=eff_spr,
                )
                if (rec and side != 0) else None
            )

            cand = evaluate_option_candidate(
                symbol=sym,
                as_of_ist=st["as_of_ist"],
                spot=st["last"],
                or_low=st["rlo"],
                or_high=st["rhi"],
                side=side,
                orb_time=orb_time,
                breakout_level=brk_lvl,
                underlying_stop=und_stop,
                cur_r=cur_r,
                stopped=stopped,
                htf_trend=st["htf"],
                index_htf_trend=idx_htf,
                rv20_pct=st["rv20_pct"],
                expiry=expiry,
                dte=dte,
                option=opt_pick,
                ltp=ltp_ctx,
                rules=rules,
                prev_delivery_pct=prev_deliv,
                delivery_quantile=deliv_q,
                feed_health=feed_state,
                setup=setup_name,
                chain_skipped=not want_chain,
                index_net_writer_bias=idx_writer_bias,
                index_intraday_side=idx_intraday_side,
                chain_panel=chain_panel,
                as_of=as_of_date,
                sector=sec_info.get("sector"),
                sector_rs_1d=sec_info.get("sector_rs_1d"),
                sector_rs_1w=sec_info.get("sector_rs_1w"),
                sector_status=sec_info.get("sector_status"),
            )
            if rules.include_news and not is_idx and (
                cand.approved
                or (cand.option_ltp is not None and cand.wall_flow in ("CALL_SHORT_COVERING", "PUT_SHORT_COVERING"))
            ):
                if sym not in news_cache:
                    n_tag, n_alert = None, None
                    try:
                        from ..data.news import fetch_stock_news, summarize_news_catalysts  # noqa: PLC0415

                        hl = fetch_stock_news(sym, days=7, limit=5, http=news_http)
                        summ = summarize_news_catalysts(hl)
                        n_tag, n_alert = summ.top_tag, summ.alert
                    except Exception as exc:  # noqa: BLE001
                        log.debug("%s news fetch failed (%s)", sym, exc)
                    news_cache[sym] = (n_tag, n_alert)
                n_tag, n_alert = news_cache[sym]
                if n_tag or n_alert:
                    cand = replace(cand, news_tag=n_tag, news_alert=n_alert)
            candidates.append(cand)

    return rank_option_candidates(candidates), errors
