"""Causal Black-Scholes option-buying simulator for underlying bar signals.

Why this exists
---------------
``Backtester`` simulates linear Delta=1 spot/futures P&L. An option buyer
faces non-linear Gamma, continuous Theta decay, implied-volatility markups
above realised volatility (IV > RV), and much wider percentage spreads on
option premium. Without modelling those four forces, backtesting an ORB signal
on spot bars tells you nothing about whether buying Calls/Puts makes money.

This module replays any causal strategy's signal frame (such as ``orb`` with
``min_range_pct`` and ``max_entry_tod``) into synthetic ATM / ITM / OTM Calls
and Puts priced off strictly causal trailing realised volatility (plus an
explicit ``iv_rv_markup``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..config import AppConfig
from ..data.base import bars_per_year
from ..data.store import DataStore
from ..indicators.technical import atr
from ..pipeline import build_strategy
from .metrics import full_report
from .option_costs import (
    ChargesConfig,
    CostCalculator,
    premium_stop_pct_for_delta,
    resolve_lot_size,
    vol_regime_size_multiplier,
)


# ------------------------------------------------------------ Black-Scholes
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x * _INV_SQRT_2))


def norm_inv_cdf(p: float) -> float:
    """Acklam's rational approximation to the standard normal quantile (~1e-9 accuracy)."""
    if p <= 0.0:
        return -10.0
    if p >= 1.0:
        return 10.0
    a = (
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e00, 3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def bs_price(spot: float, strike: float, t_years: float, vol: float,
             side: int, rate: float = 0.065) -> float:
    """Black-Scholes European option price (side=+1 Call, side=-1 Put)."""
    if spot <= 0 or strike <= 0:
        return 0.0
    intrinsic = max(0.0, side * (spot - strike))
    if t_years <= 1e-7 or vol <= 1e-6:
        return intrinsic
    sqrt_t = math.sqrt(t_years)
    v_sqrt_t = vol * sqrt_t
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * t_years) / v_sqrt_t
    d2 = d1 - v_sqrt_t
    disc = math.exp(-rate * t_years)
    if side > 0:
        px = spot * norm_cdf(d1) - strike * disc * norm_cdf(d2)
    else:
        px = strike * disc * norm_cdf(-d2) - spot * norm_cdf(-d1)
    return max(px, intrinsic * 0.999)


def bs_delta(spot: float, strike: float, t_years: float, vol: float,
             side: int, rate: float = 0.065) -> float:
    """Option delta (+0..+1 for Call, -1..0 for Put)."""
    if t_years <= 1e-7 or vol <= 1e-6 or spot <= 0 or strike <= 0:
        if side > 0:
            return 1.0 if spot > strike else 0.0
        return -1.0 if spot < strike else 0.0
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * t_years) / (vol * sqrt_t)
    nd1 = norm_cdf(d1)
    return nd1 if side > 0 else (nd1 - 1.0)


def bs_greeks(spot: float, strike: float, t_years: float, vol: float,
              side: int, rate: float = 0.065) -> Dict[str, float]:
    """Black-Scholes price and Greeks (theta per year, vega per 1.00 vol)."""
    px = bs_price(spot, strike, t_years, vol, side, rate)
    delta = bs_delta(spot, strike, t_years, vol, side, rate)
    if t_years <= 1e-7 or vol <= 1e-6 or spot <= 0 or strike <= 0:
        return {"price": px, "delta": delta, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
    sqrt_t = math.sqrt(t_years)
    v_sqrt_t = vol * sqrt_t
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * t_years) / v_sqrt_t
    d2 = d1 - v_sqrt_t
    pdf_d1 = _INV_SQRT_2PI * math.exp(-0.5 * d1 * d1)
    disc = math.exp(-rate * t_years)
    gamma = pdf_d1 / (spot * v_sqrt_t)
    vega = spot * pdf_d1 * sqrt_t
    if side > 0:
        theta = -(spot * pdf_d1 * vol) / (2.0 * sqrt_t) - rate * strike * disc * norm_cdf(d2)
    else:
        theta = -(spot * pdf_d1 * vol) / (2.0 * sqrt_t) + rate * strike * disc * norm_cdf(-d2)
    return {"price": px, "delta": delta, "gamma": gamma, "theta": theta, "vega": vega}


def _position_px(
    spot: float,
    long_strike: float,
    short_strike: Optional[float],
    t_years: float,
    vol: float,
    side: int,
    rate: float = 0.065,
) -> tuple[float, float, float]:
    """Net fair value and leg values ``(net, long_leg, short_leg)``."""
    long_px = bs_price(spot, long_strike, t_years, vol, side, rate)
    if short_strike is None:
        return long_px, long_px, 0.0
    short_px = bs_price(spot, short_strike, t_years, vol, side, rate)
    return max(0.0, long_px - short_px), long_px, short_px


def _position_greeks(
    spot: float,
    long_strike: float,
    short_strike: Optional[float],
    t_years: float,
    vol: float,
    side: int,
    rate: float = 0.065,
) -> Dict[str, float]:
    """Net Black-Scholes Greeks for a single option or vertical debit spread."""
    lg = bs_greeks(spot, long_strike, t_years, vol, side, rate)
    if short_strike is None:
        return lg
    sg = bs_greeks(spot, short_strike, t_years, vol, side, rate)
    return {k: lg[k] - sg[k] for k in ("price", "delta", "gamma", "theta", "vega")}


def strike_for_delta(spot: float, t_years: float, vol: float,
                     target_abs_delta: float, side: int,
                     rate: float = 0.065) -> float:
    """Solve Black-Scholes strike corresponding to ``target_abs_delta``."""
    delta = min(max(float(target_abs_delta), 0.05), 0.95)
    if t_years <= 1e-7 or vol <= 1e-6:
        return float(spot)
    d1 = norm_inv_cdf(delta) if side > 0 else norm_inv_cdf(1.0 - delta)
    sqrt_t = math.sqrt(t_years)
    exponent = (rate + 0.5 * vol * vol) * t_years - d1 * vol * sqrt_t
    return float(spot * math.exp(exponent))


def select_dte(spot: float, stop_dist: float, rv20_frac: float,
               safety: float = 1.5, min_dte: float = 3.0,
               max_dte: float = 21.0) -> float:
    """Resolve the option's DTE from the trade's own stop distance and vol.

    Expected move over ``d`` days of an option whose vol is ``rv20_frac`` is
    ``spot * rv * sqrt(d / 252)``. A long option bought with too little DTE pays
    theta before the move arrives (and can expire worthless inside the noise);
    bought with too much DTE bleeds theta without the delta ever repaying the cost.
    Solving ``expected_move >= safety * stop_dist`` gives the DTE the trade
    actually needs, clamped to a floor (cheap, fast probes) and a ceiling (avoid
    illiquid far-dated tickets).

    This is the joint DTE/strike decision made principled rather than from a
    hand-picked grid: the strike follows from delta and DTE together
    (:func:`strike_for_delta`), so resolving one without the other leaves the pair
    half-chosen.
    """
    if spot <= 0 or stop_dist <= 0 or rv20_frac <= 0:
        return float(min_dte)
    dte = 252.0 * (float(safety) * float(stop_dist) / (float(spot) * float(rv20_frac))) ** 2
    return float(min(max(dte, float(min_dte)), float(max_dte)))


def rv_percentile(rv_now: float, history: Sequence[float], window: int = 60,
                  min_periods: int = 5) -> Optional[float]:
    """Percentile rank (0..1) of the current vol within its trailing history.

    Used as the vol-cheapness regime gate for long-option entries: an option buyer
    pays ``iv_rv_markup * rv20`` for an expected move, so the trade only has an
    honest positive expectancy when the expected move is cheap relative to its own
    history - not merely below some absolute vol floor. The rank is the fraction
    of the trailing ``window`` history values at or below ``rv_now``.

    Returns ``None`` when there is not enough history yet to rank (warmup), which
    the caller treats as "gate inert" rather than "gate veto".
    """
    # ``history`` is chronological (oldest first): the window must keep the most
    # recent observations, not the largest ones.
    vals = [float(h) for h in (history or []) if h is not None and float(h) > 0]
    if int(window) > 0 and len(vals) > int(window):
        vals = vals[-int(window):]
    if len(vals) < int(min_periods):
        return None
    below = sum(1.0 for v in vals if v <= float(rv_now))
    return float(below) / float(len(vals))


def _trailing_rv_history(rv_arr: np.ndarray, times: pd.Index, bar_i: int,
                         window: int) -> List[float]:
    """Trailing session-level realised vols up to the bar's own causal value.

    ``causal_session_rv`` already shifted the vol series one session back, so the
    value attached to a bar's session is built from completed prior sessions only.
    Intraday bars of one session repeat that vol, so history is de-duplicated by
    session date before the trailing window is taken.
    """
    days = _ist_session_dates(times)
    seen = set()
    hist_rev: List[float] = []
    for j in range(bar_i, -1, -1):
        key = days[j]
        if key in seen:
            continue
        seen.add(key)
        v = float(rv_arr[j])
        if v > 0:
            hist_rev.append(v)
        if len(hist_rev) >= max(int(window), 1):
            break
    hist_rev.reverse()
    return hist_rev


def bs_implied_vol(
    price: float,
    spot: float,
    strike: float,
    t_years: float,
    side: int,
    rate: float = 0.065,
    lo: float = 1e-4,
    hi: float = 5.0,
) -> Optional[float]:
    """Invert Black-Scholes via bisection when broker/NSE IV is missing or zero.

    Returns annualised volatility as a decimal (e.g. ``0.24`` for 24%) or
    ``None`` if inputs fall outside no-arbitrage bounds.
    """
    try:
        px = float(price)
        s = float(spot)
        k = float(strike)
        t = float(t_years)
    except (TypeError, ValueError):
        return None
    if px <= 0 or s <= 0 or k <= 0 or t <= 1e-7 or side not in (1, -1):
        return None

    disc = math.exp(-rate * t)
    intrinsic = max(0.0, s - k * disc) if side > 0 else max(0.0, k * disc - s)
    upper = s if side > 0 else k * disc
    if px <= intrinsic or px >= upper:
        return None

    low_v, high_v = lo, hi
    if bs_price(s, k, t, high_v, side, rate=rate) < px:
        return None
    for _ in range(70):
        mid = 0.5 * (low_v + high_v)
        if bs_price(s, k, t, mid, side, rate=rate) > px:
            high_v = mid
        else:
            low_v = mid
    return round(0.5 * (low_v + high_v), 6)


# ----------------------------------------------------------- Volatility model
def _ist_session_dates(index: pd.Index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    return idx.normalize()


def _tod_minutes(value: str) -> Optional[int]:
    """Parse an ``"HH:MM"`` clock time into minutes since midnight (None if invalid)."""
    try:
        hh, mm = str(value).strip().split(":")
        h, m = int(hh), int(mm)
    except (TypeError, ValueError):
        return None
    if not (0 <= h <= 23 and 0 <= m <= 59):
        return None
    return h * 60 + m


def _ist_clock(ts: Any) -> tuple[int, int]:
    """``(minutes since midnight, weekday)`` for a bar timestamp, in IST.

    Naive timestamps are treated as IST, matching :func:`_ist_session_dates`.
    """
    t = pd.Timestamp(ts)
    if t.tz is not None:
        t = t.tz_convert("Asia/Kolkata")
    return t.hour * 60 + t.minute, int(t.weekday())


def causal_session_rv(df: pd.DataFrame, window_sessions: int = 20,
                      floor: float = 0.10, cap: float = 1.00) -> np.ndarray:
    """Strictly causal annualised daily realised vol aligned to each bar.

    Uses only completed prior sessions (shifted 1 full session so today's
    bars never peek at today's close). Falls back to 0.18 if fewer than 3 prior
    sessions exist.
    """
    n = len(df)
    out = np.full(n, 0.18, dtype="float64")
    if n == 0 or not isinstance(df.index, pd.DatetimeIndex):
        return out
    day = _ist_session_dates(df.index)
    daily_close = df["close"].groupby(day).last()
    if len(daily_close) < 4:
        return out
    log_ret = np.log(daily_close / daily_close.shift(1))
    # Shift 1 session so session D uses volatility through session D-1 only.
    rv = (log_ret.rolling(max(int(window_sessions), 3), min_periods=3).std(ddof=1) * math.sqrt(252.0)).shift(1)
    aligned = rv.reindex(day).to_numpy(dtype="float64")
    valid = np.isfinite(aligned) & (aligned > 0)
    out[valid] = np.clip(aligned[valid], floor, cap)
    return out


def causal_prev_delivery(
    df: pd.DataFrame,
    daily_df: Optional[pd.DataFrame] = None,
    lookback_sessions: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal prior-session delivery % and trailing rank quantile aligned to ``df``.

    Uses only completed session ``D-1``'s ``_delivery_pct`` (shifted 1 full
    session) so session ``D`` never peeks at tonight's bhavcopy. Returns
    ``(prev_delivery_pct, prev_delivery_quantile)`` filled with ``NaN`` where
    delivery data is absent.
    """
    n = len(df)
    nan_arr = np.full(n, np.nan, dtype="float64")
    if n == 0 or not isinstance(df.index, pd.DatetimeIndex):
        return nan_arr, nan_arr.copy()

    src = None
    if daily_df is not None and not daily_df.empty and "_delivery_pct" in daily_df.columns:
        src = daily_df
    elif "_delivery_pct" in df.columns:
        src = df
    if src is None or not isinstance(src.index, pd.DatetimeIndex):
        return nan_arr, nan_arr.copy()

    src_days = _ist_session_dates(src.index)
    daily_deliv = pd.to_numeric(src["_delivery_pct"], errors="coerce").groupby(src_days).last().sort_index()
    # Shift 1 session so session D reads D-1 delivery % only.
    prev_deliv = daily_deliv.shift(1)

    def _trailing_rank(win: pd.Series) -> float:
        valid = win.dropna()
        if len(valid) < 5 or pd.isna(win.iloc[-1]):
            return float("nan")
        return float((valid <= valid.iloc[-1]).mean())

    prev_rank = prev_deliv.rolling(max(int(lookback_sessions), 10), min_periods=5).apply(_trailing_rank, raw=False)
    bar_days = _ist_session_dates(df.index)
    pct_arr = prev_deliv.reindex(bar_days).to_numpy(dtype="float64")
    rank_arr = prev_rank.reindex(bar_days).to_numpy(dtype="float64")
    return pct_arr, rank_arr


def _session_horizon_bars(
    times: pd.Index,
    exit_sig: np.ndarray,
    fallback: int = 60,
) -> np.ndarray:
    """Bars remaining from bar ``i`` until the session's exit flag or last bar."""
    n = len(times)
    out = np.full(n, max(int(fallback), 1), dtype="int64")
    if n == 0 or not isinstance(times, pd.DatetimeIndex):
        return out
    days = _ist_session_dates(times)
    next_end = n - 1
    for i in range(n - 1, -1, -1):
        if i == n - 1 or days[i] != days[i + 1] or exit_sig[i] > 0:
            next_end = i
        out[i] = max(next_end - i, 1)
    return out


# ------------------------------------------------------------- Simulator
@dataclass(frozen=True)
class OptionSimConfig:
    """Parameters governing synthetic long-option execution and decay."""

    name: str = "atm_7dte"
    target_delta: float = 0.55       # 0.50 ATM, 0.65 1-ITM, 0.30 OTM
    #: Optional OTM short leg abs-delta for a vertical debit spread (e.g. 0.30
    #: with target_delta=0.65 buys the 0.65-delta leg and sells the 0.30-delta
    #: wing). ``None`` (default) simulates a single long option.
    short_delta: Optional[float] = None
    dte_days: float = 7.0            # days to expiry at entry
    iv_rv_markup: float = 1.05       # implied vol = iv_rv_markup * causal_rv20
    rate: float = 0.065              # risk-free rate
    premium_stop_pct: float = 0.40   # stop out if option loses 40% of premium
    premium_target_mult: Optional[float] = 2.0  # take profit at 2.0x (+100%) or None
    max_hold_bars: Optional[int] = 12  # time stop (12 x 5m = 60 min) or None
    use_underlying_stop: bool = True   # also stop out if underlying breaches signal stop
    option_fee_bps: float = 15.0     # per side on option premium (brokerage + STT/exchange)
    option_spread_bps: float = 35.0  # per side half-spread slippage on option premium
    max_premium_pct: float = 0.05    # cap premium spent per trade at 5% of equity
    min_premium: float = 0.5         # ignore near-zero deep-OTM dust
    session_hours_per_day: float = 6.25  # used only for diagnostics
    losing_time_stop_fraction: float = 0.0  # exit losing trades after this fraction of hold window
    vol_time_stop_fraction: float = 0.0     # exit trades unable to reach target within remaining move
    default_eod_horizon_bars: int = 60
    max_prev_delivery_pct: Optional[float] = None
    max_prev_delivery_quantile: Optional[float] = None
    lot_size: int = 1
    discrete_lots: bool = False
    use_rupee_costs: bool = False
    charges: Optional[ChargesConfig] = None
    risk_per_trade: Optional[float] = None  # overrides cfg.risk.risk_per_trade when set
    min_rv20_pct: Optional[float] = None    # causal floor on trailing 20d RV%
    max_rv20_pct: Optional[float] = None    # causal ceiling on trailing 20d RV%
    #: Moneyness-aware premium stop: rescale the flat premium-stop fraction by
    #: ``target_delta`` so the stop is constant in spot-equivalent terms across
    #: OTM/ITM. Off by default - the flat fraction is the baseline under test.
    moneyness_aware_stop: bool = False
    dynamic_dte: bool = False
    dte_min_days: float = 3.0
    dte_max_days: float = 21.0
    #: Vol-cheapness regime gate: veto entry when the pricing vol's
    #: (``iv_rv_markup * rv20``) trailing percentile rank exceeds this fraction
    #: (0..1; 0.80 = only buy when the expected move is in the cheapest 20% of the
    #: trailing history). ``None`` disables the gate; the absolute ``max_rv20_pct``
    #: ceiling remains the hard backstop.
    max_rv_pctile: Optional[float] = None
    rv_pctile_window: int = 60
    #: Vol-regime sizing: scale the risk budget by the entry's trailing RV
    #: percentile rank (cheap vol -> ``vol_size_max``, rich vol ->
    #: ``vol_size_min``). Off by default; ``max_premium_pct`` still caps the
    #: premium actually spent, so a size-up cannot breach the premium mandate.
    vol_regime_sizing: bool = False
    vol_size_min: float = 0.5
    vol_size_max: float = 1.5
    #: Intraday entry cutoff (IST "HH:MM"): skip signal bars at or after this
    #: time. ``None`` disables the cut. Ignored on daily bars, where time-of-day
    #: has no meaning. Theta accelerates into the close, so this makes the cut
    #: explicit and measurable independently of the strategy's own time filter.
    max_entry_tod: Optional[str] = None
    #: Weekly-expiry approximation: skip signal bars on this weekday
    #: (0=Monday .. 4=Friday). ``None`` disables it. The simulator synthesises
    #: DTE and has no expiry calendar, so this is a caller-supplied calendar
    #: fact (e.g. the instrument's weekly expiry day), never a guessed default.
    avoid_expiry_weekday: Optional[int] = None
    #: Premium-stop fill basis. ``"trigger"`` (default) fills at the stop level
    #: minus half-spread - a stop-market order that triggers and fills at the
    #: level. ``"worst"`` charges the bar's intrabar option extreme as well
    #: (``min(trigger, worst) * (1 - slip)``), the conservative bound: an edge
    #: that disappears under "worst" was relying on the fill assumption.
    premium_stop_fill: str = "trigger"
    #: Carry the risk mandate's stop-distance bounds
    #: (``cfg.risk.min_stop_distance_pct`` / ``max_stop_distance_pct``) into
    #: option entries, rejecting the same absurdly tight/wide underlying stops the
    #: spot sizer rejects. Off by default so prior baselines stay comparable. The
    #: bounds apply only when the trade actually uses a finite positive underlying
    #: stop (``use_underlying_stop`` and a real signal stop); otherwise the premium
    #: stop governs and there is no spot distance to bound.
    enforce_stop_distance_bounds: bool = False
    #: Dynamic SL/TP controls (all off by default so baseline backtests remain
    #: unchanged). Once option gain reaches ``breakeven_at_gain_pct``, raise
    #: active stop to ``entry_opt_px * (1 + breakeven_buffer_pct)``.
    breakeven_at_gain_pct: float = 0.0
    breakeven_buffer_pct: float = 0.02
    #: Once option peak reaches ``trail_after_gain_pct`` (e.g. 0.50 = +50%),
    #: hang a trailing stop ``trail_drawdown_pct`` below the peak option price.
    trail_after_gain_pct: float = 0.0
    trail_drawdown_pct: float = 0.20
    #: Tighten trailing pullback once peak gain crosses ``trail_tight_after_gain_pct``.
    trail_tight_after_gain_pct: float = 1.00
    trail_tight_drawdown_pct: float = 0.15
    #: Optional partial profit scale-out at ``partial_tp_gain_pct`` (e.g. 0.50);
    #: sells ``partial_tp_fraction`` of contracts and moves remainder to breakeven.
    partial_tp_gain_pct: float = 0.0
    partial_tp_fraction: float = 0.50
    #: Pending-order entry and wall-clock hold parity controls (defaults preserve
    #: existing next-open backtests).
    entry_style: str = "next_open"             # "next_open" | "market" | "limit_at_signal"
    entry_limit_offset_bps: float = 0.0
    entry_timeout_bars: Optional[int] = None
    entry_timeout_min: Optional[float] = None
    entry_fill_assumption: str = "cross"       # "cross" | "touch"
    max_hold_min: Optional[float] = None
    max_total_idea_age_min: Optional[float] = None
    force_flat_tod: Optional[str] = None       # IST "HH:MM" hard flatten/cancel
    min_edge_cost_mult: Optional[float] = None # require exp prem move >= mult * rt cost
    floor_sl_to_spread_mult: float = 0.0       # floor SL >= mult * 2 * spread_bps


@dataclass
class OptionSimResult:
    config: OptionSimConfig
    symbol: str
    equity: pd.Series
    trades: pd.DataFrame
    metrics: Dict[str, Any] = field(default_factory=dict)
    skipped: Dict[str, int] = field(default_factory=dict)


def simulate_options(
    df: pd.DataFrame,
    signals: pd.DataFrame,
    cfg: AppConfig,
    opt_cfg: OptionSimConfig,
    symbol: str = "?",
    timeframe: Optional[str] = None,
    daily_df: Optional[pd.DataFrame] = None,
) -> OptionSimResult:
    """Simulate long Call (+1) / long Put (-1) trades from ``signals`` on ``df``."""
    timeframe = timeframe or cfg.timeframe.execution
    if not df.index.equals(signals.index):
        signals = signals.reindex(df.index)

    o = df["open"].to_numpy(dtype="float64")
    h = df["high"].to_numpy(dtype="float64")
    l = df["low"].to_numpy(dtype="float64")
    c = df["close"].to_numpy(dtype="float64")
    sig = signals["signal"].fillna(0.0).to_numpy(dtype="float64")
    stop_in = signals["stop"].to_numpy(dtype="float64") if "stop" in signals else np.full(len(df), np.nan)
    exit_sig = signals["exit"].fillna(0.0).to_numpy(dtype="float64") if "exit" in signals else np.zeros(len(df))
    times = df.index
    n = len(df)
    bpy = bars_per_year(timeframe, cfg.universe.market)

    rv_arr = causal_session_rv(df, window_sessions=20)
    atr_arr = atr(df, 14).to_numpy(dtype="float64") if (opt_cfg.min_edge_cost_mult and opt_cfg.min_edge_cost_mult > 0) else None
    prev_deliv, prev_deliv_q = causal_prev_delivery(df, daily_df=daily_df)
    sess_horizons = _session_horizon_bars(times, exit_sig, fallback=opt_cfg.default_eod_horizon_bars)
    entry_cutoff = _tod_minutes(opt_cfg.max_entry_tod) if opt_cfg.max_entry_tod is not None else None
    force_flat_cutoff = _tod_minutes(opt_cfg.force_flat_tod) if opt_cfg.force_flat_tod is not None else None
    session_days = _ist_session_dates(times)
    # A time-of-day cutoff only means something when there is more than one bar
    # per session; daily bars must never be blocked by a clock rule.
    intraday = n > 0 and session_days.nunique() < n
    fee_rate = opt_cfg.option_fee_bps / 1e4
    slip_rate = opt_cfg.option_spread_bps / 1e4
    cost_calc = CostCalculator(opt_cfg.charges) if opt_cfg.use_rupee_costs else None
    lot_step = max(int(opt_cfg.lot_size), 1)
    use_lots = opt_cfg.discrete_lots or lot_step > 1
    next_open = cfg.backtest.entry_on_next_open
    risk_pct = opt_cfg.risk_per_trade if opt_cfg.risk_per_trade is not None else cfg.risk.risk_per_trade

    cash = float(cfg.backtest.initial_capital)
    eq_arr = np.empty(n, dtype="float64")
    trades: List[Dict[str, Any]] = []
    skipped: Dict[str, int] = {}

    in_pos = False
    side = 0
    strike = 0.0
    short_strike: Optional[float] = None
    iv_entry = 0.0
    rv_entry = 0.18
    t_entry_yrs = opt_cfg.dte_days / 365.0
    entry_i = -1
    signal_i = -1
    pending: Optional[Dict[str, Any]] = None
    entry_opt_px = 0.0
    entry_spot = 0.0
    und_stop = np.nan
    contracts = 0.0
    entry_fee = 0.0
    entry_eq = cash
    delta_entry = 0.0
    entry_horizon = opt_cfg.default_eod_horizon_bars
    entry_deliv = float("nan")
    entry_size_mult = 1.0
    prev_spot = 0.0
    prev_t_rem = 0.0
    delta_pnl = 0.0
    gamma_pnl = 0.0
    theta_pnl = 0.0
    vega_pnl = 0.0
    entry_slip = 0.0
    best_opt_px = 0.0
    active_prem_stop = 0.0
    partial_done = False

    def _bump(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    def _remaining_t(bar_i: int) -> float:
        elapsed_days = max(0.0, (times[bar_i] - times[entry_i]).total_seconds() / 86400.0)
        return max(1e-7, t_entry_yrs - elapsed_days / 365.0)

    def _effective_stop_pct(delta_val: float) -> float:
        base = (
            premium_stop_pct_for_delta(
                abs(delta_val), base_pct=opt_cfg.premium_stop_pct,
                ref_delta=opt_cfg.target_delta,
            )
            if (opt_cfg.moneyness_aware_stop and np.isfinite(delta_val) and abs(delta_val) > 0)
            else opt_cfg.premium_stop_pct
        )
        if opt_cfg.floor_sl_to_spread_mult > 0:
            floor_sp = float(opt_cfg.floor_sl_to_spread_mult) * (2.0 * slip_rate)
            return min(0.95, max(base, floor_sp))
        return base

    def _stop_pct() -> float:
        return _effective_stop_pct(delta_entry)

    def _sell_fee(proceeds: float) -> float:
        if cost_calc is not None:
            return cost_calc.sell_cost(proceeds).total
        return proceeds * fee_rate

    def _compute_dynamic_stop(peak_px: float, base_stop: float) -> float:
        floor = base_stop
        if entry_opt_px <= 0:
            return floor
        gain = (peak_px - entry_opt_px) / entry_opt_px
        if opt_cfg.breakeven_at_gain_pct > 0 and gain >= opt_cfg.breakeven_at_gain_pct:
            floor = max(floor, entry_opt_px * (1.0 + opt_cfg.breakeven_buffer_pct))
        if opt_cfg.trail_after_gain_pct > 0 and gain >= opt_cfg.trail_after_gain_pct:
            use_tight = (
                opt_cfg.trail_tight_after_gain_pct > 0
                and gain >= opt_cfg.trail_tight_after_gain_pct
            )
            dd = opt_cfg.trail_tight_drawdown_pct if use_tight else opt_cfg.trail_drawdown_pct
            floor = max(floor, peak_px * (1.0 - max(0.01, dd)))
        return floor

    def _record_exit(bar_i: int, fill_px: float, reason: str,
                     fair_exit_px: Optional[float] = None,
                     exit_fee_override: Optional[float] = None,
                     exit_qty: Optional[float] = None) -> None:
        nonlocal cash, in_pos, contracts, entry_fee
        nonlocal delta_pnl, gamma_pnl, theta_pnl, vega_pnl, entry_slip
        qty_out = contracts if exit_qty is None else min(contracts, max(0.0, float(exit_qty)))
        if qty_out <= 0:
            return
        frac = qty_out / max(contracts, 1e-12)
        in_fee_slice = entry_fee * frac
        dp_slice = delta_pnl * frac
        gp_slice = gamma_pnl * frac
        tp_slice = theta_pnl * frac
        vp_slice = vega_pnl * frac
        slip_slice = entry_slip * frac

        proceeds = qty_out * fill_px
        exit_fee = exit_fee_override if exit_fee_override is not None else _sell_fee(proceeds)
        cash += proceeds - exit_fee
        pnl = proceeds - exit_fee - (qty_out * entry_opt_px) - in_fee_slice
        risk_budget = max(qty_out * entry_opt_px * _stop_pct(), 1e-9)
        exit_slip = (
            qty_out * max(0.0, float(fair_exit_px) - fill_px)
            if fair_exit_px is not None else 0.0
        )
        cost_drag = -(slip_slice + exit_slip + in_fee_slice + exit_fee)
        residual_pnl = pnl - (dp_slice + gp_slice + tp_slice + vp_slice + cost_drag)
        trades.append({
            "symbol": symbol,
            "side": side,
            "option_type": "CE" if side > 0 else "PE",
            "entry_time": times[entry_i],
            "exit_time": times[bar_i],
            "entry_spot": entry_spot,
            "exit_spot": c[bar_i],
            "strike": strike,
            "short_strike": short_strike,
            "delta_entry": delta_entry,
            "iv": iv_entry,
            "prev_delivery_pct": entry_deliv,
            "entry_price": entry_opt_px,
            "exit_price": fill_px,
            "units": qty_out,
            "notional": qty_out * entry_opt_px,
            "pnl": pnl,
            "fees": in_fee_slice + exit_fee,
            "r_multiple": pnl / risk_budget,
            "bars_held": bar_i - entry_i,
            "exit_reason": reason,
            "equity_at_entry": entry_eq,
            "size_mult": entry_size_mult,
            "delta_pnl": dp_slice,
            "gamma_pnl": gp_slice,
            "theta_pnl": tp_slice,
            "vega_pnl": vp_slice,
            "cost_drag": cost_drag,
            "residual_pnl": residual_pnl,
        })
        if exit_qty is None or qty_out >= contracts - 1e-9:
            contracts = 0.0
            in_pos = False
            eq_arr[bar_i] = cash
        else:
            rem_frac = 1.0 - frac
            contracts -= qty_out
            entry_fee *= rem_frac
            delta_pnl *= rem_frac
            gamma_pnl *= rem_frac
            theta_pnl *= rem_frac
            vega_pnl *= rem_frac
            entry_slip *= rem_frac
            eq_arr[bar_i] = cash + contracts * fair_exit_px if fair_exit_px is not None else cash

    for i in range(n):
        if in_pos:
            t_rem = _remaining_t(i)
            mark_px, _, _ = _position_px(c[i], strike, short_strike, t_rem, iv_entry, side, opt_cfg.rate)
            eq_arr[i] = cash + contracts * mark_px

            # ---- check exit conditions (pessimistic intrabar ordering) -----
            exit_opt: Optional[float] = None
            reason = ""

            base_prem_stop_px = entry_opt_px * (1.0 - _stop_pct())
            prem_stop_px = max(base_prem_stop_px, active_prem_stop)
            prem_tgt_px = (entry_opt_px * opt_cfg.premium_target_mult
                           if opt_cfg.premium_target_mult is not None else np.inf)

            def _stop_reason_label(default_lbl: str) -> str:
                if prem_stop_px > entry_opt_px * (1.0 + opt_cfg.breakeven_buffer_pct) + 1e-6:
                    return "trailing_stop"
                if prem_stop_px > base_prem_stop_px + 1e-6:
                    return "breakeven_stop"
                return default_lbl

            # 1. Gap at open through underlying stop or premium stop
            open_opt, _, _ = _position_px(o[i], strike, short_strike, t_rem, iv_entry, side, opt_cfg.rate)
            if opt_cfg.use_underlying_stop and np.isfinite(und_stop):
                if (side > 0 and o[i] <= und_stop) or (side < 0 and o[i] >= und_stop):
                    exit_opt, reason = open_opt, "underlying_stop_gap"
            if exit_opt is None and open_opt <= prem_stop_px:
                exit_opt, reason = open_opt, _stop_reason_label("premium_stop_gap")

            # 2. Intrabar worst-case touch (adverse spot extreme)
            best_opt_bar = float(mark_px)
            if exit_opt is None:
                worst_spot = l[i] if side > 0 else h[i]
                best_spot = h[i] if side > 0 else l[i]
                worst_opt, _, _ = _position_px(worst_spot, strike, short_strike, t_rem, iv_entry, side, opt_cfg.rate)
                best_opt, _, _ = _position_px(best_spot, strike, short_strike, t_rem, iv_entry, side, opt_cfg.rate)
                best_opt_bar = float(best_opt)

                hit_und = (
                    opt_cfg.use_underlying_stop and np.isfinite(und_stop)
                    and ((side > 0 and l[i] <= und_stop) or (side < 0 and h[i] >= und_stop))
                )
                hit_prem_stop = worst_opt <= prem_stop_px
                hit_prem_tgt = np.isfinite(prem_tgt_px) and best_opt >= prem_tgt_px

                if hit_und:
                    exit_opt, _, _ = _position_px(und_stop, strike, short_strike, t_rem, iv_entry, side, opt_cfg.rate)
                    reason = "underlying_stop"
                elif hit_prem_stop:
                    # Fill basis is explicit: "trigger" assumes the stop order
                    # fills at its level (then half-spread); "worst" also charges
                    # the intrabar option extreme, so a bar that traded well
                    # through the stop cannot be marked as a clean trigger fill.
                    exit_opt = prem_stop_px
                    if opt_cfg.premium_stop_fill == "worst":
                        exit_opt = min(prem_stop_px, float(worst_opt))
                    reason = _stop_reason_label("premium_stop")
                else:
                    # Optional partial scale-out before hard full target
                    if (
                        not partial_done
                        and opt_cfg.partial_tp_gain_pct > 0
                        and opt_cfg.partial_tp_fraction > 0
                    ):
                        part_px = entry_opt_px * (1.0 + opt_cfg.partial_tp_gain_pct)
                        if best_opt >= part_px and (not np.isfinite(prem_tgt_px) or part_px < prem_tgt_px):
                            if use_lots:
                                part_lots = int(math.floor((contracts / lot_step) * opt_cfg.partial_tp_fraction))
                                qty_part = float(part_lots * lot_step)
                                can_split = part_lots >= 1 and (contracts - qty_part) >= lot_step
                            else:
                                qty_part = contracts * opt_cfg.partial_tp_fraction
                                can_split = 0.0 < qty_part < contracts
                            if can_split:
                                _record_exit(i, float(part_px), "partial_target",
                                             fair_exit_px=float(part_px), exit_qty=qty_part)
                                partial_done = True
                                active_prem_stop = max(
                                    active_prem_stop,
                                    entry_opt_px * (1.0 + opt_cfg.breakeven_buffer_pct),
                                )
                    if hit_prem_tgt:
                        exit_opt, reason = prem_tgt_px, "premium_target"

            # 3. Session exit, asymmetric losing/vol time stop, or full time stop
            force_flat_hit = (
                intraday and force_flat_cutoff is not None
                and _ist_clock(times[i])[0] >= force_flat_cutoff
            )
            if exit_opt is None and (exit_sig[i] > 0 or force_flat_hit):
                exit_opt, reason = mark_px, "session_exit"
            bars_held = i - entry_i
            elapsed_fill_min = max(0.0, (times[i] - times[entry_i]).total_seconds() / 60.0)
            elapsed_total_min = (
                max(0.0, (times[i] - times[signal_i]).total_seconds() / 60.0)
                if signal_i >= 0 else elapsed_fill_min
            )
            horizon = opt_cfg.max_hold_bars if opt_cfg.max_hold_bars is not None else entry_horizon
            if opt_cfg.max_hold_bars is None and opt_cfg.max_hold_min is not None and opt_cfg.max_hold_min > 0:
                elapsed_frac = elapsed_fill_min / float(opt_cfg.max_hold_min)
            else:
                elapsed_frac = bars_held / max(int(horizon), 1)
            if (
                exit_opt is None
                and opt_cfg.losing_time_stop_fraction > 0
                and elapsed_frac >= opt_cfg.losing_time_stop_fraction
                and mark_px < entry_opt_px
            ):
                exit_opt, reason = mark_px, "losing_time_stop"
            if (
                exit_opt is None
                and opt_cfg.vol_time_stop_fraction > 0
                and np.isfinite(prem_tgt_px)
                and elapsed_frac >= opt_cfg.vol_time_stop_fraction
                and mark_px < entry_opt_px * 1.15
            ):
                rem_bars = max(int(horizon) - bars_held, 0)
                exp_spot_move = c[i] * rv_entry * math.sqrt(rem_bars / max(bpy, 252.0))
                delta_now = abs(_position_greeks(c[i], strike, short_strike, t_rem, iv_entry, side, opt_cfg.rate)["delta"])
                if (prem_tgt_px - mark_px) > 1.5 * delta_now * exp_spot_move:
                    exit_opt, reason = mark_px, "vol_time_stop"
            hit_bar_cap = opt_cfg.max_hold_bars is not None and bars_held >= opt_cfg.max_hold_bars
            hit_wall_cap = opt_cfg.max_hold_min is not None and elapsed_fill_min >= opt_cfg.max_hold_min
            hit_total_cap = (
                opt_cfg.max_total_idea_age_min is not None
                and elapsed_total_min >= opt_cfg.max_total_idea_age_min
            )
            if exit_opt is None and (hit_bar_cap or hit_wall_cap or hit_total_cap):
                exit_opt, reason = mark_px, "time_exit"

            attr_spot = c[i]
            if exit_opt is not None:
                if reason == "underlying_stop":
                    attr_spot = float(und_stop)
                elif reason in ("underlying_stop_gap", "premium_stop_gap"):
                    attr_spot = float(o[i])
            g_prev = _position_greeks(prev_spot, strike, short_strike, prev_t_rem, iv_entry, side, opt_cfg.rate)
            ds = attr_spot - prev_spot
            dt = max(0.0, prev_t_rem - t_rem)
            delta_pnl += contracts * g_prev["delta"] * ds
            gamma_pnl += contracts * 0.5 * g_prev["gamma"] * (ds ** 2)
            theta_pnl += contracts * g_prev["theta"] * dt
            prev_spot, prev_t_rem = attr_spot, t_rem

            if exit_opt is not None:
                if short_strike is None:
                    fill_px = (
                        float(exit_opt) if reason == "premium_target"
                        else max(0.01, float(exit_opt) * (1.0 - slip_rate))
                    )
                    _record_exit(i, fill_px, reason, fair_exit_px=float(exit_opt))
                else:
                    _, exit_long_fair, exit_short_fair = _position_px(
                        attr_spot, strike, short_strike, t_rem, iv_entry, side, opt_cfg.rate,
                    )
                    fill_px = (
                        float(exit_opt) if reason == "premium_target"
                        else max(0.01, float(exit_opt) - (exit_long_fair + exit_short_fair) * slip_rate)
                    )
                    if cost_calc is not None:
                        ex_fee = (
                            cost_calc.sell_cost(contracts * exit_long_fair).total
                            + cost_calc.buy_cost(contracts * exit_short_fair).total
                        )
                    else:
                        ex_fee = contracts * (exit_long_fair + exit_short_fair) * fee_rate
                    _record_exit(i, fill_px, reason, fair_exit_px=float(exit_opt),
                                 exit_fee_override=ex_fee)
            else:
                best_opt_px = max(best_opt_px, best_opt_bar, float(mark_px))
                active_prem_stop = max(
                    active_prem_stop,
                    _compute_dynamic_stop(best_opt_px, base_prem_stop_px),
                )
                eq_arr[i] = cash + contracts * mark_px
        else:
            eq_arr[i] = cash

        # ---- open new option trade (or resolve pending limit entry) -------
        def _commit_entry(
            bar_i: int,
            sig_idx_in: int,
            want_side_in: int,
            k_in: float,
            k_short_in: Optional[float],
            t_yrs_in: float,
            iv_in: float,
            rv_in: float,
            spot_in_px: float,
            fair_opt_px: float,
            long_fair_px: float,
            short_fair_px: float,
            fill_in_px: float,
            d_val_in: float,
            size_mult_in: float,
            risk_dollars_in: float,
        ) -> bool:
            nonlocal cash, in_pos, side, strike, short_strike, iv_entry, rv_entry
            nonlocal entry_i, signal_i, entry_opt_px, entry_spot, und_stop, contracts
            nonlocal entry_fee, entry_eq, delta_entry, entry_horizon, entry_deliv
            nonlocal entry_size_mult, prev_spot, prev_t_rem, delta_pnl, gamma_pnl
            nonlocal theta_pnl, vega_pnl, entry_slip, best_opt_px, active_prem_stop, partial_done
            nonlocal delta_entry  # already declared above

            delta_tmp = _position_greeks(
                spot_in_px, k_in, k_short_in, t_yrs_in, iv_in, want_side_in, opt_cfg.rate,
            )["delta"]
            stop_pct_in = _effective_stop_pct(delta_tmp)
            prem_budget = min(
                risk_dollars_in / max(stop_pct_in, 0.05),
                eq_arr[bar_i] * opt_cfg.max_premium_pct,
            )
            if use_lots:
                lots = int(math.floor(prem_budget / fill_in_px / lot_step)) if fill_in_px > 0 else 0
                if lots < 1:
                    _bump("below_one_lot")
                    return False
                qty = float(lots * lot_step)
            else:
                qty = prem_budget / fill_in_px if fill_in_px > 0 else 0.0
            if qty <= 0:
                _bump("zero_size")
                return False

            if opt_cfg.min_edge_cost_mult is not None and opt_cfg.min_edge_cost_mult > 0 and atr_arr is not None:
                a_idx = min(max(sig_idx_in, 0), len(atr_arr) - 1)
                atr_val = float(atr_arr[a_idx])
                if np.isfinite(atr_val) and atr_val > 0:
                    hold_b = max(int(opt_cfg.max_hold_bars), 1)
                    exp_prem_move = abs(delta_tmp) * atr_val * math.sqrt(hold_b)
                    rt_spread_u = fair_opt_px * (2.0 * slip_rate)
                    if cost_calc is not None:
                        ch_u = (
                            cost_calc.buy_cost(qty * fill_in_px).total
                            + cost_calc.sell_cost(qty * fill_in_px).total
                        ) / max(qty, 1e-9)
                    else:
                        ch_u = 2.0 * fill_in_px * fee_rate
                    hold_m = float(opt_cfg.max_hold_min) if opt_cfg.max_hold_min else (hold_b * 5.0)
                    dt_y = hold_m / (365.0 * 24.0 * 60.0)
                    p0_t, _, _ = _position_px(
                        spot_in_px, k_in, k_short_in, t_yrs_in, iv_in, want_side_in, opt_cfg.rate,
                    )
                    p1_t, _, _ = _position_px(
                        spot_in_px, k_in, k_short_in, max(1e-7, t_yrs_in - dt_y), iv_in, want_side_in, opt_cfg.rate,
                    )
                    theta_u = max(0.0, p0_t - p1_t)
                    rt_cost_u = rt_spread_u + ch_u + theta_u
                    if rt_cost_u > 1e-9 and exp_prem_move < float(opt_cfg.min_edge_cost_mult) * rt_cost_u:
                        _bump("cost_hurdle")
                        return False
            cost = qty * fill_in_px
            if cost_calc is not None:
                if k_short_in is None:
                    fee_in = cost_calc.buy_cost(cost).total
                else:
                    fee_in = (
                        cost_calc.buy_cost(qty * long_fair_px * (1.0 + slip_rate)).total
                        + cost_calc.sell_cost(qty * short_fair_px * max(0.0, 1.0 - slip_rate)).total
                    )
            else:
                if k_short_in is None:
                    fee_in = cost * fee_rate
                else:
                    fee_in = qty * (
                        long_fair_px * (1.0 + slip_rate) + short_fair_px * max(0.0, 1.0 - slip_rate)
                    ) * fee_rate
            if cost + fee_in > cash:
                _bump("insufficient_cash")
                return False

            cash -= cost + fee_in
            in_pos = True
            side = want_side_in
            strike = k_in
            short_strike = k_short_in
            iv_entry = iv_in
            rv_entry = rv_in
            entry_i = bar_i
            signal_i = sig_idx_in
            entry_opt_px = fill_in_px
            entry_spot = spot_in_px
            und_stop = float(stop_in[sig_idx_in])
            contracts = qty
            entry_fee = fee_in
            entry_eq = eq_arr[bar_i]
            delta_entry = delta_tmp
            entry_horizon = int(sess_horizons[bar_i])
            entry_deliv = float(d_val_in) if np.isfinite(d_val_in) else float("nan")
            entry_size_mult = size_mult_in
            prev_spot = spot_in_px
            prev_t_rem = t_yrs_in
            delta_pnl = 0.0
            gamma_pnl = 0.0
            theta_pnl = 0.0
            vega_pnl = 0.0
            entry_slip = qty * (fill_in_px - fair_opt_px)
            best_opt_px = fill_in_px
            active_prem_stop = fill_in_px * (1.0 - _stop_pct())
            partial_done = False
            return True

        def _try_fill_pending(bar_i: int, pend: Dict[str, Any]) -> str:
            pend_bars = bar_i - pend["placed_i"]
            pend_min = max(0.0, (times[bar_i] - times[pend["sig_idx"]]).total_seconds() / 60.0)
            flat_now = intraday and force_flat_cutoff is not None and _ist_clock(times[bar_i])[0] >= force_flat_cutoff
            if (
                exit_sig[bar_i] > 0
                or flat_now
                or (opt_cfg.entry_timeout_bars is not None and pend_bars > opt_cfg.entry_timeout_bars)
                or (opt_cfg.entry_timeout_min is not None and pend_min > opt_cfg.entry_timeout_min)
            ):
                _bump("entry_timeout")
                return "expired"
            t_rem_p = max(
                1e-7,
                pend["t_entry_yrs"] - max(0.0, (times[bar_i] - times[pend["sig_idx"]]).total_seconds() / 86400.0) / 365.0,
            )
            open_p, ol_p, os_p = _position_px(
                o[bar_i], pend["k"], pend["k_short"], t_rem_p, pend["iv"], pend["side"], opt_cfg.rate,
            )
            adv_spot = l[bar_i] if pend["side"] > 0 else h[bar_i]
            adv_p, al_p, as_p = _position_px(
                adv_spot, pend["k"], pend["k_short"], t_rem_p, pend["iv"], pend["side"], opt_cfg.rate,
            )
            lim_px = pend["limit_px"]
            gap_hit = open_p <= lim_px
            touch_hit = (adv_p <= lim_px) if opt_cfg.entry_fill_assumption == "touch" else (adv_p < lim_px)
            if not (gap_hit or touch_hit):
                return "waiting"
            fill_spot = o[bar_i] if gap_hit else adv_spot
            fill_fair = open_p if gap_hit else lim_px
            fill_px = (open_p * (1.0 + slip_rate) if gap_hit else lim_px)
            l_f = ol_p if gap_hit else al_p
            s_f = os_p if gap_hit else as_p
            ok_in = _commit_entry(
                bar_i, pend["sig_idx"], pend["side"], pend["k"], pend["k_short"],
                t_rem_p, pend["iv"], pend["rv_now"], fill_spot, fill_fair, l_f, s_f,
                fill_px, pend["d_val"], pend["size_mult"], pend["risk_dollars"],
            )
            return "filled" if ok_in else "expired"

        if not in_pos and i > 0 and pending is not None:
            status = _try_fill_pending(i, pending)
            if status in ("filled", "expired"):
                pending = None

        if not in_pos and pending is None and i > 0 and not exit_sig[i]:
            sig_idx = i - 1 if next_open else i
            want = 0.0 if (next_open and exit_sig[i - 1]) else sig[sig_idx]
            if want != 0:
                sig_minutes, sig_weekday = _ist_clock(times[sig_idx])
                if intraday and entry_cutoff is not None and sig_minutes >= entry_cutoff:
                    _bump("late_entry_tod")
                    continue
                if intraday and force_flat_cutoff is not None and sig_minutes >= force_flat_cutoff:
                    _bump("late_entry_tod")
                    continue
                if (opt_cfg.avoid_expiry_weekday is not None
                        and sig_weekday == int(opt_cfg.avoid_expiry_weekday)):
                    _bump("expiry_weekday")
                    continue
                d_val = prev_deliv[sig_idx]
                dq_val = prev_deliv_q[sig_idx]
                if opt_cfg.max_prev_delivery_pct is not None and np.isfinite(d_val) and d_val > opt_cfg.max_prev_delivery_pct:
                    _bump("high_delivery_pct")
                    continue
                if opt_cfg.max_prev_delivery_quantile is not None and np.isfinite(dq_val) and dq_val > opt_cfg.max_prev_delivery_quantile:
                    _bump("high_delivery_quantile")
                    continue

                want_side = int(np.sign(want))
                spot_in = o[i] if next_open else c[i]
                if opt_cfg.enforce_stop_distance_bounds and opt_cfg.use_underlying_stop:
                    stop_px = float(stop_in[sig_idx])
                    if np.isfinite(stop_px) and stop_px > 0 and spot_in > 0:
                        dist_pct = abs(spot_in - stop_px) / spot_in
                        if dist_pct < cfg.risk.min_stop_distance_pct:
                            _bump("stop_too_tight")
                            continue
                        if dist_pct > cfg.risk.max_stop_distance_pct:
                            _bump("stop_too_wide")
                            continue
                rv_now = float(rv_arr[sig_idx])
                rv_now_pct = rv_now * 100.0
                if opt_cfg.min_rv20_pct is not None and rv_now_pct < opt_cfg.min_rv20_pct:
                    _bump("low_rv20")
                    continue
                if opt_cfg.max_rv20_pct is not None and rv_now_pct > opt_cfg.max_rv20_pct:
                    _bump("high_rv20")
                    continue
                rv_rank: Optional[float] = None
                if opt_cfg.max_rv_pctile is not None or opt_cfg.vol_regime_sizing:
                    hist_rv = _trailing_rv_history(rv_arr, times, sig_idx, opt_cfg.rv_pctile_window)
                    rv_rank = rv_percentile(rv_now, hist_rv)
                if (opt_cfg.max_rv_pctile is not None and rv_rank is not None
                        and rv_rank > opt_cfg.max_rv_pctile):
                    _bump("high_rv_pctile")
                    continue
                iv = rv_now * opt_cfg.iv_rv_markup
                dte_days = opt_cfg.dte_days
                if opt_cfg.dynamic_dte:
                    stop_px = float(stop_in[sig_idx])
                    risk_dist = abs(spot_in - stop_px)
                    dte_days = select_dte(
                        spot_in, risk_dist, rv_now,
                        safety=1.5, min_dte=opt_cfg.dte_min_days, max_dte=opt_cfg.dte_max_days,
                    )
                    t_entry_yrs = dte_days / 365.0

                ref_spot = c[sig_idx] if opt_cfg.entry_style == "limit_at_signal" else spot_in
                k = strike_for_delta(ref_spot, t_entry_yrs, iv, opt_cfg.target_delta, want_side, opt_cfg.rate)
                k_short: Optional[float] = None
                if opt_cfg.short_delta is not None:
                    if not (0.0 < float(opt_cfg.short_delta) < float(opt_cfg.target_delta)):
                        _bump("invalid_spread_strikes")
                        continue
                    k_short = strike_for_delta(
                        ref_spot, t_entry_yrs, iv, float(opt_cfg.short_delta), want_side, opt_cfg.rate,
                    )
                    valid_wing = (want_side > 0 and k_short > k) or (want_side < 0 and k_short < k)
                    if not valid_wing:
                        _bump("invalid_spread_strikes")
                        continue

                risk_dollars = eq_arr[i] * risk_pct
                size_mult = 1.0
                if opt_cfg.vol_regime_sizing:
                    size_mult = vol_regime_size_multiplier(
                        rv_rank, min_mult=opt_cfg.vol_size_min, max_mult=opt_cfg.vol_size_max,
                    )
                    risk_dollars *= size_mult

                if opt_cfg.entry_style == "limit_at_signal":
                    sig_fair, _, _ = _position_px(
                        c[sig_idx], k, k_short, t_entry_yrs, iv, want_side, opt_cfg.rate,
                    )
                    lim_px = sig_fair * (1.0 - opt_cfg.entry_limit_offset_bps / 1e4)
                    if lim_px < opt_cfg.min_premium:
                        _bump("premium_too_small")
                        continue
                    pend = {
                        "placed_i": i,
                        "sig_idx": sig_idx,
                        "side": want_side,
                        "k": k,
                        "k_short": k_short,
                        "t_entry_yrs": t_entry_yrs,
                        "iv": iv,
                        "rv_now": rv_now,
                        "limit_px": lim_px,
                        "d_val": d_val,
                        "size_mult": size_mult,
                        "risk_dollars": risk_dollars,
                    }
                    if _try_fill_pending(i, pend) == "waiting":
                        pending = pend
                else:
                    fair_opt, long_fair, short_fair = _position_px(
                        spot_in, k, k_short, t_entry_yrs, iv, want_side, opt_cfg.rate,
                    )
                    if fair_opt < opt_cfg.min_premium:
                        _bump("premium_too_small")
                        continue
                    fill_in = (
                        fair_opt * (1.0 + slip_rate)
                        if k_short is None
                        else fair_opt + (long_fair + short_fair) * slip_rate
                    )
                    _commit_entry(
                        i, sig_idx, want_side, k, k_short, t_entry_yrs, iv, rv_now,
                        spot_in, fair_opt, long_fair, short_fair, fill_in,
                        d_val, size_mult, risk_dollars,
                    )

    if in_pos:
        t_rem = _remaining_t(n - 1)
        mark_px, eod_long, eod_short = _position_px(
            c[n - 1], strike, short_strike, t_rem, iv_entry, side, opt_cfg.rate,
        )
        if short_strike is None:
            _record_exit(n - 1, max(0.01, mark_px * (1.0 - slip_rate)), "end_of_data",
                         fair_exit_px=mark_px)
        else:
            eod_fill = max(0.01, mark_px - (eod_long + eod_short) * slip_rate)
            eod_fee = (
                (cost_calc.sell_cost(contracts * eod_long).total
                 + cost_calc.buy_cost(contracts * eod_short).total)
                if cost_calc is not None
                else contracts * (eod_long + eod_short) * fee_rate
            )
            _record_exit(n - 1, eod_fill, "end_of_data", fair_exit_px=mark_px,
                         exit_fee_override=eod_fee)

    eq_ser = pd.Series(eq_arr, index=times, name="equity")
    trades_df = pd.DataFrame(trades)
    metrics = full_report(eq_ser, trades_df, periods_per_year=bpy,
                          initial_capital=cfg.backtest.initial_capital)
    for gcol in ("delta_pnl", "gamma_pnl", "theta_pnl", "vega_pnl", "cost_drag", "residual_pnl"):
        metrics[gcol] = float(trades_df[gcol].sum()) if (not trades_df.empty and gcol in trades_df) else 0.0
    return OptionSimResult(config=opt_cfg, symbol=symbol, equity=eq_ser,
                           trades=trades_df, metrics=metrics, skipped=skipped)


def default_option_sweep() -> List[OptionSimConfig]:
    """Structured option-buying hypotheses across strike Delta, DTE, hold, and IV markup."""
    return [
        OptionSimConfig("atm_7dte_60m", target_delta=0.50, dte_days=7.0, max_hold_bars=12, iv_rv_markup=1.05),
        OptionSimConfig("itm65_7dte_60m", target_delta=0.65, dte_days=7.0, max_hold_bars=12, iv_rv_markup=1.05),
        OptionSimConfig("otm30_7dte_60m", target_delta=0.30, dte_days=7.0, max_hold_bars=12, iv_rv_markup=1.05),
        OptionSimConfig("itm65_14dte_60m", target_delta=0.65, dte_days=14.0, max_hold_bars=12, iv_rv_markup=1.05),
        OptionSimConfig("itm65_7dte_30m", target_delta=0.65, dte_days=7.0, max_hold_bars=6, iv_rv_markup=1.05),
        OptionSimConfig("itm65_7dte_eod", target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05),
        OptionSimConfig("itm65_3dte_60m", target_delta=0.65, dte_days=3.0, max_hold_bars=12, iv_rv_markup=1.05),
        OptionSimConfig("itm65_7dte_rich_iv", target_delta=0.65, dte_days=7.0, max_hold_bars=12, iv_rv_markup=1.20),
        OptionSimConfig(
            "itm65_7dte_asym_eod",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            losing_time_stop_fraction=0.45,
        ),
        OptionSimConfig(
            "itm65_7dte_asym_vol_eod",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            losing_time_stop_fraction=0.45, vol_time_stop_fraction=0.65,
        ),
        OptionSimConfig(
            "itm65_7dte_low_deliv_eod",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            max_prev_delivery_quantile=0.50, losing_time_stop_fraction=0.45,
        ),
        OptionSimConfig(
            "itm65_7dte_rupee_eod",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            losing_time_stop_fraction=0.45, use_rupee_costs=True,
        ),
        OptionSimConfig(
            "itm65_rupee_2pct_10cap",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            use_rupee_costs=True, risk_per_trade=0.02, max_premium_pct=0.10,
        ),
        OptionSimConfig(
            "itm65_5dte_rupee_2pct",
            target_delta=0.65, dte_days=5.0, max_hold_bars=None, iv_rv_markup=1.05,
            use_rupee_costs=True, risk_per_trade=0.02, max_premium_pct=0.15,
            min_rv20_pct=11.0,
        ),
        OptionSimConfig(
            "itm65_5dte_idx_rv11_22",
            target_delta=0.65, dte_days=5.0, max_hold_bars=None, iv_rv_markup=1.05,
            use_rupee_costs=True, risk_per_trade=0.02, max_premium_pct=0.15,
            min_rv20_pct=11.0, max_rv20_pct=22.0,
        ),
        OptionSimConfig(
            "itm65_dyn_dte_eod",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            dynamic_dte=True,
        ),
        OptionSimConfig(
            "itm65_moneyness_stop_eod",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            moneyness_aware_stop=True,
        ),
        OptionSimConfig(
            # Validated survivor (docs/OPTION_SUGGESTION_TRACKER.md): on cached
            # real NSE 5m bars this gate beat the ungated EOD baseline
            # out-of-sample (+7.52% vs +6.76%, PF 2.52 vs 2.15, 40 vs 48 trades)
            # and survived the worst-fill bound and rupee costs. Recommended
            # option-study config; the dataclass default stays None so every
            # prior baseline remains comparable.
            "itm65_rv_pctile_eod",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            max_rv_pctile=0.80,
        ),
        OptionSimConfig(
            "itm65_vol_size_eod",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            vol_regime_sizing=True,
        ),
        OptionSimConfig(
            "itm65_tod_cutoff_eod",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            max_entry_tod="13:00",
        ),
        # S4 follow-up: the 13:00 cut is a no-op under ORB's own 11:30 cut, so
        # these two tighten *inside* the strategy's window. They are hypotheses,
        # not endorsements: the tracker records whichever direction they measure.
        OptionSimConfig(
            "itm65_tod_1100_eod",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            max_entry_tod="11:00",
        ),
        OptionSimConfig(
            "itm65_tod_1030_eod",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            max_entry_tod="10:30",
        ),
        # S1+S2 combination: the validated vol-regime gate on top of stop-aware
        # DTE. Unmeasured before the 2026-12-03 round-2 sweep; charged as its own
        # trial like every other hypothesis.
        OptionSimConfig(
            "itm65_rv_dyn_dte_eod",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            max_rv_pctile=0.80, dynamic_dte=True,
        ),
        OptionSimConfig(
            "itm65_stop_worst_fill_eod",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            premium_stop_fill="worst",
        ),
        OptionSimConfig(
            "itm65_stop_bounds_eod",
            target_delta=0.65, dte_days=7.0, max_hold_bars=None, iv_rv_markup=1.05,
            enforce_stop_distance_bounds=True,
        ),
        # Vertical debit spreads (buy 0.65-delta, sell 0.30-delta OTM wing)
        OptionSimConfig(
            "itm65_otm30_spread_eod",
            target_delta=0.65, short_delta=0.30, dte_days=7.0, max_hold_bars=None,
            iv_rv_markup=1.05,
        ),
        OptionSimConfig(
            "itm65_otm30_rv_spread_eod",
            target_delta=0.65, short_delta=0.30, dte_days=7.0, max_hold_bars=None,
            iv_rv_markup=1.05, max_rv_pctile=0.80,
        ),
    ]


def premium_exit_grid(
    base: Optional[OptionSimConfig] = None,
    stop_pcts: Sequence[float] = (0.25, 0.40, 0.60),
    target_mults: Sequence[Optional[float]] = (1.5, 2.0, None),
) -> List[OptionSimConfig]:
    """The premium stop x target cross, one trial per cell.

    ``premium_stop_pct`` and ``premium_target_mult`` are asserted defaults that
    have never been measured, and they interact with the underlying stop: a
    tighter underlying stop halves R, so an R-multiple target prints more often.
    Nine cells on the same tickets; ``run_option_study`` feeds ``len(configs)`` to
    the deflated Sharpe, so choosing the best cell is charged like any other search.
    """
    ref = base or OptionSimConfig()
    out: List[OptionSimConfig] = []
    for sp in stop_pcts:
        for tm in target_mults:
            label = "none" if tm is None else f"{float(tm):g}x"
            out.append(replace(
                ref,
                premium_stop_pct=float(sp),
                premium_target_mult=None if tm is None else float(tm),
                name=f"stop{int(round(float(sp) * 100))}_tgt{label}",
            ))
    return out


def run_option_study(
    cfg: AppConfig,
    symbols: Optional[List[str]] = None,
    source: Optional[str] = None,
    configs: Optional[Sequence[OptionSimConfig]] = None,
    store: Optional[DataStore] = None,
    lot_map: Optional[Dict[str, int]] = None,
    include_delivery: bool = False,
) -> pd.DataFrame:
    """Evaluate option-buying configs across ``symbols`` with combined equal-weight portfolio."""
    store = store or DataStore(cfg)
    strat = build_strategy(cfg)
    syms = list(symbols or cfg.universe.symbols) or ["^NSEI"]
    tf = cfg.timeframe.execution
    configs = list(configs or default_option_sweep())

    data: Dict[str, tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]] = {}
    for sym in syms:
        try:
            df = store.ohlcv(sym, tf, source=source)
            bias_src = "nse_delivery" if (include_delivery and not sym.startswith("^")) else source
            try:
                bias = store.bias_frame(sym, source=bias_src)
            except Exception:  # noqa: BLE001
                bias = store.bias_frame(sym, source=source)
            sig = strat.signals(df, bias)
            data[sym] = (df, sig, bias)
        except Exception:  # noqa: BLE001
            continue

    if not data:
        return pd.DataFrame()

    bpy = bars_per_year(tf, cfg.universe.market)
    n_trials = max(len(configs), 1)
    init_cap = float(cfg.backtest.initial_capital)
    rows: List[Dict[str, Any]] = []

    for ocfg in configs:
        curves = []
        all_trades = []
        for sym, (df, sig, bias) in data.items():
            ls = resolve_lot_size(sym, lot_map=lot_map) or ocfg.lot_size
            sym_cfg = replace(ocfg, lot_size=ls) if ls != ocfg.lot_size else ocfg
            res = simulate_options(df, sig, cfg, sym_cfg, symbol=sym, timeframe=tf, daily_df=bias)
            curves.append((res.equity / init_cap) * (init_cap / len(data)))
            if not res.trades.empty:
                all_trades.append(res.trades)

        idx = curves[0].index
        for c_ser in curves[1:]:
            idx = idx.union(c_ser.index)
        aligned = [c_ser.reindex(idx).ffill().bfill() for c_ser in curves]
        port_eq = aligned[0]
        for c_ser in aligned[1:]:
            port_eq = port_eq.add(c_ser)
        port_trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()

        m = full_report(port_eq, port_trades, periods_per_year=bpy,
                        n_trials=n_trials, initial_capital=init_cap)
        avg_alloc = (
            float((port_trades["notional"] / port_trades["equity_at_entry"]).mean() * 100.0)
            if not port_trades.empty and "equity_at_entry" in port_trades else 0.0
        )
        rows.append({
            "config": ocfg.name,
            "delta": ocfg.target_delta,
            "dte": ocfg.dte_days,
            "hold_bars": ocfg.max_hold_bars if ocfg.max_hold_bars is not None else "EOD",
            "iv_markup": ocfg.iv_rv_markup,
            "return_pct": m.get("total_return_pct"),
            "cagr_pct": m.get("cagr_pct"),
            "sharpe": m.get("sharpe"),
            "dsr": (m.get("deflated_sharpe") or {}).get("dsr"),
            "profit_factor": m.get("profit_factor"),
            "max_dd_pct": m.get("max_drawdown_pct"),
            "trades": m.get("n_trades"),
            "win_rate": m.get("win_rate"),
            "avg_alloc_pct": round(avg_alloc, 2),
            "avg_r": m.get("avg_r"),
            "fees": m.get("total_fees"),
            "delta_pnl": round(float(port_trades["delta_pnl"].sum()), 2) if (not port_trades.empty and "delta_pnl" in port_trades) else 0.0,
            "gamma_pnl": round(float(port_trades["gamma_pnl"].sum()), 2) if (not port_trades.empty and "gamma_pnl" in port_trades) else 0.0,
            "theta_pnl": round(float(port_trades["theta_pnl"].sum()), 2) if (not port_trades.empty and "theta_pnl" in port_trades) else 0.0,
            "cost_drag": round(float(port_trades["cost_drag"].sum()), 2) if (not port_trades.empty and "cost_drag" in port_trades) else 0.0,
        })
    return pd.DataFrame(rows)
