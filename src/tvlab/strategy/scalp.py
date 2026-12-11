"""30-minute NSE index option scalping lifecycle config, risk guard, and setups.

Provides:
- :class:`ScalpLifecycleConfig`: canonical three-clock & risk configuration shared
  across backtesting (``options_sim``), tournament runner, and live execution.
- :class:`DayRiskGuard`: single-equity-base churn and daily-loss kill-switch
  shared across ``NIFTY`` and ``BANKNIFTY``.
- :func:`session_vwap_or_twap` & :func:`ist_window_mask`: strictly causal IST
  intraday session helpers with automatic TWAP fallback when Yahoo index bars
  report ``volume == 0``.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Set, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

from ..indicators.technical import atr, atr_pct, bollinger, ema, rsi
from .base import Strategy, blank_signals, register, trend_filter
from .setups import OpeningRangeBreakout

IST = ZoneInfo("Asia/Kolkata")


def _parse_hhmm_minutes(hhmm: str) -> int:
    hh, mm = str(hhmm).strip().split(":", 1)
    return int(hh) * 60 + int(mm)


def _to_ist_datetime(ts: Any) -> datetime:
    if isinstance(ts, pd.Timestamp):
        if ts.tzinfo is None:
            return ts.tz_localize(IST).to_pydatetime()
        return ts.tz_convert(IST).to_pydatetime()
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            return ts.replace(tzinfo=IST)
        return ts.astimezone(IST)
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize(IST)
    else:
        parsed = parsed.tz_convert(IST)
    return parsed.to_pydatetime()


@dataclass(frozen=True)
class ScalpLifecycleConfig:
    """Single source of truth for 30-minute scalp clocks and risk limits."""

    signal_ttl_bars: int = 1
    entry_timeout_min: float = 5.0
    max_position_age_min: float = 30.0
    max_hold_bars: int = 6
    hard_time_stop: bool = True
    max_total_idea_age_min: float = 35.0
    soft_time_stop_min: Optional[float] = 15.0
    mode: str = "dynamic"
    no_entry_before_ist: str = "09:20"
    no_entry_after_ist: str = "14:40"
    force_flat_at_ist: str = "15:10"
    max_open_positions: int = 1
    cooldown_bars_after_loss: int = 2
    cooldown_min_after_loss: float = 0.0
    max_per_sector: int = 0
    max_entries_per_day: int = 4
    max_consecutive_losses_per_day: int = 2
    daily_loss_limit_pct: float = 0.015
    daily_loss_limit_inr: Optional[float] = 1500.0

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ScalpLifecycleConfig":
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in dict(raw).items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: Path) -> "ScalpLifecycleConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        merged: Dict[str, Any] = {}
        merged.update(data.get("lifecycle") or {})
        merged.update({k: v for k, v in (data.get("risk") or {}).items() if k in {f.name for f in fields(cls)}})
        return cls.from_mapping(merged)


class DayRiskGuard:
    """Shared intraday churn & daily-loss kill-switch on one equity base."""

    def __init__(self, cfg: ScalpLifecycleConfig, initial_equity: float = 100_000.0) -> None:
        self.cfg = cfg
        self.equity = float(initial_equity)
        self._cur_day: Optional[date] = None
        self._open_symbols: Set[str] = set()
        self._entries_per_symbol: Dict[str, int] = {}
        self._consec_losses: int = 0
        self._day_pnl: float = 0.0
        self._last_stop_bar: Optional[int] = None
        self._last_stop_ts: Dict[str, datetime] = {}
        self._open_sectors: Dict[str, str] = {}

    def _roll_day(self, ts: Any) -> date:
        d = _to_ist_datetime(ts).date()
        if self._cur_day != d:
            self._cur_day = d
            self._open_symbols.clear()
            self._entries_per_symbol.clear()
            self._consec_losses = 0
            self._day_pnl = 0.0
            self._last_stop_bar = None
            self._last_stop_ts.clear()
            self._open_sectors.clear()
        return d

    def can_enter(
        self,
        ts: Any,
        symbol: str,
        *,
        bar_index: Optional[int] = None,
        sector: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        self._roll_day(ts)
        sym = str(symbol).upper()

        if len(self._open_symbols) >= max(1, int(self.cfg.max_open_positions)):
            return False, "max_open_positions"

        sec = str(sector).strip().upper() if sector else ""
        if sec and self.cfg.max_per_sector > 0:
            sec_open = sum(1 for s in self._open_symbols if self._open_sectors.get(s) == sec)
            if sec_open >= int(self.cfg.max_per_sector):
                return False, "max_per_sector"

        if self.cfg.daily_loss_limit_pct > 0 and self._day_pnl <= -abs(self.equity * self.cfg.daily_loss_limit_pct):
            return False, "daily_loss_limit"
        if (
            self.cfg.daily_loss_limit_inr is not None
            and self.cfg.daily_loss_limit_inr > 0
            and self._day_pnl <= -abs(self.cfg.daily_loss_limit_inr)
        ):
            return False, "daily_loss_limit"

        if (
            self.cfg.max_consecutive_losses_per_day > 0
            and self._consec_losses >= self.cfg.max_consecutive_losses_per_day
        ):
            return False, "max_consecutive_losses"

        if (
            self.cfg.max_entries_per_day > 0
            and self._entries_per_symbol.get(sym, 0) >= self.cfg.max_entries_per_day
        ):
            return False, "max_entries_per_day"

        if (
            self.cfg.cooldown_min_after_loss > 0
            and sym in self._last_stop_ts
        ):
            elapsed_min = (_to_ist_datetime(ts) - self._last_stop_ts[sym]).total_seconds() / 60.0
            if elapsed_min < float(self.cfg.cooldown_min_after_loss):
                return False, "cooldown_time"

        if (
            bar_index is not None
            and self._last_stop_bar is not None
            and self.cfg.cooldown_bars_after_loss > 0
            and (bar_index - self._last_stop_bar) < self.cfg.cooldown_bars_after_loss
        ):
            return False, "cooldown"

        return True, None

    def on_entry(self, ts: Any, symbol: str, *, sector: Optional[str] = None) -> None:
        self._roll_day(ts)
        sym = str(symbol).upper()
        self._open_symbols.add(sym)
        if sector:
            self._open_sectors[sym] = str(sector).strip().upper()
        self._entries_per_symbol[sym] = self._entries_per_symbol.get(sym, 0) + 1

    def on_exit(
        self,
        ts: Any,
        symbol: str,
        *,
        pnl: float,
        is_stop: bool,
        bar_index: Optional[int] = None,
    ) -> None:
        self._roll_day(ts)
        sym = str(symbol).upper()
        self._open_symbols.discard(sym)
        self._open_sectors.pop(sym, None)
        self._day_pnl += float(pnl)
        self.equity += float(pnl)
        if float(pnl) < 0:
            self._consec_losses += 1
        elif float(pnl) > 0:
            self._consec_losses = 0
        if is_stop:
            self._last_stop_ts[sym] = _to_ist_datetime(ts)
            if bar_index is not None:
                self._last_stop_bar = int(bar_index)


def ist_session_dates(index: pd.DatetimeIndex, tz: ZoneInfo = IST) -> pd.Series:
    """Return IST calendar date per bar without peeking at future bars."""
    idx_ist = index.tz_convert(tz) if index.tz is not None else index.tz_localize(tz)
    return pd.Series(idx_ist.date, index=index)


def ist_window_mask(
    index: pd.DatetimeIndex,
    *,
    morning_start: str = "09:20",
    morning_end: str = "11:30",
    afternoon_start: str = "13:15",
    afternoon_end: str = "14:40",
    allow_midday: bool = False,
    tz: ZoneInfo = IST,
) -> pd.Series:
    """Boolean mask selecting active IST scalping windows."""
    idx_ist = index.tz_convert(tz) if index.tz is not None else index.tz_localize(tz)
    tod_min = pd.Series(idx_ist.hour * 60 + idx_ist.minute, index=index)
    m_lo = _parse_hhmm_minutes(morning_start)
    m_hi = _parse_hhmm_minutes(morning_end)
    a_lo = _parse_hhmm_minutes(afternoon_start)
    a_hi = _parse_hhmm_minutes(afternoon_end)
    if allow_midday:
        return (tod_min >= m_lo) & (tod_min < a_hi)
    return ((tod_min >= m_lo) & (tod_min < m_hi)) | ((tod_min >= a_lo) & (tod_min < a_hi))


def session_vwap_or_twap(
    df: pd.DataFrame,
    *,
    tz: ZoneInfo = IST,
) -> Tuple[pd.Series, pd.Series]:
    """Causal IST-session VWAP with automatic TWAP fallback when volume == 0.

    Returns ``(anchor_series, mode_series)`` where ``mode_series`` entries are
    ``"vwap"`` when cumulative session volume > 0 and ``"twap"`` otherwise.
    Resets strictly on each IST session date change (e.g. 09:15 IST).
    """
    if df.empty:
        empty_f = pd.Series(dtype="float64", index=df.index)
        empty_s = pd.Series(dtype="object", index=df.index)
        return empty_f, empty_s

    tp = (df["high"].astype(float) + df["low"].astype(float) + df["close"].astype(float)) / 3.0
    vol = df["volume"].fillna(0.0).astype(float) if "volume" in df else pd.Series(0.0, index=df.index)
    days = ist_session_dates(df.index, tz=tz)
    grp = (days != days.shift(1)).fillna(True).cumsum()

    cum_pv = (tp * vol).groupby(grp).cumsum()
    cum_v = vol.groupby(grp).cumsum()
    cum_tp = tp.groupby(grp).cumsum()
    bar_n = pd.Series(1.0, index=df.index).groupby(grp).cumsum()

    vwap_val = cum_pv / cum_v.replace(0.0, np.nan)
    twap_val = cum_tp / bar_n
    has_vol = cum_v > 0.0
    anchor = vwap_val.where(has_vol, twap_val).rename("vwap_twap")
    mode = pd.Series(np.where(has_vol.to_numpy(), "vwap", "twap"), index=df.index, name="vwap_mode")
    return anchor, mode


def _prior_session_pdh_pdl(df: pd.DataFrame, tz: ZoneInfo = IST) -> Tuple[pd.Series, pd.Series]:
    """Causal prior-session high/low computed strictly from completed prior IST days."""
    days = ist_session_dates(df.index, tz=tz)
    pdh = np.full(len(df), np.nan, dtype="float64")
    pdl = np.full(len(df), np.nan, dtype="float64")
    hi_arr = df["high"].to_numpy(dtype="float64")
    lo_arr = df["low"].to_numpy(dtype="float64")
    day_arr = days.to_numpy()

    prev_hi = np.nan
    prev_lo = np.nan
    cur_hi = hi_arr[0] if len(df) else np.nan
    cur_lo = lo_arr[0] if len(df) else np.nan
    for i in range(len(df)):
        if i > 0 and day_arr[i] != day_arr[i - 1]:
            prev_hi, prev_lo = cur_hi, cur_lo
            cur_hi, cur_lo = hi_arr[i], lo_arr[i]
        else:
            cur_hi = max(cur_hi, hi_arr[i]) if np.isfinite(cur_hi) else hi_arr[i]
            cur_lo = min(cur_lo, lo_arr[i]) if np.isfinite(cur_lo) else lo_arr[i]
        pdh[i] = prev_hi
        pdl[i] = prev_lo
    return pd.Series(pdh, index=df.index), pd.Series(pdl, index=df.index)


def _scalp_context(
    df: pd.DataFrame,
    bias: Optional[pd.DataFrame],
    *,
    atr_period: int,
    min_atr_pct: float,
    allow_midday: bool,
    use_bias: bool,
    bias_ema: int,
    bias_mode: str,
    min_atr_pctile: Optional[float] = None,
    atr_pctile_window: int = 60,
    require_vwap_volume: bool = False,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    atr_s = atr(df, atr_period)
    apct = atr_pct(df, atr_period)
    vol_ok = (apct >= float(min_atr_pct)) if (min_atr_pct and min_atr_pct > 0) else pd.Series(True, index=df.index)
    if min_atr_pctile is not None and 0.0 < float(min_atr_pctile) < 1.0:
        w = max(15, int(atr_pctile_window))
        pct_thresh = apct.shift(1).rolling(w, min_periods=max(10, w // 2)).quantile(float(min_atr_pctile))
        vol_ok = vol_ok & (pct_thresh.isna() | (apct >= pct_thresh))
    if require_vwap_volume:
        _, vmode = session_vwap_or_twap(df)
        vol_ok = vol_ok & (vmode == "vwap")
    win_ok = ist_window_mask(df.index, allow_midday=allow_midday)
    if use_bias and bias is not None and not bias.empty:
        b_dir = trend_filter(
            df, bias, int(bias_ema), 14, 18.0, mode=str(bias_mode), slope_lookback=5,
        )
    else:
        b_dir = pd.Series(0, index=df.index, dtype="int64")
    return atr_s, win_ok.fillna(False), vol_ok.fillna(False), b_dir


def _build_signal_frame(
    df: pd.DataFrame,
    long_cond: pd.Series,
    short_cond: pd.Series,
    long_stop: pd.Series,
    short_stop: pd.Series,
    r_multiple: float,
    tag_name: str,
) -> pd.DataFrame:
    out = blank_signals(df)
    c = df["close"].astype(float)
    l_ok = long_cond.fillna(False) & long_stop.notna() & (long_stop < c)
    s_ok = short_cond.fillna(False) & short_stop.notna() & (short_stop > c) & (~l_ok)

    sig = np.zeros(len(df), dtype="float64")
    stp = np.full(len(df), np.nan, dtype="float64")
    tgt = np.full(len(df), np.nan, dtype="float64")
    tags = [""] * len(df)

    l_idx = np.flatnonzero(l_ok.to_numpy())
    s_idx = np.flatnonzero(s_ok.to_numpy())
    c_arr = c.to_numpy()
    ls_arr = long_stop.to_numpy(dtype="float64")
    ss_arr = short_stop.to_numpy(dtype="float64")

    for i in l_idx:
        sig[i] = 1.0
        stp[i] = ls_arr[i]
        tgt[i] = c_arr[i] + float(r_multiple) * (c_arr[i] - ls_arr[i])
        tags[i] = tag_name
    for i in s_idx:
        sig[i] = -1.0
        stp[i] = ss_arr[i]
        tgt[i] = c_arr[i] - float(r_multiple) * (ss_arr[i] - c_arr[i])
        tags[i] = tag_name

    out["signal"] = sig
    out["stop"] = stp
    out["target"] = tgt
    out["tag"] = tags
    return out


@register("scalp_vwap_pullback")
class ScalpVwapPullback(Strategy):
    """Causal IST-session VWAP/TWAP + fast/slow EMA pullback scalper (30m hold)."""

    defaults: Dict[str, Any] = {
        "ema_fast": 9,
        "ema_slow": 21,
        "atr_period": 14,
        "min_atr_pct": 0.0005,
        "min_atr_pctile": None,
        "atr_pctile_window": 60,
        "require_vwap_volume": False,
        "stop_buffer_atr": 0.25,
        "r_multiple": 2.0,
        "use_bias": True,
        "bias_ema": 50,
        "bias_mode": "ema_slope",
        "allow_midday": False,
        "max_bars_in_trade": 6,
    }

    def signals(self, df: pd.DataFrame, bias: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if df.empty or len(df) < 30:
            return blank_signals(df)
        p = self.params
        atr_s, win_ok, vol_ok, b_dir = _scalp_context(
            df, bias, atr_period=p["atr_period"], min_atr_pct=p["min_atr_pct"],
            allow_midday=p["allow_midday"], use_bias=p["use_bias"],
            bias_ema=p["bias_ema"], bias_mode=p["bias_mode"],
            min_atr_pctile=p.get("min_atr_pctile"),
            atr_pctile_window=int(p.get("atr_pctile_window", 60)),
            require_vwap_volume=bool(p.get("require_vwap_volume", False)),
        )
        anchor, _ = session_vwap_or_twap(df)
        ef = ema(df["close"], int(p["ema_fast"]))
        es = ema(df["close"], int(p["ema_slow"]))
        c, o, h, l = df["close"], df["open"], df["high"], df["low"]

        l_zone = np.minimum(ef, anchor) - 0.2 * atr_s
        l_touch = ((l <= ef + 0.1 * atr_s) | (l.shift(1) <= ef.shift(1) + 0.1 * atr_s)) & (l >= l_zone)
        long_cond = (
            win_ok & vol_ok & ((b_dir >= 0) if p["use_bias"] else True)
            & (ef > es) & (c > anchor) & (c > es) & l_touch & (c > ef) & (c > o)
        )

        s_zone = np.maximum(ef, anchor) + 0.2 * atr_s
        s_touch = ((h >= ef - 0.1 * atr_s) | (h.shift(1) >= ef.shift(1) - 0.1 * atr_s)) & (h <= s_zone)
        short_cond = (
            win_ok & vol_ok & ((b_dir <= 0) if p["use_bias"] else True)
            & (ef < es) & (c < anchor) & (c < es) & s_touch & (c < ef) & (c < o)
        )
        l_stop = np.minimum(l, l.shift(1).fillna(l)) - float(p["stop_buffer_atr"]) * atr_s
        s_stop = np.maximum(h, h.shift(1).fillna(h)) + float(p["stop_buffer_atr"]) * atr_s
        return _build_signal_frame(df, long_cond, short_cond, l_stop, s_stop, p["r_multiple"], "VWAP_PULLBACK")


@register("scalp_sweep_reclaim")
class ScalpSweepReclaim(Strategy):
    """Causal intraday swing / prior-session PDH-PDL liquidity sweep & reclaim scalper."""

    defaults: Dict[str, Any] = {
        "sweep_lookback": 12,
        "sweep_window": 1,
        "atr_period": 14,
        "min_atr_pct": 0.0005,
        "min_atr_pctile": None,
        "atr_pctile_window": 60,
        "require_vwap_volume": False,
        "stop_buffer_atr": 0.20,
        "r_multiple": 2.0,
        "use_bias": True,
        "bias_ema": 50,
        "bias_mode": "ema_slope",
        "allow_midday": False,
        "max_bars_in_trade": 6,
    }

    def signals(self, df: pd.DataFrame, bias: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if df.empty or len(df) < 30:
            return blank_signals(df)
        p = self.params
        atr_s, win_ok, vol_ok, b_dir = _scalp_context(
            df, bias, atr_period=p["atr_period"], min_atr_pct=p["min_atr_pct"],
            allow_midday=p["allow_midday"], use_bias=p["use_bias"],
            bias_ema=p["bias_ema"], bias_mode=p["bias_mode"],
            min_atr_pctile=p.get("min_atr_pctile"),
            atr_pctile_window=int(p.get("atr_pctile_window", 60)),
            require_vwap_volume=bool(p.get("require_vwap_volume", False)),
        )
        lb = int(p["sweep_lookback"])
        sw_hi = df["high"].shift(1).rolling(lb, min_periods=lb).max()
        sw_lo = df["low"].shift(1).rolling(lb, min_periods=lb).min()
        pdh, pdl = _prior_session_pdh_pdl(df)

        c, h, l = df["close"], df["high"], df["low"]
        win = max(1, int(p["sweep_window"]))
        swept_lo_sw = l.rolling(win, min_periods=1).min() < sw_lo
        swept_lo_pdl = l.rolling(win, min_periods=1).min() < pdl
        reclaim_lo = (swept_lo_sw & (c > sw_lo)) | (swept_lo_pdl & (c > pdl))

        swept_hi_sw = h.rolling(win, min_periods=1).max() > sw_hi
        swept_hi_pdh = h.rolling(win, min_periods=1).max() > pdh
        reclaim_hi = (swept_hi_sw & (c < sw_hi)) | (swept_hi_pdh & (c < pdh))

        long_cond = win_ok & vol_ok & ((b_dir >= 0) if p["use_bias"] else True) & reclaim_lo
        short_cond = win_ok & vol_ok & ((b_dir <= 0) if p["use_bias"] else True) & reclaim_hi
        l_stop = l.rolling(win, min_periods=1).min() - float(p["stop_buffer_atr"]) * atr_s
        s_stop = h.rolling(win, min_periods=1).max() + float(p["stop_buffer_atr"]) * atr_s
        return _build_signal_frame(df, long_cond, short_cond, l_stop, s_stop, p["r_multiple"], "SWEEP_RECLAIM")


@register("scalp_bb_squeeze")
class ScalpBbSqueeze(Strategy):
    """Volatility squeeze breakout scalper with RSI momentum confirmation."""

    defaults: Dict[str, Any] = {
        "bb_period": 20,
        "bb_std": 2.0,
        "squeeze_lookback": 60,
        "squeeze_pctile": 0.30,
        "rsi_period": 14,
        "rsi_long_min": 55.0,
        "rsi_short_max": 45.0,
        "atr_period": 14,
        "min_atr_pct": 0.0005,
        "min_atr_pctile": None,
        "atr_pctile_window": 60,
        "require_vwap_volume": False,
        "r_multiple": 2.2,
        "use_bias": True,
        "bias_ema": 50,
        "bias_mode": "ema_slope",
        "allow_midday": False,
        "max_bars_in_trade": 6,
    }

    def signals(self, df: pd.DataFrame, bias: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if df.empty or len(df) < 40:
            return blank_signals(df)
        p = self.params
        atr_s, win_ok, vol_ok, b_dir = _scalp_context(
            df, bias, atr_period=p["atr_period"], min_atr_pct=p["min_atr_pct"],
            allow_midday=p["allow_midday"], use_bias=p["use_bias"],
            bias_ema=p["bias_ema"], bias_mode=p["bias_mode"],
            min_atr_pctile=p.get("min_atr_pctile"),
            atr_pctile_window=int(p.get("atr_pctile_window", 60)),
            require_vwap_volume=bool(p.get("require_vwap_volume", False)),
        )
        bb = bollinger(df, int(p["bb_period"]), float(p["bb_std"]))
        sq_thresh = bb["bb_width"].shift(1).rolling(
            int(p["squeeze_lookback"]), min_periods=max(20, int(p["squeeze_lookback"]) // 2),
        ).quantile(float(p["squeeze_pctile"]))
        in_squeeze_prev = bb["bb_width"].shift(1) <= sq_thresh

        rsi_s = rsi(df, int(p["rsi_period"]))
        bar_rng = df["high"] - df["low"]
        exp_bar = bar_rng > atr_s
        c = df["close"]

        long_cond = (
            win_ok & vol_ok & ((b_dir >= 0) if p["use_bias"] else True)
            & in_squeeze_prev & exp_bar & (c > bb["bb_upper"]) & (rsi_s > float(p["rsi_long_min"]))
        )
        short_cond = (
            win_ok & vol_ok & ((b_dir <= 0) if p["use_bias"] else True)
            & in_squeeze_prev & exp_bar & (c < bb["bb_lower"]) & (rsi_s < float(p["rsi_short_max"]))
        )
        # Tighter of BB_mid vs 1.0*ATR stop, clamped away from entry by min 0.05%
        l_stop = np.maximum(bb["bb_mid"], c - atr_s)
        l_stop = np.minimum(l_stop, c * 0.9995)
        s_stop = np.minimum(bb["bb_mid"], c + atr_s)
        s_stop = np.maximum(s_stop, c * 1.0005)
        return _build_signal_frame(df, long_cond, short_cond, l_stop, s_stop, p["r_multiple"], "BB_SQUEEZE")


@register("scalp_orb_30m")
class ScalpOrb30m(Strategy):
    """True morning Opening Range Breakout constrained to 30-min max hold (tag=ORB_30M)."""

    defaults: Dict[str, Any] = {
        "range_bars": 3,
        "atr_period": 14,
        "stop_buffer_atr": 0.0,
        "exit_tod": "15:10",
        "session_tz": "Asia/Kolkata",
        "allow_short": True,
        "max_bars_in_trade": 6,
        "confirm_close": True,
        "max_entry_tod": "11:30",
        "min_range_pct": 0.0025,
        "max_range_atr": 1.5,
        "max_chase_ratio": 0.75,
        "stop_mode": "midpoint_on_wide",
        "wide_range_pct": 0.015,
        "r_multiple": 2.0,
        "use_bias": True,
        "bias_ema": 50,
        "bias_mode": "ema_slope",
    }

    def signals(self, df: pd.DataFrame, bias: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        orb = OpeningRangeBreakout(dict(self.params))
        out = orb.signals(df, bias)
        if "signal" in out and not out.empty:
            fired = out["signal"].fillna(0.0) != 0.0
            out.loc[fired, "tag"] = "ORB_30M"
        return out
