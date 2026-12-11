"""Tests for 30-min NSE index scalping helpers, DayRiskGuard, and strategies."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from tvlab.strategy.scalp import (
    DayRiskGuard,
    ScalpLifecycleConfig,
    ist_window_mask,
    session_vwap_or_twap,
)
from tvlab.validation.lookahead import check_function

IST = ZoneInfo("Asia/Kolkata")


def test_session_vwap_or_twap_resets_at_0915_ist_and_is_causal():
    # Two IST days (26 bars each = 52 bars total so lookahead cuts >= 40 exercise both days)
    d1 = pd.date_range("2026-12-08 09:15", periods=26, freq="5min", tz=IST)
    d2 = pd.date_range("2026-12-09 09:15", periods=26, freq="5min", tz=IST)
    idx = d1.append(d2)
    closes = [100.0 + i for i in range(26)] + [200.0 + i for i in range(26)]
    df_zero = pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [0.0] * 52,
        },
        index=idx,
    )

    anchor, mode = session_vwap_or_twap(df_zero)
    assert (mode == "twap").all()
    # First bar of Day 2 must reset cleanly to 200.0 (not contaminated by Day 1 100..125)
    assert anchor.iloc[26] == pytest.approx(200.0)
    assert anchor.iloc[27] == pytest.approx(200.5)
    # Causal check: prefix values are bit-identical
    rep = check_function(
        lambda x: session_vwap_or_twap(x)[0].to_frame("anchor"),
        df_zero,
        cuts=[42, 48],
    )
    assert rep.ok, rep.detail

    # Non-zero volume switches cleanly to VWAP
    df_vol = df_zero.copy()
    df_vol["volume"] = [100.0, 300.0] * 26
    anchor_v, mode_v = session_vwap_or_twap(df_vol)
    assert (mode_v == "vwap").all()
    assert anchor_v.iloc[1] == pytest.approx((100.0 * 100.0 + 101.0 * 300.0) / 400.0)

    # IST active window mask blocks midday dead zone (11:30..13:14) and after 14:40
    mask = ist_window_mask(idx)
    assert bool(mask.iloc[0]) is False   # 09:15 (< 09:20)
    assert bool(mask.iloc[1]) is True    # 09:20
    assert bool(mask.iloc[25]) is True   # 11:20


def test_day_risk_guard_enforces_single_open_cooldown_max_entries_and_daily_loss():
    lc = ScalpLifecycleConfig(
        max_open_positions=1,
        cooldown_bars_after_loss=2,
        max_entries_per_day=3,
        max_consecutive_losses_per_day=2,
        daily_loss_limit_pct=0.015,
        daily_loss_limit_inr=1500.0,
    )
    g = DayRiskGuard(lc, initial_equity=100_000.0)
    t0 = datetime(2026, 12, 8, 9, 30, tzinfo=IST)

    ok, _ = g.can_enter(t0, "NIFTY", bar_index=1)
    assert ok is True
    g.on_entry(t0, "NIFTY")
    # Second simultaneous position on BANKNIFTY blocked by max_open_positions=1
    ok2, r2 = g.can_enter(t0, "BANKNIFTY", bar_index=1)
    assert ok2 is False and r2 == "max_open_positions"

    # Stop-out at bar 2 triggers 2-bar cooldown (bar 3 blocked, bar 4 allowed)
    g.on_exit(t0, "NIFTY", pnl=-600.0, is_stop=True, bar_index=2)
    ok3, r3 = g.can_enter(t0, "BANKNIFTY", bar_index=3)
    assert ok3 is False and r3 == "cooldown"
    ok4, _ = g.can_enter(t0, "BANKNIFTY", bar_index=4)
    assert ok4 is True

    # Second consecutive stop-out (-950 -> total -1550 > 1500) trips daily loss & consecutive loss lock
    g.on_entry(t0, "BANKNIFTY")
    g.on_exit(t0, "BANKNIFTY", pnl=-950.0, is_stop=True, bar_index=5)
    ok5, r5 = g.can_enter(t0, "NIFTY", bar_index=10)
    assert ok5 is False and r5 in ("daily_loss_limit", "max_consecutive_losses")

    # Resets cleanly next trading day
    t1 = datetime(2026, 12, 9, 9, 30, tzinfo=IST)
    ok_next, _ = g.can_enter(t1, "NIFTY", bar_index=20)
    assert ok_next is True


@pytest.mark.parametrize("name", [
    "scalp_vwap_pullback",
    "scalp_sweep_reclaim",
    "scalp_bb_squeeze",
    "scalp_orb_30m",
])
def test_scalp_strategies_registered_and_causal(name):
    from tvlab.indicators.technical import resample_ohlc
    from tvlab.strategy import get
    from tvlab.validation.lookahead import check_strategy

    # Deterministic 6-session 5m index frame (450 bars) with trend + swings + squeezes
    rng = np.random.default_rng(20261211)
    days = pd.bdate_range("2026-12-01", periods=6, tz=IST)
    parts = [pd.date_range(f"{d.date()} 09:15", periods=75, freq="5min", tz=IST) for d in days]
    idx = parts[0].append(parts[1:])
    steps = rng.normal(0.0001, 0.0018, size=len(idx))
    close = 25000.0 * np.exp(np.cumsum(steps))
    df = pd.DataFrame(
        {
            "open": np.roll(close, 1),
            "high": close * (1.0 + rng.uniform(0.0005, 0.0025, size=len(idx))),
            "low": close * (1.0 - rng.uniform(0.0005, 0.0025, size=len(idx))),
            "close": close,
            "volume": np.zeros(len(idx)),  # forces TWAP fallback
        },
        index=idx,
    )
    df.iloc[0, df.columns.get_loc("open")] = 25000.0
    bias_1h = resample_ohlc(df, "1h")

    strat = get(name)()
    sig = strat.signals(df, bias_1h)
    assert {"signal", "stop", "target", "tag"}.issubset(sig.columns)
    assert strat.defaults["max_bars_in_trade"] == 6

    rep = check_strategy(strat, df, bias=bias_1h)
    assert rep.ok, f"{name} leaked: {rep.detail}"

    if name == "scalp_orb_30m":
        fired = sig[sig["signal"] != 0]
        if not fired.empty:
            assert (fired["tag"] == "ORB_30M").all()
