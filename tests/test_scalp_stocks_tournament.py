"""Tests for Phase-1 multi-stock 30m scalp tournament, portfolio risk, and vol/cost gates."""
from __future__ import annotations

from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from scripts.scalp_tournament import run_scalp_tournament
from tvlab.backtest.options_sim import OptionSimConfig, simulate_options
from tvlab.config import load_config
from tvlab.strategy import get
from tvlab.strategy.scalp import DayRiskGuard, ScalpLifecycleConfig

IST = ZoneInfo("Asia/Kolkata")


def _synth_stock_bars(seed: int, base: float = 1000.0, volume: float = 15_000.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-11-02", periods=15, tz=IST)
    parts = [pd.date_range(f"{d.date()} 09:15", periods=75, freq="5min", tz=IST) for d in days]
    idx = parts[0].append(parts[1:])
    c = base * np.exp(np.cumsum(rng.normal(0.0, 0.0022, size=len(idx))))
    return pd.DataFrame(
        {
            "open": np.roll(c, 1),
            "high": c * 1.003,
            "low": c * 0.997,
            "close": c,
            "volume": np.full(len(idx), volume),
        },
        index=idx,
    )


def test_day_risk_guard_wall_clock_cooldown_and_sector_cap():
    lc = ScalpLifecycleConfig(
        max_open_positions=2,
        max_per_sector=1,
        cooldown_min_after_loss=10.0,
        max_entries_per_day=4,
    )
    g = DayRiskGuard(lc, initial_equity=200_000.0)
    t0 = pd.Timestamp("2026-12-11 09:30", tz=IST)
    ok, _ = g.can_enter(t0, "HDFCBANK", sector="BANKING")
    assert ok
    g.on_entry(t0, "HDFCBANK", sector="BANKING")

    # Same sector blocked while HDFCBANK is open, even though max_open_positions=2
    ok2, r2 = g.can_enter(t0 + pd.Timedelta(minutes=2), "ICICIBANK", sector="BANKING")
    assert not ok2 and r2 == "max_per_sector"

    # Different sector allowed
    ok3, _ = g.can_enter(t0 + pd.Timedelta(minutes=2), "RELIANCE", sector="ENERGY")
    assert ok3

    # Stop out HDFCBANK at 09:35 -> 10 min wall-clock cooldown on HDFCBANK until 09:45
    g.on_exit(t0 + pd.Timedelta(minutes=5), "HDFCBANK", pnl=-500.0, is_stop=True)
    ok4, r4 = g.can_enter(t0 + pd.Timedelta(minutes=10), "HDFCBANK", sector="BANKING")
    assert not ok4 and r4 == "cooldown_time"
    ok5, _ = g.can_enter(t0 + pd.Timedelta(minutes=16), "HDFCBANK", sector="BANKING")
    assert ok5


def test_scalp_strategy_require_vwap_volume_blocks_zero_volume_bars():
    df_zero = _synth_stock_bars(11, volume=0.0)
    df_vol = _synth_stock_bars(11, volume=20_000.0)

    s_req = get("scalp_vwap_pullback")({"require_vwap_volume": True})
    sig_zero = s_req.signals(df_zero)
    sig_vol = s_req.signals(df_vol)

    assert int((sig_zero["signal"] != 0).sum()) == 0
    assert int((sig_vol["signal"] != 0).sum()) > 0


def test_options_sim_cost_hurdle_and_spread_floor_sl():
    df = _synth_stock_bars(21, base=500.0, volume=20_000.0)
    # Tiny bar range -> tiny ATR, large spread -> fails min_edge_cost_mult=5.0
    df["high"] = df["close"] * 1.0002
    df["low"] = df["close"] * 0.9998
    sig = pd.DataFrame(
        {"signal": 0.0, "stop": np.nan, "target": np.nan},
        index=df.index,
    )
    sig.iloc[50, 0] = 1.0
    sig.iloc[50, 1] = float(df["close"].iloc[50]) * 0.99

    cfg = load_config("indian_equities", "intraday")
    ocfg = OptionSimConfig(
        dte_days=14.0,
        option_spread_bps=120.0,
        min_edge_cost_mult=5.0,
        max_hold_bars=6,
        max_hold_min=30.0,
        use_rupee_costs=True,
    )
    res = simulate_options(df, sig, cfg, ocfg, symbol="TEST", timeframe="5m")
    assert res.trades.empty
    assert res.skipped.get("cost_hurdle", 0) >= 1


def test_scalp_tournament_stocks_profile_runs_and_scores_concentration():
    bars = {
        "RELIANCE": _synth_stock_bars(101, base=1300.0),
        "HDFCBANK": _synth_stock_bars(102, base=1700.0),
        "TCS": _synth_stock_bars(103, base=3800.0),
    }
    scorecard, summary = run_scalp_tournament(
        bars_by_symbol=bars,
        profile="stocks",
        preset_path=Path("config/presets/indian_stocks_scalp_30m.yaml"),
        quick=True,
    )
    assert summary["profile"] == "stocks"
    assert summary["promotable"] is False
    assert not scorecard.empty
    assert "scalp_orb_30m" not in set(scorecard["strategy"])
    assert {"n_contributing_symbols", "max_symbol_pnl_share", "boot_prob_pos"}.issubset(scorecard.columns)
