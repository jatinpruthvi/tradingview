"""Tests for the Black-Scholes option-buying simulator."""
import numpy as np
import pandas as pd
import pytest

from tvlab.backtest.option_costs import ChargesConfig, CostCalculator, size_option_lots
from tvlab.backtest.options_sim import (
    OptionSimConfig,
    bs_delta,
    bs_implied_vol,
    bs_price,
    causal_prev_delivery,
    causal_session_rv,
    run_option_study,
    simulate_options,
    strike_for_delta,
)
from tvlab.config import load_config
from tvlab.strategy import get
from tvlab.strategy.base import blank_signals


def _sessions(n_sessions=8, bars=75, step_per_bar=0.0, start="2026-01-05"):
    idx = []
    rows = []
    for d in pd.bdate_range(start, periods=n_sessions):
        base = d + pd.Timedelta(hours=9, minutes=15)
        for b in range(bars):
            idx.append(base + pd.Timedelta(minutes=5 * b))
            if b < 3:
                o = c = 1000.0
                hi, lo = 1005.0, 995.0
            else:
                c = 1000.0 + (b - 2) * step_per_bar
                o = c - step_per_bar
                hi = max(o, c) + (6.0 if b == 3 and step_per_bar > 0 else 0.5)
                lo = min(o, c) - 0.5
            rows.append({"open": o, "high": hi, "low": lo, "close": c, "volume": 10_000.0})
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx))


def test_black_scholes_put_call_parity_and_delta_strike_solver():
    s, k, t, vol, r = 25_000.0, 25_200.0, 7.0 / 365.0, 0.16, 0.065
    call = bs_price(s, k, t, vol, side=1, rate=r)
    put = bs_price(s, k, t, vol, side=-1, rate=r)
    assert call - put == pytest.approx(s - k * np.exp(-r * t), rel=1e-6)

    for tgt in (0.30, 0.50, 0.65):
        kc = strike_for_delta(s, t, vol, tgt, side=1, rate=r)
        assert bs_delta(s, kc, t, vol, side=1, rate=r) == pytest.approx(tgt, abs=1e-6)
        kp = strike_for_delta(s, t, vol, tgt, side=-1, rate=r)
        assert abs(bs_delta(s, kp, t, vol, side=-1, rate=r)) == pytest.approx(tgt, abs=1e-6)


def test_causal_rv_only_uses_prior_completed_sessions():
    df = _sessions(n_sessions=6, bars=10, step_per_bar=0.0)
    rv_before = causal_session_rv(df)
    # Shock the final session massively; all prior sessions must remain bit-identical
    df_shock = df.copy()
    df_shock.iloc[-1, df_shock.columns.get_loc("close")] = 1500.0
    rv_after = causal_session_rv(df_shock)
    assert np.array_equal(rv_before[:-10], rv_after[:-10])


def test_flat_underlying_loses_theta_and_spread():
    df = _sessions(n_sessions=3, bars=20, step_per_bar=0.0)
    sig = blank_signals(df)
    sig.iloc[5, sig.columns.get_loc("signal")] = 1.0
    sig.iloc[5, sig.columns.get_loc("stop")] = 900.0
    cfg = load_config("indian_equities", "intraday")
    opt = OptionSimConfig(target_delta=0.50, dte_days=3.0, max_hold_bars=10)
    res = simulate_options(df, sig, cfg, opt, symbol="TEST")
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["exit_reason"] == "time_exit"
    assert res.trades.iloc[0]["pnl"] < 0


def test_fast_upward_orb_profits_for_call_buyer():
    df = _sessions(n_sessions=3, bars=20, step_per_bar=3.0)
    strat = get("orb")({"allow_short": True})
    sig = strat.signals(df)
    cfg = load_config("indian_equities", "intraday")
    opt = OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=12,
                          premium_target_mult=2.0)
    res = simulate_options(df, sig, cfg, opt, symbol="TEST")
    assert len(res.trades) == 3
    assert (res.trades["option_type"] == "CE").all()
    assert res.trades["pnl"].sum() > 0


def test_run_option_study_on_synthetic_intraday():
    cfg = load_config("indian_equities", "intraday").merge({
        "strategy.name": "orb",
        "data.synthetic_bars": 800,
    })
    df = run_option_study(cfg, symbols=["RELIANCE.NS", "HDFCBANK.NS"])
    assert not df.empty
    assert set(["atm_7dte_60m", "itm65_7dte_60m", "otm30_7dte_60m"]).issubset(set(df["config"]))


def test_bs_implied_vol_roundtrip_and_bounds():
    s, k, t, r = 1000.0, 990.0, 14.0 / 365.0, 0.065
    for side in (1, -1):
        for sigma in (0.16, 0.28, 0.55):
            px = bs_price(s, k, t, sigma, side=side, rate=r)
            solved = bs_implied_vol(px, s, k, t, side=side, rate=r)
            assert solved == pytest.approx(sigma, abs=1e-4)
        assert bs_implied_vol(0.0, s, k, t, side=side, rate=r) is None
        assert bs_implied_vol(s + 100.0, s, k, t, side=side, rate=r) is None
    # Below discounted intrinsic for ITM call (s=1000, k=990 -> intrinsic > 10)
    assert bs_implied_vol(5.0, s, k, t, side=1, rate=r) is None


def test_causal_prev_delivery_uses_prior_session_only():
    df = _sessions(n_sessions=6, bars=10, step_per_bar=2.0)
    days = pd.bdate_range("2026-01-05", periods=6) + pd.Timedelta(hours=9, minutes=15)
    daily = pd.DataFrame({
        "open": 1000.0,
        "high": 1010.0,
        "low": 990.0,
        "close": 1005.0,
        "volume": 1000.0,
        "_delivery_pct": [65.0, 40.0, 70.0, 35.0, 60.0, 20.0],
    }, index=days)

    p1, _ = causal_prev_delivery(df, daily_df=daily)
    assert np.isnan(p1[:10]).all()
    assert np.allclose(p1[10:20], 65.0)
    assert np.allclose(p1[20:30], 40.0)

    daily_shock = daily.copy()
    daily_shock.iloc[-1, daily_shock.columns.get_loc("_delivery_pct")] = 99.0
    p2, _ = causal_prev_delivery(df, daily_df=daily_shock)
    assert np.array_equal(p1, p2, equal_nan=True)

    sig = blank_signals(df)
    sig.iloc[15, sig.columns.get_loc("signal")] = 1.0  # session index 1 -> prev deliv = 65%
    sig.iloc[15, sig.columns.get_loc("stop")] = 990.0
    sig.iloc[25, sig.columns.get_loc("signal")] = 1.0  # session index 2 -> prev deliv = 40%
    sig.iloc[25, sig.columns.get_loc("stop")] = 990.0
    cfg = load_config("indian_equities", "intraday")
    opt = OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=4, max_prev_delivery_pct=50.0)
    res = simulate_options(df, sig, cfg, opt, symbol="TEST", daily_df=daily)
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["prev_delivery_pct"] == pytest.approx(40.0)
    assert res.skipped.get("high_delivery_pct") == 1


def test_asymmetric_losing_time_stop_cuts_losers_early():
    df = _sessions(n_sessions=2, bars=25, step_per_bar=0.0)
    sig = blank_signals(df)
    sig.iloc[3, sig.columns.get_loc("signal")] = 1.0
    sig.iloc[3, sig.columns.get_loc("stop")] = 900.0
    cfg = load_config("indian_equities", "intraday")
    opt = OptionSimConfig(
        target_delta=0.50, dte_days=3.0, max_hold_bars=20, losing_time_stop_fraction=0.40,
    )
    res = simulate_options(df, sig, cfg, opt, symbol="TEST")
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["exit_reason"] == "losing_time_stop"
    assert res.trades.iloc[0]["bars_held"] == 8


def test_rupee_costs_and_discrete_lot_sizing():
    calc = CostCalculator(ChargesConfig())
    bd = calc.round_trip_cost(buy_value=25_000.0, sell_value=30_000.0)
    assert bd.brokerage == pytest.approx(40.0)
    assert bd.gst == pytest.approx(7.2)
    assert bd.total > 47.2

    bad_stop = size_option_lots(
        equity=100_000.0, entry_premium=2.0, premium_stop_pct=0.20, max_premium_pct=0.05,
        risk_per_trade=0.01, lot_size=100, spread_points=0.5, tick_size=0.05,
    )
    assert bad_stop.viable is False
    assert "stop_inside_spread" in bad_stop.reason

    df = _sessions(n_sessions=3, bars=20, step_per_bar=3.0)
    strat = get("orb")({"allow_short": True})
    sig = strat.signals(df)
    cfg = load_config("indian_equities", "intraday")
    opt = OptionSimConfig(
        target_delta=0.65, dte_days=7.0, max_hold_bars=12,
        lot_size=25, discrete_lots=True, use_rupee_costs=True,
    )
    res = simulate_options(df, sig, cfg, opt, symbol="TEST")
    assert not res.trades.empty
    assert (res.trades["units"] % 25 == 0).all()
    assert (res.trades["fees"] > 45.0).all()


def test_causal_rv20_band_filters_out_low_and_high_vol_regimes():
    df = _sessions(n_sessions=3, bars=20, step_per_bar=3.0)
    strat = get("orb")({"allow_short": True, "stop_mode": "midpoint"})
    sig = strat.signals(df)
    cfg = load_config("indian_equities", "intraday")

    # Fallback causal RV on <4 sessions is 18.0%; require min 25% -> all entries skipped as low_rv20
    low_skip = simulate_options(df, sig, cfg, OptionSimConfig(min_rv20_pct=25.0), symbol="TEST")
    assert low_skip.trades.empty
    assert low_skip.skipped.get("low_rv20", 0) >= 1

    # Cap at 15% -> 18% entries skipped as high_rv20
    high_skip = simulate_options(df, sig, cfg, OptionSimConfig(max_rv20_pct=15.0), symbol="TEST")
    assert high_skip.trades.empty
    assert high_skip.skipped.get("high_rv20", 0) >= 1
