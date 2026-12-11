"""Tests for the Black-Scholes option-buying simulator."""
import numpy as np
import pandas as pd
import pytest

from tvlab.backtest.option_costs import (
    ChargesConfig,
    CostCalculator,
    premium_stop_pct_for_delta,
    size_option_lots,
    vol_regime_size_multiplier,
)
from tvlab.backtest.options_sim import (
    OptionSimConfig,
    bs_delta,
    bs_greeks,
    bs_implied_vol,
    bs_price,
    causal_prev_delivery,
    causal_session_rv,
    run_option_study,
    rv_percentile,
    select_dte,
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


def test_select_dte_scales_with_stop_distance():
    # Wider stop -> more DTE needed for expected move to cover it (same vol, safety).
    tight = select_dte(1000.0, 5.0, 0.20, safety=1.5, min_dte=3.0, max_dte=21.0)
    wide = select_dte(1000.0, 20.0, 0.20, safety=1.5, min_dte=3.0, max_dte=21.0)
    assert wide > tight
    assert tight >= 3.0 and tight <= 21.0
    assert wide >= 3.0 and wide <= 21.0


def test_select_dte_clamps_to_bounds():
    hi = select_dte(1000.0, 200.0, 0.20, safety=1.5, min_dte=3.0, max_dte=21.0)
    lo = select_dte(1000.0, 0.05, 0.20, safety=1.5, min_dte=3.0, max_dte=21.0)
    assert hi == 21.0
    assert lo == 3.0


def test_dynamic_dte_resolves_from_stop_distance_not_fixed_grid():
    df = _sessions(n_sessions=3, bars=20, step_per_bar=3.0)
    strat = get("orb")({"allow_short": True})
    sig = strat.signals(df)
    cfg = load_config("indian_equities", "intraday")

    base = OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=12, dynamic_dte=True)
    r_a = simulate_options(df, sig, cfg, base, symbol="TEST")
    r_b = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=21.0, max_hold_bars=12, dynamic_dte=True),
        symbol="TEST",
    )
    assert not r_a.trades.empty
    assert not r_b.trades.empty
    # With dynamic_dte the config's dte_days is only a placeholder: the resolved
    # DTE comes from the stop distance, so identical inputs give identical tickets.
    assert r_a.trades.iloc[0]["strike"] == r_b.trades.iloc[0]["strike"]

    # Without dynamic_dte the fixed grid is honoured: same stop, different dte_days
    # -> different tickets (the flag is what switches the resolution on).
    fixed_a = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=21.0, max_hold_bars=12),
        symbol="TEST",
    )
    fixed_b = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=3.0, max_hold_bars=12),
        symbol="TEST",
    )
    # Without dynamic_dte the fixed grid is honoured: same stop, different dte_days
    # -> different tickets.
    assert fixed_a.trades.iloc[0]["strike"] != fixed_b.trades.iloc[0]["strike"]


def test_dynamic_dte_disabled_keeps_fixed_dte():
    df = _sessions(n_sessions=3, bars=20, step_per_bar=3.0)
    strat = get("orb")({"allow_short": True})
    sig = strat.signals(df)
    cfg = load_config("indian_equities", "intraday")
    fixed = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=12),
        symbol="TEST",
    )
    assert fixed.config.dynamic_dte is False
    assert (fixed.trades["strike"] > 0).all()


def test_premium_stop_pct_for_delta_is_moneyness_aware():
    # ref delta == base -> base fraction (delta-targeted ticket, no rescale needed)
    assert premium_stop_pct_for_delta(0.65, base_pct=0.40) == pytest.approx(0.40)
    # OTM (low delta) -> looser stop fraction to keep the spot-equivalent stop fixed
    assert premium_stop_pct_for_delta(0.30, base_pct=0.40) > 0.40
    # ITM (high delta) -> tighter stop fraction
    assert premium_stop_pct_for_delta(0.90, base_pct=0.40) < 0.40
    # Degenerate delta -> base
    assert premium_stop_pct_for_delta(0.0, base_pct=0.40) == pytest.approx(0.40)


def test_moneyness_aware_stop_flag_defaults_off_and_scales():
    base_cfg = OptionSimConfig(premium_stop_pct=0.40, target_delta=0.65)
    aff_cfg = OptionSimConfig(premium_stop_pct=0.40, target_delta=0.65, moneyness_aware_stop=True)
    assert base_cfg.moneyness_aware_stop is False
    assert aff_cfg.moneyness_aware_stop is True
    # With the flag off the flat fraction is used verbatim.
    from tvlab.screener.options_scan import OptionFilterConfig
    assert OptionFilterConfig().moneyness_aware_stop is False
    assert OptionFilterConfig(moneyness_aware_stop=True).moneyness_aware_stop is True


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


def test_rv_percentile_ranks_current_vol_in_trailing_history():
    hist = [0.10, 0.20, 0.30, 0.40, 0.50]
    assert rv_percentile(0.30, hist) == pytest.approx(0.60)  # at-or-below fraction
    assert rv_percentile(0.05, hist) == pytest.approx(0.0)
    assert rv_percentile(0.95, hist) == pytest.approx(1.0)
    # Ties count as "at or below": a constant-vol history always ranks at the top.
    assert rv_percentile(0.18, [0.18] * 6) == pytest.approx(1.0)


def test_rv_percentile_trims_the_most_recent_window_and_needs_warmup():
    # Chronological history (oldest first): the window must drop the old 9.0
    # shock, not keep the largest values after sorting.
    hist = [9.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    assert rv_percentile(0.45, hist, window=5) == pytest.approx(3.0 / 5.0)
    # Fewer than min_periods usable observations -> None (gate inert, not a veto).
    assert rv_percentile(0.20, [0.10, 0.20, 0.30, 0.40]) is None
    assert rv_percentile(0.20, []) is None
    # Zero/NaN entries are not observations; they neither rank nor count toward warmup.
    vals = [0.0, float("nan"), 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    assert rv_percentile(0.60, vals) == pytest.approx(1.0)


def test_max_rv_pctile_vetoes_expensive_vol_and_defaults_off():
    df = _sessions(n_sessions=8, bars=75, step_per_bar=0.0)
    sig = blank_signals(df)
    for bar in (6 * 75 + 10, 7 * 75 + 10):
        sig.iloc[bar, sig.columns.get_loc("signal")] = 1.0
        sig.iloc[bar, sig.columns.get_loc("stop")] = 900.0
    cfg = load_config("indian_equities", "intraday")

    # Flat closes -> every session's causal RV is the same fallback vol, so each
    # entry bar ranks at the 100th percentile of its own history.
    blocked = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=10, max_rv_pctile=0.50),
        symbol="TEST",
    )
    assert blocked.trades.empty
    assert blocked.skipped.get("high_rv_pctile", 0) == 2
    assert OptionSimConfig().max_rv_pctile is None  # default-off keeps baselines unchanged

    # A tolerant cap admits the same entries: the gate is a rank bound, not a veto.
    allowed = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=10, max_rv_pctile=1.0),
        symbol="TEST",
    )
    assert len(allowed.trades) == 2


def test_vol_regime_size_multiplier_maps_cheap_to_big_and_rich_to_small():
    # Percentile-rank scale (simulator): cheap rank 0 -> max size, rich 1 -> min.
    assert vol_regime_size_multiplier(0.0) == pytest.approx(1.5)
    assert vol_regime_size_multiplier(0.5) == pytest.approx(1.0)
    assert vol_regime_size_multiplier(1.0) == pytest.approx(0.5)
    # IV/RV anchors (live scan): 0.90 -> max, 1.05 -> min, outside clamped.
    assert vol_regime_size_multiplier(0.90, cheap_at=0.90, rich_at=1.05) == pytest.approx(1.5)
    assert vol_regime_size_multiplier(1.05, cheap_at=0.90, rich_at=1.05) == pytest.approx(0.5)
    assert vol_regime_size_multiplier(0.70, cheap_at=0.90, rich_at=1.05) == pytest.approx(1.5)
    assert vol_regime_size_multiplier(1.30, cheap_at=0.90, rich_at=1.05) == pytest.approx(0.5)
    # Missing / non-finite / degenerate anchors are neutral: never resize on no data.
    assert vol_regime_size_multiplier(None) == 1.0
    assert vol_regime_size_multiplier(float("nan")) == 1.0
    assert vol_regime_size_multiplier(0.5, cheap_at=1.0, rich_at=1.0) == 1.0


def test_vol_regime_sizing_scales_units_and_respects_premium_cap():
    df = _sessions(n_sessions=8, bars=75, step_per_bar=0.0)
    sig = blank_signals(df)
    sig.iloc[6 * 75 + 10, sig.columns.get_loc("signal")] = 1.0
    sig.iloc[6 * 75 + 10, sig.columns.get_loc("stop")] = 900.0
    cfg = load_config("indian_equities", "intraday")

    base = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=10),
        symbol="TEST",
    )
    sized = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=10, vol_regime_sizing=True),
        symbol="TEST",
    )
    assert len(base.trades) == len(sized.trades) == 1
    # Flat data -> the entry ranks at the top of its own vol history -> min size.
    assert sized.trades.iloc[0]["size_mult"] == pytest.approx(0.5)
    assert sized.trades.iloc[0]["units"] == pytest.approx(base.trades.iloc[0]["units"] * 0.5, rel=1e-9)

    # A huge size-up still cannot breach max_premium_pct: the premium cap binds.
    capped = simulate_options(
        df, sig, cfg,
        OptionSimConfig(
            target_delta=0.65, dte_days=7.0, max_hold_bars=10,
            max_premium_pct=0.01, vol_regime_sizing=True,
            vol_size_min=100.0, vol_size_max=100.0,
        ),
        symbol="TEST",
    )
    flat_cap = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=10, max_premium_pct=0.01),
        symbol="TEST",
    )
    assert len(capped.trades) == len(flat_cap.trades) == 1
    assert capped.trades.iloc[0]["units"] == pytest.approx(flat_cap.trades.iloc[0]["units"])
    assert OptionSimConfig().vol_regime_sizing is False


def test_max_entry_tod_cutoff_skips_late_signals_on_intraday_bars():
    df = _sessions(n_sessions=3, bars=75, step_per_bar=0.0)
    sig = blank_signals(df)
    for bar in (12, 60):  # 10:15 and 14:15 IST
        sig.iloc[bar, sig.columns.get_loc("signal")] = 1.0
        sig.iloc[bar, sig.columns.get_loc("stop")] = 900.0
    cfg = load_config("indian_equities", "intraday")

    base = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=10),
        symbol="TEST",
    )
    assert len(base.trades) == 2

    cut = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=10, max_entry_tod="13:00"),
        symbol="TEST",
    )
    assert len(cut.trades) == 1
    assert cut.trades.iloc[0]["entry_time"].hour == 10  # 10:15 signal -> 10:20 entry
    assert cut.skipped.get("late_entry_tod") == 1

    # A cutoff before every signal blocks all entries.
    early = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=10, max_entry_tod="10:00"),
        symbol="TEST",
    )
    assert early.trades.empty
    assert early.skipped.get("late_entry_tod") == 2


def test_max_entry_tod_ignores_daily_bars():
    idx = pd.bdate_range("2026-01-05", periods=6)
    df = pd.DataFrame({
        "open": 1000.0, "high": 1005.0, "low": 995.0, "close": 1000.0, "volume": 10_000.0,
    }, index=idx)
    sig = blank_signals(df)
    sig.iloc[2, sig.columns.get_loc("signal")] = 1.0
    sig.iloc[2, sig.columns.get_loc("stop")] = 900.0
    cfg = load_config("indian_equities", "intraday")
    res = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=2, max_entry_tod="11:00"),
        symbol="TEST", timeframe="1d",
    )
    assert len(res.trades) == 1
    assert "late_entry_tod" not in res.skipped


def test_avoid_expiry_weekday_skips_that_weekday_and_defaults_off():
    df = _sessions(n_sessions=2, bars=20, step_per_bar=0.0, start="2026-01-05")  # Mon, Tue
    sig = blank_signals(df)
    for bar in (10, 20 + 10):
        sig.iloc[bar, sig.columns.get_loc("signal")] = 1.0
        sig.iloc[bar, sig.columns.get_loc("stop")] = 900.0
    cfg = load_config("indian_equities", "intraday")

    base = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=3),
        symbol="TEST",
    )
    assert len(base.trades) == 2

    mon_off = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=3, avoid_expiry_weekday=0),
        symbol="TEST",
    )
    assert len(mon_off.trades) == 1
    assert mon_off.trades.iloc[0]["entry_time"].weekday() == 1  # Tuesday survived
    assert mon_off.skipped.get("expiry_weekday") == 1
    assert OptionSimConfig().avoid_expiry_weekday is None


def test_premium_stop_fill_worst_charges_the_intrabar_extreme():
    idx = pd.date_range("2026-01-05 09:15", periods=12, freq="5min")
    rows = []
    for i in range(12):
        if i < 3:
            o = c = 1000.0
            hi, lo = 1005.0, 995.0
        elif i == 3:
            o, c = 1000.0, 998.0
            hi, lo = 1002.0, 996.0
        elif i == 4:
            o, c = 998.0, 900.0
            hi, lo = 999.0, 890.0  # crash straight through the premium stop
        else:
            o = c = 900.0
            hi, lo = 905.0, 895.0
        rows.append({"open": o, "high": hi, "low": lo, "close": c, "volume": 10_000.0})
    df = pd.DataFrame(rows, index=idx)
    sig = blank_signals(df)
    sig.iloc[2, sig.columns.get_loc("signal")] = 1.0
    cfg = load_config("indian_equities", "intraday")

    base_cfg = OptionSimConfig(
        target_delta=0.50, dte_days=3.0, max_hold_bars=10, use_underlying_stop=False,
    )
    trigger = simulate_options(df, sig, cfg, base_cfg, symbol="TEST")
    worst = simulate_options(
        df, sig, cfg,
        OptionSimConfig(
            target_delta=0.50, dte_days=3.0, max_hold_bars=10, use_underlying_stop=False,
            premium_stop_fill="worst",
        ),
        symbol="TEST",
    )
    assert len(trigger.trades) == len(worst.trades) == 1
    assert trigger.trades.iloc[0]["exit_reason"] == "premium_stop"
    assert worst.trades.iloc[0]["exit_reason"] == "premium_stop"

    # Trigger basis: the stop level minus half-spread, by construction.
    t = trigger.trades.iloc[0]
    assert t["exit_price"] == pytest.approx(t["entry_price"] * 0.60 * (1.0 - 35.0 / 1e4))
    # Worst basis charges the bar's intrabar option extreme: strictly worse P&L.
    assert worst.trades.iloc[0]["exit_price"] < t["exit_price"]
    assert worst.trades.iloc[0]["pnl"] < t["pnl"]
    assert OptionSimConfig().premium_stop_fill == "trigger"


def test_stop_distance_bounds_carry_the_risk_mandate_into_option_entries():
    df = _sessions(n_sessions=3, bars=20, step_per_bar=0.0)
    cfg = load_config("indian_equities", "intraday")
    spot = 1000.0
    tight_stop = spot * (1.0 - cfg.risk.min_stop_distance_pct / 2.0)
    wide_stop = spot * (1.0 - cfg.risk.max_stop_distance_pct * 1.2)
    ok_stop = spot * 0.90

    def run(stop, enforce):
        sig = blank_signals(df)
        sig.iloc[5, sig.columns.get_loc("signal")] = 1.0
        if stop is not None:
            sig.iloc[5, sig.columns.get_loc("stop")] = stop
        return simulate_options(
            df, sig, cfg,
            OptionSimConfig(
                target_delta=0.65, dte_days=7.0, max_hold_bars=5,
                enforce_stop_distance_bounds=enforce,
            ),
            symbol="TEST",
        )

    tight_on = run(tight_stop, True)
    assert tight_on.trades.empty
    assert tight_on.skipped.get("stop_too_tight") == 1
    assert len(run(tight_stop, False).trades) == 1  # default-off keeps the baseline

    wide_on = run(wide_stop, True)
    assert wide_on.trades.empty
    assert wide_on.skipped.get("stop_too_wide") == 1
    assert len(run(wide_stop, False).trades) == 1

    ok_on = run(ok_stop, True)
    assert len(ok_on.trades) == 1
    assert "stop_too_tight" not in ok_on.skipped and "stop_too_wide" not in ok_on.skipped

    # No stop (NaN) -> no spot distance to bound; the premium stop governs.
    assert len(run(None, True).trades) == 1
    assert OptionSimConfig().enforce_stop_distance_bounds is False


def test_greeks_attribution_decomposes_trade_pnl_exactly():
    df = _sessions(n_sessions=6, bars=75, step_per_bar=0.25)
    sig = blank_signals(df)
    sig.iloc[5, sig.columns.get_loc("signal")] = 1.0
    cfg = load_config("indian_equities", "intraday")
    res = simulate_options(
        df, sig, cfg,
        OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=12),
        symbol="TEST",
    )
    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    total = (
        tr["delta_pnl"] + tr["gamma_pnl"] + tr["theta_pnl"]
        + tr["vega_pnl"] + tr["cost_drag"] + tr["residual_pnl"]
    )
    assert total == pytest.approx(tr["pnl"], abs=1e-6)
    assert tr["delta_pnl"] > 0  # spot drifted up +0.25/bar on a Call
    assert tr["gamma_pnl"] > 0  # long gamma
    assert tr["theta_pnl"] < 0  # long option bleeds theta
    assert tr["cost_drag"] < 0  # fees + slippage
    assert res.metrics["delta_pnl"] == pytest.approx(tr["delta_pnl"])

    g_ce = bs_greeks(1000.0, 1000.0, 7.0 / 365.0, 0.25, side=1)
    g_pe = bs_greeks(1000.0, 1000.0, 7.0 / 365.0, 0.25, side=-1)
    assert g_ce["gamma"] == pytest.approx(g_pe["gamma"], rel=1e-6)
    assert g_ce["vega"] == pytest.approx(g_pe["vega"], rel=1e-6)
    assert g_ce["theta"] < 0 and g_pe["theta"] < 0


def test_vertical_debit_spread_reduces_entry_cost_and_theta_bleed():
    df = _sessions(n_sessions=6, bars=75, step_per_bar=0.05)
    cfg = load_config("indian_equities", "intraday")

    # Test both Call (+1) and Put (-1) spreads
    for side in (1, -1):
        sig = blank_signals(df)
        sig.iloc[5, sig.columns.get_loc("signal")] = float(side)
        single = simulate_options(
            df, sig, cfg,
            OptionSimConfig(target_delta=0.65, dte_days=7.0, max_hold_bars=12),
            symbol="TEST",
        )
        spread = simulate_options(
            df, sig, cfg,
            OptionSimConfig(target_delta=0.65, short_delta=0.30, dte_days=7.0, max_hold_bars=12),
            symbol="TEST",
        )
        assert len(spread.trades) == 1
        s_tr = spread.trades.iloc[0]
        o_tr = single.trades.iloc[0]
        assert s_tr["entry_price"] < o_tr["entry_price"]
        if side > 0:
            assert s_tr["short_strike"] > s_tr["strike"]
        else:
            assert s_tr["short_strike"] < s_tr["strike"]
        # Per-unit theta bleed is strictly smaller in magnitude on the debit spread
        assert abs(s_tr["theta_pnl"] / s_tr["units"]) < abs(o_tr["theta_pnl"] / o_tr["units"])
        total = (
            s_tr["delta_pnl"] + s_tr["gamma_pnl"] + s_tr["theta_pnl"]
            + s_tr["vega_pnl"] + s_tr["cost_drag"] + s_tr["residual_pnl"]
        )
        assert total == pytest.approx(s_tr["pnl"], abs=1e-6)

    # Invalid short_delta (>= target_delta) is skipped cleanly
    sig_bad = blank_signals(df)
    sig_bad.iloc[5, sig_bad.columns.get_loc("signal")] = 1.0
    bad = simulate_options(
        df, sig_bad, cfg,
        OptionSimConfig(target_delta=0.50, short_delta=0.65, dte_days=7.0, max_hold_bars=12),
        symbol="TEST",
    )
    assert bad.trades.empty
    assert bad.skipped.get("invalid_spread_strikes") == 1


def test_simulate_options_pending_limit_ttl_wall_clock_and_total_idea_age():
    cfg = load_config("indian_equities", "intraday")
    # 16 5m bars from 10:00 to 11:15 IST (contiguously spaced by 5 min)
    idx = pd.date_range("2026-12-08 10:00", periods=16, freq="5min", tz="Asia/Kolkata")
    # Signal at bar 1 (10:05). Bar 2..5 stay flat/up so passive limit (-250 bps) never fills -> entry_timeout!
    df = pd.DataFrame({
        "open": [25000.0] * 16,
        "high": [25020.0] * 16,
        "low": [24995.0] * 16,
        "close": [25000.0] * 16,
        "volume": [0.0] * 16,
    }, index=idx)
    sigs = pd.DataFrame({"signal": [0.0] + [1.0] + [0.0] * 14, "stop": [24900.0] * 16}, index=idx)

    res_to = simulate_options(
        df, sigs, cfg,
        OptionSimConfig(
            entry_style="limit_at_signal",
            entry_limit_offset_bps=250.0,
            entry_timeout_min=5.0,
            entry_fill_assumption="cross",
            max_hold_min=30.0,
            max_hold_bars=6,
            max_total_idea_age_min=35.0,
            min_rv20_pct=None,
        ),
        symbol="NIFTY", timeframe="5m",
    )
    assert len(res_to.trades) == 0
    assert res_to.skipped.get("entry_timeout", 0) == 1

    # Bar 4 (10:20, 15m after signal at 10:05) dips sharply so limit fills under 30m TTL,
    # and max_total_idea_age_min=35.0 forces time_exit at 10:40 (20m hold, 35m total from 10:05)
    df_fill = df.copy()
    df_fill.iloc[4, df_fill.columns.get_loc("low")] = 24880.0
    df_fill.iloc[4, df_fill.columns.get_loc("close")] = 24990.0
    res_tot = simulate_options(
        df_fill, sigs, cfg,
        OptionSimConfig(
            entry_style="limit_at_signal",
            entry_limit_offset_bps=200.0,
            entry_timeout_min=30.0,
            entry_fill_assumption="cross",
            max_hold_min=30.0,
            max_hold_bars=12,
            max_total_idea_age_min=35.0,
            use_underlying_stop=False,
            premium_stop_pct=0.90,
            premium_target_mult=None,
            min_rv20_pct=None,
        ),
        symbol="NIFTY", timeframe="5m",
    )
    assert len(res_tot.trades) == 1
    tr = res_tot.trades.iloc[0]
    assert tr["exit_reason"] == "time_exit"
    assert tr["entry_time"] == idx[4]
    assert tr["exit_time"] == idx[8]
