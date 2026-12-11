"""Cross-engine lifecycle parity contract: simulate_options vs PositionExitManager."""
from __future__ import annotations

from zoneinfo import ZoneInfo

import pandas as pd

from tvlab.backtest.options_sim import OptionSimConfig, _position_px, simulate_options
from tvlab.config import load_config
from tvlab.execution.exit_manager import ExitPolicyConfig, PositionExitManager
from tvlab.execution.openalgo import OpenAlgoOrderRequest

IST = ZoneInfo("Asia/Kolkata")


def _run_parity_scenario(
    spot_path: list[float],
    *,
    prem_stop_pct: float = 0.30,
    prem_tgt_mult: float | None = 1.50,
    soft_min: float | None = None,
    und_stop: float = 24800.0,
    fill_bar: int = 1,
    max_total_min: float | None = 35.0,
    start_hhmm: str = "10:00",
    force_flat_tod: str | None = "15:10",
):
    cfg = load_config("indian_equities", "intraday")
    n = len(spot_path)
    idx = pd.date_range(f"2026-12-08 {start_hhmm}", periods=n, freq="5min", tz=IST)
    df = pd.DataFrame(
        {
            "open": [spot_path[0]] + spot_path[:-1],
            "high": [max(a, b) for a, b in zip([spot_path[0]] + spot_path[:-1], spot_path)],
            "low": [min(a, b) for a, b in zip([spot_path[0]] + spot_path[:-1], spot_path)],
            "close": spot_path,
            "volume": [0.0] * n,
        },
        index=idx,
    )
    sigs = pd.DataFrame({"signal": [1.0] + [0.0] * (n - 1), "stop": [und_stop] * n}, index=idx)

    sim_cfg = OptionSimConfig(
        entry_style="next_open",
        dte_days=4.0,
        iv_rv_markup=1.05,
        option_spread_bps=0.0,
        option_fee_bps=0.0,
        premium_stop_pct=prem_stop_pct,
        premium_target_mult=prem_tgt_mult,
        max_hold_bars=None,
        max_hold_min=30.0,
        max_total_idea_age_min=max_total_min,
        losing_time_stop_fraction=(soft_min / 30.0) if soft_min else 0.0,
        force_flat_tod=force_flat_tod,
        use_underlying_stop=True,
        min_rv20_pct=None,
    )
    res = simulate_options(df, sigs, cfg, sim_cfg, symbol="NIFTY", timeframe="5m")
    assert len(res.trades) == 1
    tr = res.trades.iloc[0]

    entry_px = float(tr["entry_price"])
    strike = float(tr["strike"])
    iv = float(tr["iv"])
    mgr = PositionExitManager(
        ExitPolicyConfig(
            mode="dynamic",
            time_stop_min=30.0,
            hard_time_stop=True,
            max_total_idea_age_min=max_total_min,
            soft_time_stop_min=soft_min,
            keep_hard_target_in_dynamic=True,
            failed_breakout_stop=False,
            breakeven_at_gain_pct=0.0,
            trail_after_gain_pct=0.0,
        )
    )
    req = OpenAlgoOrderRequest(
        symbol="NIFTY15DEC2625000CE",
        exchange="NFO",
        action="BUY",
        quantity=75,
        price=entry_px,
        strategy="tvlab_scalp",
        underlying="NIFTY",
        setup="SCALP",
        spot_stop=und_stop,
        option_stop=round(entry_px * (1.0 - prem_stop_pct), 2),
        option_target=round(entry_px * prem_tgt_mult, 2) if prem_tgt_mult else None,
    )
    tp = mgr.register_order(
        req,
        fill_price=entry_px,
        spot_entry=spot_path[fill_bar],
        opened_at=idx[0].to_pydatetime(),
        lot_size=75,
    )
    tp.filled_at_iso = idx[fill_bar].to_pydatetime().isoformat(timespec="seconds")

    live_exit = None
    live_bar = None
    for j in range(fill_bar + 1, n):
        t_rem = max(1e-7, (4.0 - (idx[j] - idx[fill_bar]).total_seconds() / 86400.0) / 365.0)
        opt_px, _, _ = _position_px(spot_path[j], strike, None, t_rem, iv, 1, 0.065)
        evs = mgr.sync_and_evaluate(
            None,
            spot_prices={"NIFTY": spot_path[j]},
            option_ltps={"NIFTY15DEC2625000CE": round(float(opt_px), 2)},
            now_ist=idx[j].to_pydatetime(),
            dry_run=True,
        )
        if evs:
            live_exit = evs[0]["reason"]
            live_bar = idx[j]
            break

    return str(tr["exit_reason"]), tr["exit_time"], live_exit, live_bar


def test_lifecycle_parity_winner_hits_30m_hard_exit_in_both_engines():
    # Spot climbs (+25 pts) -> option is a winner at 30m -> both exit at 10:35 (fill 10:05 + 30m)
    spots = [25000.0, 25000.0, 25005.0, 25010.0, 25015.0, 25020.0, 25022.0, 25025.0, 25025.0]
    sim_reason, sim_t, live_reason, live_t = _run_parity_scenario(
        spots, prem_stop_pct=0.40, prem_tgt_mult=1.80,
    )
    assert sim_reason == "time_exit"
    assert live_reason == "TIME_STOP"
    assert sim_t == live_t


def test_lifecycle_parity_loser_hits_30m_hard_exit_in_both_engines():
    # Option slightly down at 30m without hitting SL -> both exit at 10:35
    spots = [25000.0, 25000.0, 24998.0, 24997.0, 24996.0, 24995.0, 24995.0, 24994.0, 24994.0]
    sim_reason, sim_t, live_reason, live_t = _run_parity_scenario(
        spots, prem_stop_pct=0.50, prem_tgt_mult=1.80, soft_min=None,
    )
    assert sim_reason == "time_exit"
    assert live_reason == "TIME_STOP"
    assert sim_t == live_t


def test_lifecycle_parity_soft_stop_underlying_stop_and_target_match():
    # Soft 15m losing time stop
    spots_lose = [25000.0, 25000.0, 24990.0, 24988.0, 24986.0, 24985.0, 24985.0]
    sr, st, lr, lt = _run_parity_scenario(
        spots_lose, prem_stop_pct=0.50, prem_tgt_mult=1.80, soft_min=15.0,
    )
    assert sr == "losing_time_stop" and lr == "LOSING_TIME_STOP" and st == lt

    # Underlying stop breach
    spots_und = [25000.0, 25000.0, 24950.0, 24790.0, 24780.0]
    sr_u, st_u, lr_u, lt_u = _run_parity_scenario(
        spots_und, prem_stop_pct=0.90, prem_tgt_mult=1.80, und_stop=24800.0,
    )
    assert sr_u == "underlying_stop" and lr_u == "STOP_SPOT" and st_u == lt_u

    # Hard target hit in dynamic mode
    spots_tgt = [25000.0, 25000.0, 25150.0, 25300.0, 25350.0]
    sr_t, st_t, lr_t, lt_t = _run_parity_scenario(
        spots_tgt, prem_stop_pct=0.40, prem_tgt_mult=1.35,
    )
    assert sr_t == "premium_target" and lr_t == "TARGET_HIT" and st_t == lt_t
