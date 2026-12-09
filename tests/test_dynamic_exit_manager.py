"""Tests for dynamic SL/TP in ``options_sim.py``, ``PositionExitManager``, and ``PaperWatchSession``."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from click.testing import CliRunner

from tvlab.backtest.options_sim import OptionSimConfig, simulate_options
from tvlab.cli import cli
from tvlab.config import load_config
from tvlab.execution.exit_manager import (
    ExitPolicyConfig,
    PositionExitManager,
)
from tvlab.execution.openalgo import OpenAlgoClient, OpenAlgoConfig, OpenAlgoOrderRequest
from tvlab.execution.watch import PaperWatchSession, WatchConfig

IST = ZoneInfo("Asia/Kolkata")


def _make_option_sim_df() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic 5m spot path: rises smoothly (~+65% option), then pulls back sharply."""
    idx = pd.date_range("2026-12-01 09:15", periods=40, freq="5min", tz=IST)
    # 25 bars of stable ~20% vol history, then signal on bar 26 -> surge on 27-30 -> pullback 31-35
    closes = np.full(40, 100.0)
    for i in range(1, 26):
        closes[i] = closes[i - 1] * (1.0 + (0.002 if i % 2 == 0 else -0.0018))
    closes[26] = 100.0
    closes[27] = 101.8
    closes[28] = 103.5
    closes[29] = 105.0  # strong favorable move (~+70-120% ATM option)
    closes[30] = 103.0
    closes[31] = 100.5  # retracement back near entry spot
    closes[32] = 98.2
    closes[33:] = 97.5

    df = pd.DataFrame(
        {
            "open": closes,
            "high": closes * 1.002,
            "low": closes * 0.998,
            "close": closes,
            "volume": 100_000,
        },
        index=idx,
    )
    signals = pd.DataFrame(
        {
            "signal": np.where(np.arange(40) == 26, 1.0, 0.0),
            "stop": np.full(40, 95.0),
            "exit_signal": np.zeros(40),
        },
        index=idx,
    )
    return df, signals


def test_options_sim_dynamic_trail_and_partial_tp():
    df, signals = _make_option_sim_df()
    cfg = load_config("indian_equities", style="intraday")

    # Baseline static: fixed -40% / +200% target (never hits +200% or drops into trailing)
    res_static = simulate_options(
        df, signals, cfg,
        opt_cfg=OptionSimConfig(
            dte_days=10.0,
            target_delta=0.55,
            premium_stop_pct=0.40,
            premium_target_mult=3.0,
            max_hold_bars=None,
            use_underlying_stop=False,
        ),
        symbol="TEST",
    )
    assert len(res_static.trades) == 1
    assert res_static.trades.iloc[0]["exit_reason"] in ("premium_stop", "premium_stop_gap", "end_of_data")
    assert res_static.trades.iloc[0]["pnl"] < 0

    # Dynamic trail (no hard TP, BE at +25%, trail 15% after +40%) locks profits on retracement
    res_dyn = simulate_options(
        df, signals, cfg,
        opt_cfg=OptionSimConfig(
            dte_days=10.0,
            target_delta=0.55,
            premium_stop_pct=0.40,
            premium_target_mult=None,
            max_hold_bars=None,
            use_underlying_stop=False,
            breakeven_at_gain_pct=0.25,
            breakeven_buffer_pct=0.02,
            trail_after_gain_pct=0.40,
            trail_drawdown_pct=0.15,
            partial_tp_gain_pct=0.40,
            partial_tp_fraction=0.50,
            lot_size=10,
            discrete_lots=True,
        ),
        symbol="TEST",
    )
    reasons = list(res_dyn.trades["exit_reason"])
    assert "partial_target" in reasons
    assert any(r in ("trailing_stop", "breakeven_stop") for r in reasons)
    assert res_dyn.trades["pnl"].sum() > 0


def test_exit_manager_dynamic_ratchet_partial_and_spot_stop(tmp_path):
    state_file = tmp_path / "open_pos.json"
    mgr = PositionExitManager(
        ExitPolicyConfig(
            mode="dynamic",
            breakeven_at_gain_pct=0.35,
            breakeven_buffer_pct=0.02,
            trail_after_gain_pct=0.50,
            trail_drawdown_pct=0.20,
            trail_tight_after_gain_pct=1.00,
            trail_tight_drawdown_pct=0.15,
            partial_tp_gain_pct=0.50,
            partial_tp_fraction=0.50,
            time_stop_min=90.0,
        ),
        state_path=state_file,
    )

    placed = []
    pos_book = [
        {"symbol": "SBIN29DEC26800CE", "exchange": "NFO", "product": "MIS",
         "quantity": 1500, "average_price": 100.0, "ltp": 140.0},
    ]

    def poster(url, payload, timeout):
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/positionbook"):
            return {"status": "success", "data": pos_book}
        if url.endswith("/placeorder"):
            placed.append(payload)
            return {"status": "success", "orderid": f"EX-{len(placed)}"}
        raise AssertionError(url)

    client = OpenAlgoClient(OpenAlgoConfig(api_key="k"), poster=poster)
    req = OpenAlgoOrderRequest(
        symbol="SBIN29DEC26800CE",
        exchange="NFO",
        action="BUY",
        quantity=1500,
        pricetype="LIMIT",
        product="MIS",
        price=100.0,
        strategy="tvlab_weak",
        underlying="SBIN",
        tier="WEAK",
        spot_stop=790.0,
        option_stop=60.0,
        option_target=200.0,
    )
    opened = datetime(2026, 12, 9, 10, 0, tzinfo=IST)
    tp = mgr.register_order(req, spot_entry=800.0, opened_at=opened, lot_size=750)
    assert tp is not None and state_file.exists()

    # Step 1: +40% option -> moves SL to breakeven (102.0) without selling
    ev1 = mgr.sync_and_evaluate(
        client, spot_prices={"SBIN": 808.0},
        now_ist=datetime(2026, 12, 9, 10, 15, tzinfo=IST),
    )
    assert len(ev1) == 1 and ev1[0]["execution_status"] == "SL_UPDATED"
    assert ev1[0]["active_stop"] == 102.0
    assert placed == []

    # Step 2: Reload manager from disk to verify persistence -> +55% option triggers 1-lot PARTIAL_TP
    mgr2 = PositionExitManager(mgr.cfg, state_path=state_file)
    pos_book[0]["ltp"] = 155.0
    ev2 = mgr2.sync_and_evaluate(
        client, spot_prices={"SBIN": 815.0},
        now_ist=datetime(2026, 12, 9, 10, 25, tzinfo=IST),
    )
    assert ev2[0]["reason"] == "PARTIAL_TP"
    assert ev2[0]["execution_status"] == "EXIT_EXECUTED"
    assert placed[-1]["quantity"] == 750
    assert placed[-1]["action"] == "SELL"
    assert placed[-1]["strategy"] == "tvlab_weak"

    # Simulate broker positionbook updating to remaining 750 qty, then peak 220 (+120% -> tight 15% trail = 187.0)
    pos_book[0]["quantity"] = 750
    pos_book[0]["ltp"] = 220.0
    ev3 = mgr2.sync_and_evaluate(
        client, spot_prices={"SBIN": 830.0},
        now_ist=datetime(2026, 12, 9, 11, 0, tzinfo=IST),
    )
    assert ev3[0]["execution_status"] == "SL_UPDATED"
    assert ev3[0]["active_stop"] == 187.0

    # Pull back below 187.0 -> STOP_TRAILING closes remaining 750
    pos_book[0]["ltp"] = 185.0
    ev4 = mgr2.sync_and_evaluate(
        client, spot_prices={"SBIN": 822.0},
        now_ist=datetime(2026, 12, 9, 11, 10, tzinfo=IST),
    )
    assert ev4[0]["reason"] == "STOP_TRAILING"
    assert ev4[0]["execution_status"] == "EXIT_EXECUTED"
    assert placed[-1]["quantity"] == 750
    assert len(mgr2.positions) == 0


def test_exit_manager_pe_spot_stop_time_stop_and_static_mode():
    # Bearish PE stop: spot_stop > spot_entry triggers when spot rises >= spot_stop
    mgr = PositionExitManager(ExitPolicyConfig(mode="dynamic", time_stop_min=60.0))
    req_pe = OpenAlgoOrderRequest(
        symbol="SBIN29DEC26800PE", exchange="NFO", action="BUY", quantity=750,
        price=50.0, strategy="tvlab_strong", underlying="SBIN",
        spot_stop=810.0, option_stop=30.0, option_target=100.0,
    )
    t0 = datetime(2026, 12, 9, 10, 0, tzinfo=IST)
    mgr.register_order(req_pe, spot_entry=800.0, opened_at=t0, lot_size=750)
    ev = mgr.sync_and_evaluate(
        None,
        spot_prices={"SBIN": 811.0},
        option_ltps={"SBIN29DEC26800PE": 42.0},
        now_ist=t0 + timedelta(minutes=10),
        dry_run=True,
    )
    assert ev[0]["reason"] == "STOP_SPOT"

    # Static mode hits exact target at 2.0x without trailing above it
    mgr_st = PositionExitManager(ExitPolicyConfig(mode="static"))
    req_ce = OpenAlgoOrderRequest(
        symbol="INFY29DEC261600CE", exchange="NFO", action="BUY", quantity=400,
        price=40.0, strategy="tvlab_weak", underlying="INFY",
        spot_stop=1580.0, option_stop=24.0, option_target=80.0,
    )
    mgr_st.register_order(req_ce, spot_entry=1600.0, opened_at=t0, lot_size=400)
    ev_st = mgr_st.sync_and_evaluate(
        None,
        spot_prices={"INFY": 1630.0},
        option_ltps={"INFY29DEC261600CE": 81.0},
        now_ist=t0 + timedelta(minutes=25),
        dry_run=True,
    )
    assert ev_st[0]["reason"] == "TARGET_HIT"

    # Dynamic time stop after 65m when still losing
    mgr_tm = PositionExitManager(ExitPolicyConfig(mode="dynamic", time_stop_min=60.0))
    mgr_tm.register_order(req_ce, spot_entry=1600.0, opened_at=t0, lot_size=400)
    ev_tm = mgr_tm.sync_and_evaluate(
        None,
        spot_prices={"INFY": 1598.0},
        option_ltps={"INFY29DEC261600CE": 38.0},
        now_ist=t0 + timedelta(minutes=65),
        dry_run=True,
    )
    assert ev_tm[0]["reason"] == "TIME_STOP"


def test_watch_session_monitors_dynamic_sl_into_no_new_entries_window():
    placed = []
    pos_book = []
    ltp_state = {"opt": 22.0}

    def poster(url, payload, timeout):
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/orderbook"):
            return {"status": "success", "data": {"orders": placed}}
        if url.endswith("/positionbook"):
            if pos_book:
                pos_book[0]["ltp"] = ltp_state["opt"]
            return {"status": "success", "data": pos_book}
        if url.endswith("/placeorder"):
            placed.append(payload)
            if payload["action"] == "BUY":
                pos_book.append({
                    "symbol": payload["symbol"], "exchange": payload["exchange"],
                    "product": payload["product"], "quantity": payload["quantity"],
                    "average_price": 22.0, "ltp": ltp_state["opt"],
                })
            else:
                pos_book.clear()
            return {"status": "success", "orderid": f"W-{len(placed)}"}
        if url.endswith("/closeposition"):
            return {"status": "success"}
        raise AssertionError(url)

    class FakeNse:
        def trading_holidays(self):
            return []

    clock = {"now": datetime(2026, 12, 9, 10, 15, tzinfo=IST)}
    cfg = load_config("indian_equities", style="intraday")

    class StubSess(PaperWatchSession):
        def _batch_live_prices(self):
            return ({"SBIN": 810.0}, "stub")

        def _select_triggered_symbols(self, live_prices, d):
            return ["SBIN"]

    import tvlab.execution.watch as watch_mod
    orig_scan = watch_mod.scan_live_options
    try:
        cand = SimpleNamespace(
            symbol="SBIN", direction="CE", approved=True, expiry="29-Dec-2026", strike=800.0,
            opt_entry_limit=22.0, option_ltp=22.0, lot_size=750, premium_stop=13.2, premium_target=44.0,
            underlying_stop=790.0, setup="ORB", spot=810.0, as_of_ist="10:15",
        )
        watch_mod.scan_live_options = lambda *a, **k: ([cand], {})
        client = OpenAlgoClient(OpenAlgoConfig(api_key="k", strategy="tvlab"), poster=poster)
        sess = StubSess(
            cfg,
            WatchConfig(
                tier="weak",
                auto_execute=True,
                use_batch_prefilter=False,
                include_sector_rs=False,
                exit_mode="dynamic",
                exit_policy=ExitPolicyConfig(
                    mode="dynamic", breakeven_at_gain_pct=0.35, trail_after_gain_pct=0.50,
                ),
            ),
            client=client,
            symbols=["SBIN"],
            nse_source=FakeNse(),
            now_fn=lambda: clock["now"],
        )
        r1 = sess.run_once()
        assert r1.state == "SCANNED"
        assert len(sess.exit_manager.positions) == 1

        # Moves into 15:02 (NO_NEW_ENTRIES) after hitting peak 40 (+82%) and pulling back to 31 (< 32 trail)
        ltp_state["opt"] = 40.0
        clock["now"] = datetime(2026, 12, 9, 14, 40, tzinfo=IST)
        watch_mod.scan_live_options = lambda *a, **k: ([], {})
        r2 = sess.run_once()
        assert any(o.get("execution_status") == "SL_UPDATED" for o in r2.orders)

        ltp_state["opt"] = 30.0
        clock["now"] = datetime(2026, 12, 9, 15, 2, tzinfo=IST)
        r3 = sess.run_once()
        assert r3.state == "NO_NEW_ENTRIES"
        assert r3.orders[0]["execution_status"] == "EXIT_EXECUTED"
        assert r3.orders[0]["reason"] == "STOP_TRAILING"
        assert placed[-1]["action"] == "SELL"
        assert placed[-1]["strategy"] == "tvlab_weak"
    finally:
        watch_mod.scan_live_options = orig_scan


def test_cli_paper_watch_help_exposes_exit_mode():
    runner = CliRunner()
    res = runner.invoke(cli, ["paper", "watch", "--help"])
    assert res.exit_code == 0
    assert "--exit-mode" in res.output
    assert "--breakeven-pct" in res.output
    assert "--trail-pct" in res.output
