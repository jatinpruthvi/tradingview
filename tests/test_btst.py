"""Pins the buy-today-sell-tomorrow rule and the market-on-open exit it needs.

BTST is only BTST if the position is bought at today's closing print and sold at
tomorrow's *first* print. The engine's ``exit`` column fills at the close, which
would throw away the opening gap the trade exists to capture, so the exit uses
the opt-in ``exit_open`` column. These tests pin both halves: the strategy's
causal signal times, and the engine's fill at the next session's open.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tvlab.backtest.engine import Backtester
from tvlab.config import CostConfig, load_config
from tvlab.strategy import get
from tvlab.validation.lookahead import check_strategy

REAL_BARS = 73          # 09:15 -> 15:15 on 5m bars
CLOSE_TOD = 15 * 60 + 25
OPEN_TOD = 9 * 60 + 15


def _index(sessions=4, start="2026-10-12"):
    """The NSE 5m cache's shape: real bars to 15:15, then the close print."""
    times = []
    for d in pd.bdate_range(start, periods=sessions):
        base = d + pd.Timedelta(hours=9, minutes=15)
        times.extend(base + pd.Timedelta(minutes=5 * b) for b in range(REAL_BARS))
        times.append(base + pd.Timedelta(hours=6, minutes=10))   # 15:25
    return pd.DatetimeIndex(times)


def _frame(rets, gaps=None):
    """One linear ramp per session, ending at the decision close.

    ``rets[s]`` is the session's move from the previous close to the 15:15 close,
    which is exactly the strategy's ``day_ret``. The flat 15:25 marker carries the
    same price, so the entry fill is the closing print. ``gaps[s]`` sets the next
    session's 09:15 open, i.e. the overnight gap the trade sells into.
    """
    gaps = list(gaps) if gaps is not None else [0.0] * len(rets)
    rows, prev = [], None
    for ret, gap in zip(rets, gaps):
        base = 100.0 if prev is None else prev
        p0 = base * (1.0 + gap)
        p1 = base * (1.0 + ret)
        for b in range(REAL_BARS):
            c = p0 + (p1 - p0) * b / (REAL_BARS - 1)
            o = p0 + (p1 - p0) * max(b - 1, 0) / (REAL_BARS - 1)
            hi, lo = max(o, c) * 1.001, min(o, c) * 0.999
            rows.append({"open": o, "high": hi, "low": lo, "close": c,
                         "volume": 1000.0})
        rows.append({"open": p1, "high": p1, "low": p1, "close": p1,
                     "volume": 0.0})
        prev = p1
    return pd.DataFrame(rows, index=_index(len(rets)))


def _cfg():
    cfg = load_config(market="indian_equities", style="swing")
    return replace(cfg, costs=CostConfig(fee_bps=0.0, slippage_bps=0.0))


def test_signals_only_on_qualifying_days_and_at_the_right_minute():
    df = _frame([0.0, 0.02, 0.005, 0.02])
    out = get("buy_today_sell_tomorrow")({}).signals(df)
    sig = out["signal"].to_numpy()
    # session 1 has no previous close; session 3 (+0.5%) is below the 1% gate.
    assert (sig == 1).sum() == 2
    hits = df.index[sig == 1]
    assert all(t.hour * 60 + t.minute == 15 * 60 + 15 for t in hits)


def test_signal_is_long_only_and_carries_no_stop():
    out = get("buy_today_sell_tomorrow")({}).signals(_frame([0.0, 0.02]))
    assert set(np.unique(out["signal"])) <= {0.0, 1.0}
    assert np.isneginf(out["stop"]).all()
    assert np.isposinf(out["target"]).all()


def test_exit_open_is_flagged_on_every_session_open_and_nowhere_else():
    df = _frame([0.0, 0.02, 0.0, 0.0])
    out = get("buy_today_sell_tomorrow")({}).signals(df)
    flags = out["exit_open"].to_numpy().astype(bool)
    expected = (df.index.hour * 60 + df.index.minute) == OPEN_TOD
    assert np.array_equal(flags, expected)


def test_day_return_gate_and_max_gate():
    df = _frame([0.0, 0.02, 0.0, 0.12])
    out = get("buy_today_sell_tomorrow")({}).signals(df)
    hits = out.index[out["signal"] == 1]
    assert len(hits) == 1, "the +12% blow-off close is skipped by max_day_return"
    assert hits[0].normalize() == df.index[REAL_BARS + 1].normalize()


def test_trend_gate_needs_a_rising_ema_and_warmup():
    # five flat sessions then two up days: the EMA gate can only fire late
    df = _frame([0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.02])
    off = get("buy_today_sell_tomorrow")({"trend_ema": 0}).signals(df)
    on = get("buy_today_sell_tomorrow")({"trend_ema": 4}).signals(df)
    assert (off["signal"] == 1).sum() == 2
    assert (on["signal"] == 1).sum() == 1, "the first up day has no rising EMA yet"
    # every gated signal still sits on the 15:15 clock
    for t in on.index[on["signal"] == 1]:
        assert t.hour * 60 + t.minute == 15 * 60 + 15


def test_engine_buys_the_close_print_and_sells_the_next_open():
    df = _frame([0.0, 0.02, 0.0, 0.0], gaps=[0.0, 0.0, 0.01, 0.0])
    strat = get("buy_today_sell_tomorrow")({})
    res = Backtester(_cfg()).run(df, strat.signals(df), symbol="T",
                                timeframe="5m",
                                max_bars_in_trade=strat.resolve_max_bars(None))
    trades = res.trades
    assert len(trades) == 1, trades[["entry_time", "exit_reason"]]
    t = trades.iloc[0]
    assert t["exit_reason"] == "next_open"
    assert t["entry_time"].hour * 60 + t["entry_time"].minute == CLOSE_TOD
    assert t["exit_time"].hour * 60 + t["exit_time"].minute == OPEN_TOD
    # session 2 closes at 102; session 3 opens 1% above it.
    assert t["entry_price"] == pytest.approx(102.0)
    assert t["exit_price"] == pytest.approx(102.0 * 1.01)
    assert t["exit_time"].normalize() == df.index[2 * (REAL_BARS + 1)].normalize()


def test_engine_refuses_to_open_on_an_exit_open_bar():
    df = _frame([0.0, 0.005])       # nothing qualifies on its own
    sig = get("buy_today_sell_tomorrow")({}).signals(df)
    # plant a long on the bar before the next session's open
    open_bar = int(np.flatnonzero(sig["exit_open"].to_numpy() == 1)[-1])
    sig.iloc[open_bar - 1, sig.columns.get_loc("signal")] = 1.0
    res = Backtester(_cfg()).run(df, sig, symbol="T", timeframe="5m",
                                max_bars_in_trade=None)
    assert res.trades.empty


def test_exit_open_beats_an_intrabar_stop():
    """The position is gone at the open, before the bar's low can hit the stop."""
    df = _frame([0.0, 0.0, 0.0])
    sig = get("buy_today_sell_tomorrow")({}).signals(df)
    # a long entered at the close print of session 2, stopped at 99.5
    close_bar = 1 * (REAL_BARS + 1) - 1
    sig.iloc[close_bar - 1, sig.columns.get_loc("signal")] = 1.0
    sig.iloc[close_bar - 1, sig.columns.get_loc("stop")] = 99.5
    # session 3 opens at 100 (above the stop) and trades down through it
    df.iloc[2 * (REAL_BARS + 1):, df.columns.get_loc("low")] = 99.0
    res = Backtester(_cfg()).run(df, sig, symbol="T", timeframe="5m",
                                max_bars_in_trade=None)
    t = res.trades.iloc[0]
    assert t["exit_reason"] == "next_open"
    assert t["exit_price"] == pytest.approx(100.0)


def test_no_lookahead_on_a_truncated_series():
    df = _frame([0.0, 0.02, 0.0, 0.02, 0.0, 0.0])
    report = check_strategy(get("buy_today_sell_tomorrow")({}), df)
    assert report.ok, report.detail
