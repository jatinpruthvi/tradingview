"""Core performance metrics against hand-computed values.

The validity stack (DSR, walk-forward, nulls) is well covered elsewhere, but the
headline numbers a reader actually trusts - total return, drawdown, CAGR, profit
factor, expectancy - had no direct arithmetic tests. A silent error in one of
these would flow straight into the verdict and go unnoticed, so they are pinned
here with numbers worked out by hand.
"""
import math

import numpy as np
import pandas as pd
import pytest

from tvlab.backtest.metrics import (cagr, drawdown_series, full_report,
                                   max_drawdown, sharpe, total_return,
                                   trade_stats)

IDX = pd.date_range("2022-01-01", periods=4, freq="D", tz="UTC")


def _trades() -> pd.DataFrame:
    return pd.DataFrame({
        "pnl": [10.0, -5.0, 20.0, -10.0],
        "r_multiple": [1.0, -0.5, 2.0, -1.0],
        "side": [1, 1, -1, -1],
        "bars_held": [3, 2, 5, 1],
        "fees": [1.0, 1.0, 2.0, 2.0],
    })


# ------------------------------------------------------------------ equity math
def test_total_return_is_end_over_start():
    assert total_return(pd.Series([100.0, 110.0])) == pytest.approx(0.10)
    assert total_return(pd.Series([100.0, 80.0])) == pytest.approx(-0.20)
    # too short / invalid start is 0.0, never NaN or an exception
    assert total_return(pd.Series([100.0])) == 0.0
    assert total_return(pd.Series([0.0, 5.0])) == 0.0


def test_max_drawdown_is_peak_to_trough_positive():
    # peak 120, trough 90 -> 25% decline, reported as a positive fraction
    eq = pd.Series([100.0, 120.0, 90.0, 110.0])
    assert max_drawdown(eq) == pytest.approx(0.25)


def test_drawdown_series_is_the_underwater_convention():
    eq = pd.Series([100.0, 120.0, 90.0, 110.0])
    dd = drawdown_series(eq)
    assert (dd <= 1e-12).all(), "the plotted drawdown curve must be <= 0"
    assert dd.min() == pytest.approx(-0.25)
    # magnitude of the plotted trough equals max_drawdown
    assert abs(dd.min()) == pytest.approx(max_drawdown(eq))


def test_cagr_matches_manual_compounding():
    # 2 observations over ppy=2 -> exactly one year, so CAGR == total return
    eq = pd.Series([100.0, 121.0])
    assert cagr(eq, periods_per_year=2) == pytest.approx(0.21)
    # 4 observations over ppy=4 -> one year again
    eq2 = pd.Series([100.0, 110.0, 105.0, 120.0])
    assert cagr(eq2, periods_per_year=4) == pytest.approx(0.20)


def test_sharpe_matches_the_definition():
    eq = pd.Series([100.0, 110.0, 99.0])
    r = np.log(eq / eq.shift(1)).dropna()
    expected = r.mean() / r.std(ddof=1) * math.sqrt(2.0)
    assert sharpe(eq, periods_per_year=2) == pytest.approx(expected)
    # a constant-growth curve has zero return variance -> undefined, not infinite
    assert math.isnan(sharpe(pd.Series([100.0, 101.0, 102.01]), periods_per_year=2))


# ------------------------------------------------------------------ trade stats
def test_trade_stats_are_hand_computable():
    s = trade_stats(_trades())
    assert s["n_trades"] == 4
    assert s["win_rate"] == pytest.approx(0.5)           # 2 wins of 4
    assert s["profit_factor"] == pytest.approx(2.0)      # (10+20)/(5+10)
    assert s["expectancy"] == pytest.approx(3.75)        # 15/4
    assert s["avg_win"] == pytest.approx(15.0)
    assert s["avg_loss"] == pytest.approx(-7.5)
    assert s["payoff_ratio"] == pytest.approx(2.0)       # 15/7.5
    assert s["avg_r"] == pytest.approx(0.375)            # 1.5/4
    assert s["max_consecutive_wins"] == 1
    assert s["max_consecutive_losses"] == 1
    assert s["long_trades"] == 2 and s["short_trades"] == 2
    assert s["long_win_rate"] == pytest.approx(0.5)
    assert s["short_win_rate"] == pytest.approx(0.5)
    assert s["total_fees"] == pytest.approx(6.0)


def test_trade_stats_treat_breakeven_as_a_loss():
    """A zero-P&L trade is not a win: it must not inflate the win rate."""
    df = pd.DataFrame({"pnl": [0.0, 5.0], "r_multiple": [0.0, 1.0]})
    s = trade_stats(df)
    assert s["win_rate"] == pytest.approx(0.5)
    assert s["max_consecutive_losses"] == 1


def test_empty_trades_yield_nan_not_fake_zeros():
    s = trade_stats(pd.DataFrame())
    assert s["n_trades"] == 0
    assert math.isnan(s["win_rate"])
    assert math.isnan(s["profit_factor"])


# ------------------------------------------------------------------- aggregate
def test_full_report_rolls_up_the_hand_computed_numbers():
    eq = pd.Series([100.0, 110.0, 105.0, 120.0], index=IDX)
    rep = full_report(eq, _trades(), periods_per_year=4, initial_capital=100.0)
    assert rep["initial_capital"] == pytest.approx(100.0)
    assert rep["final_equity"] == pytest.approx(120.0)
    assert rep["net_pnl"] == pytest.approx(20.0)
    assert rep["total_return_pct"] == pytest.approx(20.0)
    assert rep["max_drawdown_pct"] == pytest.approx(5.0 / 110.0 * 100.0)
    assert rep["n_trades"] == 4
    assert rep["win_rate"] == pytest.approx(0.5)
    assert rep["profit_factor"] == pytest.approx(2.0)
    assert rep["expectancy"] == pytest.approx(3.75)
