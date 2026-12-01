"""MCX commodity support: session clock, annualisation and the ORB preset.

These tests do not claim an MCX rule makes money - nothing here has been
measured on MCX bars. They check the two things that would make such a claim
dishonest without anyone noticing: a 09:00-23:30 IST market cannot silently
inherit the NSE 09:15-15:30 clock or its annualisation, and the Indian equity
path - including the option strategy built on it - keeps its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tvlab.config import CONFIG_DIR, load_config
from tvlab.data.base import bars_per_year, market_session, normalise_market
from tvlab.data.store import _intraday_cache_session
from tvlab.data.synthetic import basket
from tvlab.pipeline import build_strategy
from tvlab.variants import orb_improvement_variants

IST = "Asia/Kolkata"
PRESET = CONFIG_DIR / "presets" / "mcx_orb.yaml"
OPEN_TOD = 9 * 60          # 09:00 IST
CLOSE_TOD = 23 * 60 + 25   # 23:25 IST - the last bar a session trade may hold


def _mcx_session_bars(days: int = 2) -> pd.DataFrame:
    """5m bars over 09:00-23:30 IST: a flat opening range, then a one-way rally."""
    stamps = []
    for d in range(days):
        day = pd.Timestamp("2026-11-24") + pd.Timedelta(days=d)
        stamps.append(pd.date_range(day + pd.Timedelta(hours=9),
                                    day + pd.Timedelta(hours=23, minutes=30),
                                    freq="5min", tz=IST))
    idx = stamps[0]
    for s in stamps[1:]:
        idx = idx.append(s)

    per_day = len(idx) // days
    close = np.concatenate([
        np.concatenate([np.full(3, 100.0), np.linspace(100.03, 106.0, per_day - 3)])
        for _ in range(days)
    ])
    open_ = np.concatenate([[close[0]], close[:-1]])
    for d in range(days):                    # each session opens flat, not at the
        open_[d * per_day] = 100.0           # previous session's closing price
    return pd.DataFrame({
        "open": open_,
        "high": np.maximum(open_, close) + 0.02,
        "low": np.minimum(open_, close) - 0.02,
        "close": close,
        "volume": 1_000.0,
    }, index=idx)


def test_the_mcx_profile_is_a_market_not_a_relabelled_equity_one():
    c = load_config(market="mcx_commodities", style="intraday")
    assert c.universe.market == "mcx_commodities"
    assert c.universe.exchange == "MCX"
    assert c.universe.quote_currency == "INR"
    assert c.risk.allow_short is True, "futures need no borrow to short"
    assert c.universe.symbols
    assert c.fundamentals.enabled is False, "a futures contract has no earnings date"
    assert c.data.source == "csv", (
        "there is no free MCX endpoint; defaulting to synthetic would measure the "
        "generator and call it a commodity")


def test_mcx_annualises_on_its_own_session_not_a_us_one():
    assert normalise_market("mcx_commodities") == "mcx"
    assert normalise_market("commodities") == "mcx"
    assert bars_per_year("1d", "mcx_commodities") == 252.0
    # 14.5h x 252 sessions = 3,654 trading hours -> 43,848 five-minute bars
    assert bars_per_year("5m", "mcx_commodities") == pytest.approx(43_848.0)
    assert bars_per_year("5m", "indian_equities") == pytest.approx(18_900.0), (
        "the NSE factor must not move")
    c = load_config(market="mcx_commodities", style="intraday")
    assert c.periods_per_year() == pytest.approx(43_848.0)


def test_the_session_clock_is_resolved_per_market():
    assert market_session("mcx_commodities") == ("Asia/Kolkata", "23:25")
    assert market_session("indian_equities") == ("Asia/Kolkata", "15:25"), (
        "the NSE close the option scanner exits on must not follow the MCX change")
    assert market_session("crypto") == (None, None)
    # both Indian venues are dated in IST, so a mid-session 5m snapshot expires
    assert (_intraday_cache_session("5m", "mcx_commodities")
            == _intraday_cache_session("5m", "indian_equities"))


def test_the_mcx_preset_is_session_anchored_and_short_capable():
    c = load_config(market="mcx_commodities", style="intraday", config_path=PRESET)
    assert c.strategy.name == "orb"
    strat = build_strategy(c)
    assert strat.params["session_tz"] == "Asia/Kolkata"
    assert strat.params["exit_tod"] == "23:25"
    assert strat.params["allow_short"] is True
    assert strat.params["range_bars"] == 3


def test_orb_holds_to_the_mcx_close_not_the_nse_one():
    df = _mcx_session_bars()
    strat = build_strategy(load_config(
        market="mcx_commodities", style="intraday", config_path=PRESET))
    sig = strat.signals(df)

    tod = df.index.tz_convert(IST).hour * 60 + df.index.tz_convert(IST).minute
    exits = sig["exit"].to_numpy() > 0
    assert exits.sum() == 4, "23:25 and 23:30 on each of two sessions"
    assert not exits[tod < CLOSE_TOD].any(), (
        "a 15:25 exit would cut the trade eight hours before the MCX close")
    assert not exits[tod < 15 * 60 + 25].any()

    entries = np.flatnonzero(sig["signal"].to_numpy() > 0)
    assert len(entries) == 2, "one breakout per session"
    assert tod[entries[0]] == OPEN_TOD + 15, (
        "the 09:00-09:15 range breaks on the 09:15 bar")
    assert tod[entries[0]] > OPEN_TOD


def test_variants_inherit_the_markets_close_without_touching_india():
    mcx = orb_improvement_variants(session_tz="Asia/Kolkata", exit_tod="23:25")
    assert all(s.overrides["strategy.params.exit_tod"] == "23:25" for s in mcx)
    nse = orb_improvement_variants(session_tz="Asia/Kolkata", exit_tod="15:25")
    assert all(s.overrides["strategy.params.exit_tod"] == "15:25" for s in nse)
    assert len(nse) == len(mcx)
    plain = orb_improvement_variants()
    assert "strategy.params.exit_tod" not in plain[0].overrides, (
        "with no market supplied the strategy's own default still applies")


def test_synthetic_mcx_bars_run_to_the_commodity_close():
    df = basket(symbols=["GOLD"], n_bars=1_500, timeframe="5m")["GOLD"]
    hours = set(df.index.hour.unique())
    assert 9 in hours and 23 in hours, (
        "the generator must not stop at an equity close for an MCX symbol")


def test_the_indian_option_path_keeps_its_own_session():
    """The option sweep is an NSE ORB premium model. MCX must not change it."""
    from tvlab.backtest.options_sim import default_option_sweep

    c = load_config(market="indian_equities", style="intraday")
    assert c.universe.market == "indian_equities"
    assert market_session(c.universe.market) == ("Asia/Kolkata", "15:25")
    assert len(default_option_sweep()) >= 1
