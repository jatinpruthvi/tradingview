"""MCX end to end: contract symbols, the session guard, and a run on the fixture.

The fixture is a documented random walk, not MCX prices (see
``tests/fixtures/mcx/README.md``), so nothing here asserts that the rule makes
money. What it asserts is that an MCX run is *a commodity run*: contracts that
decode, a session that starts at 09:00 and ends at 23:25, annualisation on the
MCX calendar, and a roll seam that is reported rather than stitched away.

The isolation claim - that none of this touches the NSE option path - is checked
by ``scripts/ab_option_isolation.py`` against the pre-MCX tree; the smoke check
below keeps it from regressing silently.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest

from tvlab.config import CONFIG_DIR, load_config
from tvlab.data.base import MARKET_OPENS, bars_per_year, market_clock, market_session
from tvlab.data.csv_source import CsvSource
from tvlab.data.mcx import (
    group_by_underlying,
    parse_contract,
    roll_gap_pct,
    stitch_continuous,
    underlying_of,
)
from tvlab.data.store import _apply_session_guard
from tvlab.pipeline import run_study

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mcx"
PRESET = CONFIG_DIR / "presets" / "mcx_orb.yaml"
IST = "Asia/Kolkata"
LAST_BAR_TOD = 23 * 60 + 25      # 23:25, the bar that closes the session
NSE_EXIT_TOD = 15 * 60 + 25      # 15:25, the exit the option path uses


def _cfg(**overrides):
    cfg = load_config(market="mcx_commodities", style="intraday", config_path=PRESET)
    return cfg.merge({
        "data.source": "csv",
        "data.csv_root": str(FIXTURE),
        **overrides,
    })


def _flat_frame(stamps) -> pd.DataFrame:
    return pd.DataFrame(
        {"open": 1.0, "high": 1.02, "low": 0.98, "close": 1.0, "volume": 10.0},
        index=pd.DatetimeIndex(stamps),
    )


def _tods(index) -> pd.Series:
    local = pd.DatetimeIndex(pd.to_datetime(index, utc=True)).tz_convert(IST)
    return pd.Series(local.hour * 60 + local.minute, index=local)


# --------------------------------------------------------------- contract names
def test_a_contract_symbol_decodes_to_underlying_and_expiry():
    c = parse_contract("GOLD27FEB")
    assert (c.underlying, c.year, c.month) == ("GOLD", 2027, 2)
    suffixed = parse_contract("GOLD27FEBFUT")
    assert (suffixed.underlying, suffixed.year, suffixed.month) == (
        c.underlying, c.year, c.month), "the FUT suffix is the same contract"
    # the MCX-native spelling states the day as well
    day = parse_contract("GOLD28FEB27")
    assert (day.underlying, day.year, day.month, day.day) == ("GOLD", 2027, 2, 28)
    assert c.label == "GOLD Feb 2027"


def test_a_mini_contract_is_not_filed_under_the_full_size_one():
    """GOLDM (mini) and SILVERMIC start with GOLD/SILVER; a prefix match merges them."""
    assert underlying_of("GOLDM27FEB") == "GOLDM"
    assert underlying_of("SILVERMIC27MAR") == "SILVERMIC"
    assert underlying_of("GOLD27FEB") == "GOLD"


def test_an_equity_symbol_is_left_alone():
    assert parse_contract("RELIANCE.NS") is None
    assert parse_contract("GOLD") is None, "an underlying is not a contract"
    assert underlying_of("RELIANCE.NS") == "RELIANCE.NS"


def test_contracts_group_by_underlying_in_expiry_order():
    groups = group_by_underlying(["GOLD27FEB", "GOLD27JAN", "CRUDEOIL27JAN"])
    assert sorted(groups) == ["CRUDEOIL", "GOLD"]
    assert groups["GOLD"] == ["GOLD27JAN", "GOLD27FEB"]


def test_the_mcx_universe_lists_contracts_not_underlyings():
    cfg = _cfg()
    for sym in cfg.universe.symbols:
        assert parse_contract(sym) is not None, (
            f"{sym} is an underlying; a commodity market trades contracts, and an "
            f"unlabelled file cannot be ordered against its neighbours")


# ------------------------------------------------------------------- the fixture
def test_the_fixture_sits_inside_the_mcx_session():
    files = sorted(FIXTURE.glob("*.csv"))
    assert files, "the checked-in MCX fixture is missing"
    for path in files:
        df = pd.read_csv(path)
        df.index = pd.to_datetime(df.pop("timestamp"), utc=True)
        tod = _tods(df.index)
        assert tod.min() == 9 * 60, f"{path.name} does not open at 09:00 IST"
        assert tod.max() == LAST_BAR_TOD, f"{path.name} runs past the 23:25 close"
        per_session = df.groupby(df.index.normalize()).size()
        assert (per_session == 174).all(), (
            f"{path.name}: short sessions {per_session[per_session != 174].to_dict()}")


def test_stitching_reports_the_carry_at_the_roll():
    src = CsvSource(FIXTURE)
    frames = {s: src.fetch_ohlcv(s, "5m") for s in ("GOLD27JAN", "GOLD27FEB")}
    stitched, rolls = stitch_continuous(frames)
    assert len(rolls) == 1, "one seam between two contracts"
    seam = rolls.iloc[0]
    assert (seam["from_contract"], seam["to_contract"]) == ("GOLD27JAN", "GOLD27FEB")
    assert seam["gap_pct"] == pytest.approx(roll_gap_pct(seam["from_close"],
                                                         seam["to_open"]))
    assert seam["gap_pct"] > 0.003, "the fixture carries a documented +0.6% Feb carry"
    assert stitched.index.is_monotonic_increasing
    assert stitched.attrs["contracts"] == ["GOLD27JAN", "GOLD27FEB"]


def test_stitching_refuses_a_symbol_it_cannot_order():
    with pytest.raises(ValueError, match="not an MCX contract"):
        stitch_continuous({"GOLD": pd.DataFrame()})


# -------------------------------------------------------------- the session guard
def test_bars_outside_the_session_are_dropped_for_mcx_only():
    stamps = list(pd.date_range("2026-11-24 02:00", periods=1, freq="5min", tz=IST))
    stamps += list(pd.date_range("2026-11-24 09:00", "2026-11-24 23:30",
                                 freq="5min", tz=IST))
    guarded = _apply_session_guard(_flat_frame(stamps), "5m", "mcx_commodities")
    assert len(guarded) == 174, "the 02:00 bar and the 23:30 bar are not session bars"
    assert _tods(guarded.index).max() == LAST_BAR_TOD

    nse = _flat_frame(list(pd.date_range("2026-11-24 09:15", "2026-11-24 15:30",
                                        freq="5min", tz=IST)))
    assert len(_apply_session_guard(nse, "5m", "indian_equities")) == len(nse), (
        "the NSE path must not lose bars to an MCX guard")


def test_a_truncated_session_is_reported_not_silently_traded(caplog):
    stamps = pd.date_range("2026-11-24 09:00", "2026-11-24 15:00", freq="5min", tz=IST)
    with caplog.at_level(logging.WARNING, logger="tvlab.data.store"):
        _apply_session_guard(_flat_frame(stamps), "5m", "mcx_commodities")
    assert any("truncated" in r.message for r in caplog.records)


def test_the_mcx_clock_is_declared_where_the_guard_reads_it():
    tz, open_min, exit_min = market_clock("mcx_commodities")
    assert tz == IST and open_min == 9 * 60 and exit_min == LAST_BAR_TOD
    assert MARKET_OPENS["mcx"] == "09:00"
    assert market_session("mcx_commodities") == (IST, "23:25")


# ---------------------------------------------------------------- the whole run
def test_the_mcx_study_runs_end_to_end_on_contract_bars():
    st = run_study(
        _cfg(), with_benchmark=False,
        symbols=["GOLD27JAN", "GOLD27FEB", "SILVER27MAR", "CRUDEOIL27JAN"],
    )
    assert st.symbols, "the fixture produced no symbol"
    for s in st.symbols:
        assert s.bars_per_year == pytest.approx(bars_per_year("5m", "mcx_commodities"))
    assert st.portfolio_metrics["n_trades"] > 10, "an ORB session with no breakouts"

    trades = pd.concat([s.trades for s in st.symbols if not s.trades.empty])
    exits = pd.to_datetime(trades["exit_time"], utc=True)
    tod = _tods(exits).to_numpy()
    assert tod.max() <= LAST_BAR_TOD, "a trade held past the MCX close"
    assert not ((tod == NSE_EXIT_TOD)).any(), (
        "an MCX trade exited at the NSE close - the session clock did not follow the market")

    session_exits = tod[trades["exit_reason"].to_numpy() == "session_exit"]
    if len(session_exits):
        assert (session_exits == LAST_BAR_TOD).all()


def test_every_contract_in_the_preset_can_trade():
    """A five-contract universe must trade five contracts.

    ``max_open_positions: 3`` dropped CRUDEOIL and NATURALGAS by weight-ranking
    and renormalised the three survivors up, so the "commodity" book was bullion
    only and a quarter of the account never left cash - while the report still
    printed an ROI as if the configured universe had been traded. The cap is now
    the size of the universe; this pins that, so a future cap cannot silently
    shrink the book again.
    """
    st = run_study(_cfg(), with_benchmark=False)
    alloc = st.allocation or {}
    assert not alloc.get("caps_applied"), alloc.get("caps_applied")
    assert alloc.get("total_weight_pct") == pytest.approx(100.0)
    assert not st.unallocated, st.unallocated

    traded = {s.symbol: len(s.trades) for s in st.symbols}
    assert len(traded) == 5, traded
    assert all(n > 0 for n in traded.values()), traded


def test_the_option_path_is_untouched_by_the_mcx_market():
    from tvlab.backtest.options_sim import default_option_sweep

    nse = load_config(market="indian_equities", style="intraday")
    assert market_session(nse.universe.market) == (IST, "15:25")
    assert nse.periods_per_year() == pytest.approx(18_900.0), (
        "the NSE 5m factor is the one the annualisation fix had to land on")
    assert nse.universe.exchange != "MCX"
    assert not any(parse_contract(s) for s in nse.universe.symbols), (
        "an NSE universe must not contain MCX contracts")
    assert "mcx" not in str(nse.data.csv_root), (
        "an NSE run must not need the MCX fixture to exist")
    assert len(default_option_sweep()) >= 1
