"""Tests for the Dhan history source (docs/SIGNAL_QUALITY_PLAN.md item 3).

The transport is stubbed: what is under test is the request contract, the
chunking and the parser, not Dhan's availability. The source is *parked* - it
refuses to construct without an explicit opt-in - so every test here opts in and
one test asserts the gate.
"""
import logging

import pandas as pd
import pytest
from click.testing import CliRunner

from tvlab.cli import cli
from tvlab.config import load_config
from tvlab.data.base import DataError
from tvlab.data.dhan_chain import DhanCredentials, DhanUnderlyingSpec
from tvlab.data.dhan_history import DhanHistorySource, _chunks, _frame_from_arrays
from tvlab.data.store import DataStore


@pytest.fixture(autouse=True)
def _opt_in(monkeypatch):
    """Parked, not shipped: each test states that it is opting in."""
    monkeypatch.setenv(DhanHistorySource.UNVERIFIED_ENV, "1")


def _payload(from_date, to_date, bars=2):
    start = pd.Timestamp(f"{from_date} 09:15", tz="Asia/Kolkata")
    stamps = [int((start + pd.Timedelta(minutes=5 * i)).timestamp()) for i in range(bars)]
    return {
        "open": [100.0] * bars, "high": [101.0] * bars, "low": [99.0] * bars,
        "close": [100.5] * bars, "volume": [1000.0] * bars, "timestamp": stamps,
    }


def _source(calls, bars=2):
    def request(path, body):
        calls.append((path, body))
        return _payload(body["fromDate"], body["toDate"], bars)

    return DhanHistorySource(
        credentials=DhanCredentials("client", "token"), request_fn=request,
        max_intraday_days=90,
    )


def test_intraday_pull_is_chunked_at_the_documented_limit():
    calls = []
    src = _source(calls)
    # Equities resolve through the scrip master; registering the spec by hand is
    # the same path a real DHAN_INSTRUMENT_MASTER load takes.
    src.adapter.register_spec(DhanUnderlyingSpec("RELIANCE", 2885, "NSE_EQ"))
    df = src.fetch_ohlcv("RELIANCE.NS", "5m", start="2026-01-01", end="2026-06-30")
    assert len(calls) == 3, "181 days at 90 days per request"
    assert {c[0] for c in calls} == {"/charts/intraday"}
    assert all(c[1]["interval"] == "5" for c in calls)
    assert all(c[1]["instrument"] == "EQUITY" for c in calls)
    assert all(c[1]["exchangeSegment"] == "NSE_EQ" for c in calls)
    assert df.index.tz is not None
    assert df.index.is_monotonic_increasing
    assert list(df.columns[:5]) == ["open", "high", "low", "close", "volume"]
    assert df.attrs["requests"] == 3


def test_index_symbols_map_to_the_index_segment():
    calls = []
    src = _source(calls)
    src.fetch_ohlcv("^NSEI", "15m", start="2026-11-01", end="2026-11-10")
    body = calls[0][1]
    assert body["securityId"] == "13"
    assert body["exchangeSegment"] == "IDX_I"
    assert body["instrument"] == "INDEX"
    assert body["interval"] == "15"


def test_daily_bars_use_the_historical_endpoint():
    calls = []
    src = _source(calls)
    df = src.fetch_ohlcv("NIFTY", "1d", start="2026-01-01", end="2026-01-31")
    assert len(calls) == 1
    assert calls[0][0] == "/charts/historical"
    assert "interval" not in calls[0][1]
    assert calls[0][1]["expiryCode"] == 0
    assert len(df) == 2


def test_unsupported_timeframe_is_refused_with_the_alternatives():
    with pytest.raises(DataError, match="cannot serve timeframe"):
        _source([]).fetch_ohlcv("NIFTY", "7m", start="2026-01-01", end="2026-01-02")


def test_unmapped_symbol_explains_what_is_missing():
    with pytest.raises(DataError, match="DHAN_INSTRUMENT_MASTER"):
        _source([]).fetch_ohlcv("NOSUCHNAME", "5m", start="2026-01-01", end="2026-01-02")


def test_empty_payload_is_an_error_not_an_empty_frame():
    with pytest.raises(DataError, match="no 5m bars"):
        DhanHistorySource(request_fn=lambda p, b: _payload(b["fromDate"], b["toDate"], 0),
                          credentials=DhanCredentials("c", "t")
                          ).fetch_ohlcv("NIFTY", "5m", start="2026-01-01", end="2026-01-02")


def test_payload_missing_arrays_names_what_arrived():
    with pytest.raises(DataError, match="missing"):
        _frame_from_arrays({"status": "success", "data": []}, "NIFTY")


def test_chunks_are_half_open_and_cover_the_range():
    dates = _chunks(pd.Timestamp("2026-01-01").date(), pd.Timestamp("2026-03-31").date(), 90)
    assert dates[0][0] == pd.Timestamp("2026-01-01").date()
    assert dates[-1][1] == pd.Timestamp("2026-03-31").date()
    for (a, _), (b, _) in zip(dates, dates[1:]):
        assert b > a


def test_the_source_is_parked_until_someone_runs_it_live(monkeypatch):
    """Item 3 is parked: constructing it must fail without an explicit opt-in."""
    monkeypatch.delenv(DhanHistorySource.UNVERIFIED_ENV, raising=False)
    with pytest.raises(DataError, match="to try the live API"):
        DhanHistorySource(credentials=DhanCredentials("client", "token"))


def test_store_registers_the_dhan_source():
    cfg = load_config(market="indian_equities", style="intraday")
    src = DataStore(cfg)._build_source("dhan")
    assert isinstance(src, DhanHistorySource)
    assert src.name == "dhan"


def test_the_documented_verify_command_reaches_the_gate(monkeypatch, caplog):
    """The README and the gate message both print `tvlab data --data-source dhan`.

    Click rejects an unknown choice before any code runs, so a parked source
    missing from the choice list would make its own instructions a lie. This
    asserts the command parses and then stops at the gate, not at click.
    """
    monkeypatch.delenv(DhanHistorySource.UNVERIFIED_ENV, raising=False)
    with caplog.at_level(logging.WARNING):
        result = CliRunner().invoke(
            cli,
            ["study", "--market", "indian_equities", "--style", "intraday",
             "--data-source", "dhan", "--symbols", "RELIANCE.NS",
             "--no-walk-forward", "--no-monte-carlo", "--no-nulls", "--no-costs"],
        )
    assert "Invalid value" not in result.output
    assert result.exit_code != 0
    # The refusal has to survive to the user. `data` cuts a failed symbol's
    # error to 60 characters in its table; `study` logs the message whole.
    assert "to try the live API" in caplog.text
    assert "TVLAB_DHAN_HISTORY_UNVERIFIED=1" in caplog.text
