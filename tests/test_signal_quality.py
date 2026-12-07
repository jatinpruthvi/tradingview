"""Tests for the items in docs/SIGNAL_QUALITY_PLAN.md.

Each test names the item it covers, so a failure points at the plan entry rather
than at "some new code".
"""
import json

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from tvlab.backtest.options_sim import OptionSimConfig, premium_exit_grid
from tvlab.cli import cli
from tvlab.data.base import DataError
from tvlab.data.store import (
    DataStore,
    _intraday_cache_session,
    _strip_partial_trailing_bars,
)
from tvlab.screener.breadth import attach_breadth, breadth_by_session
from tvlab.screener.options_scan import OptionFilterConfig, evaluate_option_candidate
from tvlab.screener.scan_log import (
    RECORD_COLUMNS,
    append_scan_log,
    load_scan_log,
    plan_fill_rate,
    record_from_candidate,
    veto_audit,
)
from tvlab.strategy import get
from tvlab.variants import orb_improvement_variants

IST = "Asia/Kolkata"


# --------------------------------------------------------------------- helpers
def _opt(**overrides):
    base = {
        "option_type": "CE", "strike": 1000.0, "ltp": 50.0,
        "bid": 49.9, "ask": 50.1, "spread_pct": 0.40,
        "oi": 9000, "volume": 9000, "strike_iv": 20.0, "atm_iv": 20.0, "delta": 0.60,
    }
    base.update(overrides)
    return base


def _cand(symbol="AAA", as_of="10:30", side=1, cur_r=0.10, atm_iv=20.0, rv20=30.0,
          option=None, **kw):
    return evaluate_option_candidate(
        symbol=symbol, as_of_ist=as_of, spot=1000.0, or_low=990.0, or_high=999.0,
        side=side, orb_time="10:00", breakout_level=999.0, underlying_stop=990.0,
        cur_r=cur_r, stopped=False, htf_trend=side, index_htf_trend=side, rv20_pct=rv20,
        option=option or _opt(atm_iv=atm_iv),
        ltp={"res_strike": 1100.0, "res_state": "WTT", "sup_strike": 900.0,
             "sup_state": "WTT", "coa_regime": "BULLISH"},
        **kw,
    )


def _daily(rising: bool, n=6):
    closes = np.linspace(10, 15, n) if rising else np.linspace(15, 10, n)
    idx = pd.bdate_range("2026-01-05", periods=n)
    return pd.DataFrame({"open": closes, "high": closes + 0.1, "low": closes - 0.1,
                         "close": closes, "volume": np.full(n, 1000.0)}, index=idx)


def _orb_frame(direction="up", sessions=2, bars=75, range_bars=3):
    rows, idx = [], []
    prev = 100.0
    for s in range(sessions):
        base = prev
        d = pd.bdate_range("2026-01-05", periods=sessions)[s]
        start = d + pd.Timedelta(hours=9, minutes=15)
        for b in range(bars):
            idx.append(start + pd.Timedelta(minutes=5 * b))
            if b < range_bars:
                o = c = base
                hi, lo = base + 0.5, base - 0.5
            else:
                step = (b - range_bars + 1) * (0.5 if direction == "up" else -0.5)
                c = base + (0.5 if direction == "up" else -0.5) + step
                o = c - (0.5 if direction == "up" else -0.5)
                hi, lo = max(o, c) + 0.05, min(o, c) - 0.05
            rows.append({"open": o, "high": hi, "low": lo, "close": c, "volume": 10_000.0})
        prev = rows[-1]["close"]
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx, tz=IST))


# ------------------------------------------------------------------ item 1
def _measured_stop_modes():
    modes = {"opposite"}  # the strategy's own default, i.e. the measured baseline
    for spec in orb_improvement_variants():
        value = spec.overrides.get("strategy.params.stop_mode")
        if value:
            modes.add(str(value))
    return modes


def _measured_chase_caps():
    caps = {None}  # baseline applies no chase cap
    for spec in orb_improvement_variants():
        value = spec.overrides.get("strategy.params.max_chase_ratio")
        if value is not None:
            caps.add(float(value))
    return caps


def test_live_scan_defaults_match_a_measured_variant():
    """Item 1: the live rule must be a rule that was measured, not a fourth one."""
    rules = OptionFilterConfig()
    assert rules.stop_mode in _measured_stop_modes()
    assert rules.max_chase_ratio in _measured_chase_caps()
    # the old silent default is now an explicit, DSR-charged trial
    assert "midpoint" in _measured_stop_modes()


def test_cli_options_scan_defaults_are_the_measured_ones():
    scan = cli.commands["options"].commands["scan"]
    defaults = {p.name: p.default for p in scan.params}
    assert defaults["stop_mode"] == "midpoint_on_wide"
    assert defaults["max_chase"] == 0.75


# ------------------------------------------------------------------ item 2
def test_scan_log_record_covers_every_column_and_is_json_clean():
    rec = record_from_candidate(_cand(), session="2026-12-01")
    assert set(rec) == set(RECORD_COLUMNS)
    assert rec["session"] == "2026-12-01"
    assert rec["approved"] is True
    assert rec["vetoes"] == []
    json.dumps(rec)  # a row that cannot serialise is a row that cannot be scored


def test_scan_log_nan_becomes_none_not_nan_literal():
    rec = record_from_candidate(_cand(), session="2026-12-01")
    assert all(v is None or not (isinstance(v, float) and np.isnan(v)) for v in rec.values())


def test_scan_log_stamps_the_ist_session_not_the_local_one(monkeypatch):
    """Item 2: `as_of_ist` is HH:MM, so the date came from the local clock."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from tvlab.screener import scan_log

    fixed = datetime(2026, 12, 1, 11, 9, 46, tzinfo=ZoneInfo("Asia/Kolkata"))
    monkeypatch.setattr(scan_log, "_now_ist", lambda: fixed)

    rec = record_from_candidate(_cand(as_of="11:05"))
    assert rec["session"] == "2026-12-01"
    assert rec["scanned_at"] == "2026-12-01T11:09:46+05:30"
    # a caller that hands over a full timestamp still wins over the clock
    rec = record_from_candidate(_cand(as_of="2026-11-28 10:30"))
    assert rec["session"] == "2026-11-28"


def test_scan_log_default_is_repo_relative_not_cwd_relative():
    """A relative default logged wherever the process happened to start."""
    from tvlab.config import REPO_ROOT
    from tvlab.screener.scan_log import DEFAULT_SCAN_LOG

    assert DEFAULT_SCAN_LOG.is_absolute()
    assert DEFAULT_SCAN_LOG == REPO_ROOT / "data" / "scan_log.jsonl"
    opt = next(p for p in cli.commands["options"].commands["scan"].params
               if p.name == "log_to")
    assert opt.default == DEFAULT_SCAN_LOG, "the CLI must not hold a relative default"


def test_append_scan_log_writes_once_then_dedupes(tmp_path):
    path = tmp_path / "scan.jsonl"
    rows = [_cand("AAA"), _cand("BBB", atm_iv=40.0, rv20=20.0)]
    assert append_scan_log(path, rows) == 2
    assert append_scan_log(path, rows) == 0, "re-running the same scan must not double count"
    df = load_scan_log(path)
    assert len(df) == 2
    assert set(df["symbol"]) == {"AAA", "BBB"}
    assert append_scan_log(None, rows) == 0, "--no-log must write nothing"


def test_veto_audit_flags_a_veto_that_removed_the_better_rows():
    log = pd.DataFrame([
        {"session": "2026-12-01", "symbol": "AAA", "approved": True, "vetoes": []},
        {"session": "2026-12-01", "symbol": "BBB", "approved": False,
         "vetoes": ["iv_too_rich(2.00>1.05)"]},
    ])
    forward = {("2026-12-01", "AAA"): 30.0, ("2026-12-01", "BBB"): 90.0}
    audit = veto_audit(log, forward).set_index("veto")
    row = audit.loc["iv_too_rich"]
    assert row["n_vetoed"] == 1
    assert row["keep_pct"] == 50.0
    assert row["vetoed_mean_bp"] == 90.0
    assert row["passed_mean_bp"] == 30.0
    assert row["delta_bp"] == 60.0, "positive delta = the veto removed winners"


def test_veto_audit_accepts_a_multiindexed_forward_series():
    log = pd.DataFrame([
        {"session": "2026-12-01", "symbol": "AAA", "approved": True, "vetoes": []},
        {"session": "2026-12-01", "symbol": "BBB", "approved": False,
         "vetoes": ["low_option_oi(100<2000)"]},
    ])
    idx = pd.MultiIndex.from_tuples([("2026-12-01", "AAA"), ("2026-12-01", "BBB")])
    audit = veto_audit(log, pd.Series([10.0, -40.0], index=idx))
    assert audit.loc[0, "veto"] == "low_option_oi"
    assert audit.loc[0, "delta_bp"] == -50.0


def test_plan_fill_rate_counts_a_limit_that_was_paid():
    log = pd.DataFrame([
        {"session": "2026-12-01", "symbol": "AAA", "as_of_ist": "10:30",
         "scanned_at": "2026-12-01T10:30:00", "opt_entry_limit": 50.0,
         "option_ltp": 55.0, "opt_fill_status": "passive"},
        {"session": "2026-12-01", "symbol": "AAA", "as_of_ist": "10:45",
         "scanned_at": "2026-12-01T10:45:00", "opt_entry_limit": 50.0,
         "option_ltp": 49.0, "opt_fill_status": "passive"},
        {"session": "2026-12-01", "symbol": "BBB", "as_of_ist": "10:30",
         "scanned_at": "2026-12-01T10:30:00", "opt_entry_limit": 20.0,
         "option_ltp": 20.0, "opt_fill_status": "passive"},
        {"session": "2026-12-01", "symbol": "BBB", "as_of_ist": "10:45",
         "scanned_at": "2026-12-01T10:45:00", "opt_entry_limit": 20.0,
         "option_ltp": 22.0, "opt_fill_status": "passive"},
    ])
    stats = plan_fill_rate(log)
    assert stats["passive_plans"] == 2
    assert stats["filled"] == 1
    assert stats["fill_rate_pct"] == 50.0

def test_plan_fill_rate_does_not_pair_two_different_contracts():
    log = pd.DataFrame([
        {"session": "2026-12-01", "symbol": "AAA", "as_of_ist": "10:30",
         "scanned_at": "2026-12-01T10:30:00", "opt_entry_limit": 100.0,
         "option_ltp": 110.0, "opt_fill_status": "passive",
         "strike": 500.0, "option_type": "CE"},
        {"session": "2026-12-01", "symbol": "AAA", "as_of_ist": "10:45",
         "scanned_at": "2026-12-01T10:45:00", "opt_entry_limit": 100.0,
         "option_ltp": 50.0, "opt_fill_status": "passive",
         "strike": 400.0, "option_type": "PE"},
    ])
    stats = plan_fill_rate(log)
    assert stats["passive_plans"] == 0 and stats["filled"] == 0,         "the next snapshot priced the other side of the trade, not this limit"


# ------------------------------------------------------------------ item 4
def _bar_frame(last: str):
    idx = pd.DatetimeIndex([
        pd.Timestamp(f"2026-12-01 09:15", tz=IST),
        pd.Timestamp(f"2026-12-01 09:20", tz=IST),
        pd.Timestamp(f"2026-12-01 {last}", tz=IST),
    ])
    return pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5,
                         "volume": 10.0}, index=idx)


def test_partial_bar_with_a_wall_clock_second_is_stripped():
    out = _strip_partial_trailing_bars(_bar_frame("09:25:47"), "5m")
    assert len(out) == 2
    assert out.index[-1].minute == 20


def test_complete_bars_are_never_touched_and_daily_is_exempt():
    assert len(_strip_partial_trailing_bars(_bar_frame("09:25:00"), "5m")) == 3
    # NSE 60-minute bars start at 09:15, so off-the-hour is normal, not partial
    assert len(_strip_partial_trailing_bars(_bar_frame("10:15:00"), "60m")) == 3
    assert len(_strip_partial_trailing_bars(_bar_frame("09:25:47"), "1d")) == 3


def test_intraday_cache_keys_are_session_dated_daily_keys_are_not(cfg):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    today = datetime.now(ZoneInfo(IST)).strftime("%Y-%m-%d")
    assert _intraday_cache_session("5m", "indian_equities") == today
    assert _intraday_cache_session("1d", "indian_equities") == ""
    # A 24/7 market has no session to date: a crypto 4h frame is continuous,
    # so a calendar date would expire it every midnight and refetch the same
    # series. Session-dating is for markets whose bars belong to a session.
    assert _intraday_cache_session("4h", "crypto") == ""
    assert _intraday_cache_session("5m", "crypto") == ""
    assert _intraday_cache_session("4h", "indian_equities") != ""
    store = DataStore(cfg)
    daily = store._cache_key("AAA", "1d", None, None, None, "synthetic")
    assert store._cache_key("AAA", "1d", None, None, None, "synthetic") == daily
    assert store._cache_key("AAA", "5m", None, None, None, "synthetic") != daily


def test_store_strips_the_live_bar_from_whatever_it_fetches(cfg):
    class _Src:
        name = "fake"

        def fetch_ohlcv(self, symbol, timeframe="5m", start=None, end=None, limit=None):
            frames = []
            for d in pd.bdate_range("2026-11-20", periods=3):
                start_ts = d + pd.Timedelta(hours=9, minutes=15)
                idx = pd.DatetimeIndex(
                    [start_ts + pd.Timedelta(minutes=5 * b) for b in range(75)], tz=IST)
                frames.append(pd.DataFrame({"open": 1.0, "high": 1.1, "low": 0.9,
                                            "close": 1.0, "volume": 100.0}, index=idx))
            df = pd.concat(frames)
            df.loc[df.index[-1] + pd.Timedelta(minutes=5, seconds=47)] = df.iloc[-1]
            return df

        def list_symbols(self):
            return []

    store = DataStore(cfg)
    store._sources["fake"] = _Src()
    df = store.ohlcv("FAKE.NS", "5m", use_cache=False, source="fake")
    assert df.index[-1].second == 0, "the mid-fetch bar must never reach a caller"
    assert df.index[-1] == pd.Timestamp("2026-11-24 15:25", tz=IST)
    assert len(df) == 225


# ------------------------------------------------------------------ item 5
def test_breadth_is_the_share_of_names_above_their_own_trend():
    breadth = breadth_by_session({"A": _daily(True), "B": _daily(True), "C": _daily(False)},
                                 lookback=2)
    assert breadth.iloc[-1] == pytest.approx(2.0 / 3.0)
    assert breadth.notna().sum() >= 1


def test_breadth_refuses_to_be_one_name():
    with pytest.raises(DataError):
        breadth_by_session({"A": _daily(True)}, lookback=2, min_names=3)


def test_attach_breadth_shifts_one_session_so_a_bar_cannot_see_its_own_close():
    frame = _daily(True)
    series = pd.Series({frame.index[0]: 1.0, frame.index[1]: 0.0, frame.index[2]: 1.0})
    out = attach_breadth(frame, series)
    assert out["_breadth"].iloc[1] == 1.0   # session 0's value
    assert out["_breadth"].iloc[2] == 0.0   # session 1's value, not session 2's
    assert np.isnan(out["_breadth"].iloc[0]), "no breadth exists before the first close"


def test_orb_raises_rather_than_silently_not_gating():
    strat = get("orb")({"allow_short": True, "breadth_min": 0.55})
    with pytest.raises(ValueError, match="_breadth"):
        strat.signals(_orb_frame())


def test_orb_breadth_gate_blocks_and_allows_long_breakouts():
    frame = _orb_frame()
    weak = frame.copy()
    weak["_breadth"] = 0.20
    strong = frame.copy()
    strong["_breadth"] = 0.90
    blocked = get("orb")({"allow_short": True, "breadth_min": 0.55}).signals(weak)
    allowed = get("orb")({"allow_short": True, "breadth_min": 0.55}).signals(strong)
    assert (blocked["signal"] == 0).all()
    assert (allowed["signal"] > 0).any()


def test_an_undefined_breadth_passes_the_gate():
    """No breadth number for a bar means no gate for that bar, not a silent block.

    Failing closed would delete the EMA warm-up (the first `lookback` sessions of
    every run) and look like a filter that works.
    """
    frame = _orb_frame()
    frame["_breadth"] = np.nan
    sig = get("orb")({"allow_short": True, "breadth_min": 0.55}).signals(frame)
    assert (sig["signal"] > 0).any()


class _StubStore:
    """Just enough of DataStore for run_study: frames in, None bias out."""

    def __init__(self, frames):
        self.frames = frames

    def ohlcv(self, symbol, timeframe=None, source=None, **kwargs):
        return self.frames[str(symbol)]

    def bias_frame(self, symbol, source=None):
        return None


def test_run_study_injects_breadth_and_the_gate_reaches_the_strategy():
    """Item 5: the gate must be fed by the pipeline, not only by a hand-built column.

    Two rising names and one falling: breadth settles at 2/3 once the EMA warms up.
    A gate demanding 55% lets every long through; one demanding 70% blocks every
    session whose breadth is known, and passes the warm-up sessions where it is not
    (see ``test_an_undefined_breadth_passes_the_gate``). If the injection were
    missing the gated arms would raise, so the test cannot pass by accident.
    """
    from tvlab.config import load_config
    from tvlab.pipeline import run_study

    sessions = 26
    frames = {
        "AAA.NS": _orb_frame(direction="up", sessions=sessions),
        "BBB.NS": _orb_frame(direction="up", sessions=sessions),
        "CCC.NS": _orb_frame(direction="down", sessions=sessions),
    }
    cfg = load_config(market="indian_equities", style="intraday")
    syms = list(frames)

    def study(**params):
        merged = cfg.merge({"strategy.name": "orb",
                            "strategy.params.session_tz": IST,
                            "strategy.params.allow_short": False,
                            **params})
        return run_study(merged, symbols=syms, store=_StubStore(frames),
                         with_benchmark=False, n_trials=1)

    def n_trades(st):
        return (st.portfolio_metrics or {}).get("n_trades", 0)

    baseline = n_trades(study())
    assert baseline > 0, "the fixture must trade, or this test proves nothing"

    allowed = n_trades(study(**{"strategy.params.breadth_min": 0.55,
                                "strategy.params.breadth_max": 0.45}))
    assert allowed == baseline, "2/3 of names are above trend, so 55% blocks nothing"

    blocked = n_trades(study(**{"strategy.params.breadth_min": 0.70}))
    assert 0 < blocked < baseline, \
        "a 70% requirement must remove the sessions where breadth is known"


# ------------------------------------------------------------------ item 7
def test_premium_grid_is_nine_isolated_trials():
    grid = premium_exit_grid()
    assert len(grid) == 9
    assert len({c.name for c in grid}) == 9
    base = OptionSimConfig()
    assert {c.premium_stop_pct for c in grid} == {0.25, 0.40, 0.60}
    assert None in {c.premium_target_mult for c in grid}
    for cfg in grid:  # everything else must be held identical
        assert cfg.target_delta == base.target_delta
        assert cfg.dte_days == base.dte_days
        assert cfg.max_hold_bars == base.max_hold_bars


def test_options_command_exposes_the_grid_flag():
    out = CliRunner().invoke(cli, ["options", "--help"])
    assert out.exit_code == 0
    assert "--premium-grid" in out.output


# ------------------------------------------------------------------ item 8
def test_plan_says_when_the_limit_needs_a_pullback():
    c = _cand(option=_opt(bid=49.9, ask=50.1, spread_pct=0.40))
    assert c.opt_entry_limit == pytest.approx(50.05)
    assert c.opt_fill_status == "passive"
    assert c.to_dict()["opt_fill_status"] == "passive"


def test_plan_says_when_the_limit_is_marketable():
    # mid + one tick lands exactly on the ask (prices are snapped to the 0.05 tick)
    c = _cand(option=_opt(bid=49.95, ask=50.05, spread_pct=0.20))
    assert c.opt_entry_limit == pytest.approx(50.05)
    assert c.opt_fill_status == "marketable"


def test_plan_fill_status_survives_the_json_payload():
    rec = record_from_candidate(_cand(), session="2026-12-01")
    assert rec["opt_fill_status"] in ("marketable", "passive", "unknown")


def test_forward_bp_from_bars_and_options_audit_cli(monkeypatch, tmp_path):
    from tvlab.screener.scan_log import append_scan_log, forward_bp_from_bars

    idx = pd.DatetimeIndex([
        pd.Timestamp("2026-12-01 10:00", tz=IST),
        pd.Timestamp("2026-12-01 15:25", tz=IST),
    ])
    bars = {
        "AAA": pd.DataFrame({"open": [1000.0, 1020.0], "high": [1010.0, 1030.0],
                             "low": [995.0, 1015.0], "close": [1000.0, 1020.0],
                             "volume": [1000.0, 1000.0]}, index=idx),
        "BBB": pd.DataFrame({"open": [1000.0, 990.0], "high": [1005.0, 995.0],
                             "low": [990.0, 985.0], "close": [1000.0, 990.0],
                             "volume": [1000.0, 1000.0]}, index=idx),
    }
    log_path = tmp_path / "scan.jsonl"
    append_scan_log(log_path, [
        _cand("AAA"),
        _cand("BBB", atm_iv=40.0, rv20=20.0),
    ], session="2026-12-01")

    from tvlab.screener.scan_log import load_scan_log
    log_df = load_scan_log(log_path)
    fwd = forward_bp_from_bars(log_df, bars)
    assert fwd.loc[("2026-12-01", "AAA")] == pytest.approx(200.0)
    assert fwd.loc[("2026-12-01", "BBB")] == pytest.approx(-100.0)

    monkeypatch.setattr(DataStore, "ohlcv", lambda self, sym, tf, **kw: bars[sym.replace(".NS", "")])
    res = CliRunner().invoke(cli, [
        "options", "audit", "--log", str(log_path), "--cached", "--json",
    ])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["scored_pairs"] == 2
    assert payload["veto_audit"][0]["veto"] == "iv_too_rich"
    assert payload["veto_audit"][0]["delta_bp"] == pytest.approx(-300.0)
