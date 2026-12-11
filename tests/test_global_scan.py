"""Tests for the unified tvlab global NSE scanner."""
import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from click.testing import CliRunner

from tvlab import cli as cli_mod
from tvlab.cli import cli
from tvlab.config import load_config
from tvlab.data.option_chain import ChainHttp
from tvlab.screener import global_scan as gscan
from tvlab.screener.global_scan import GlobalScanReport, _CachedChainHttp, run_global_scan
from tvlab.screener.options_scan import OptionScanCandidate
from tvlab.screener.global_scan import _btst_watch_from_quotes

IST = ZoneInfo("Asia/Kolkata")


def test_btst_watch_reads_the_live_close_print():
    """The watch compares today's print with yesterday's close, from quotes."""
    ts = datetime(2026, 12, 3, 15, 16, tzinfo=IST)

    class Q:
        def __init__(self, symbol, prev_close, ltp):
            self.short_name = symbol
            self.prev_close = prev_close
            self.ltp = ltp
            self.ts = ts

    class Feed:
        def __init__(self):
            self.seen = []

        def quotes(self, names):
            self.seen.append(list(names))
            return {q.short_name: q for q in (
                Q("SBIN", 400.0, 420.0),      # +5.00% -> the watch
                Q("UP16", 100.0, 120.0),      # +20%    -> beyond the +8% cap
                Q("FLAT", 100.0, 100.5),      # +0.5%   -> below the +1% floor
            )}

    feed = Feed()
    rows = _btst_watch_from_quotes(["SBIN", "UP16", "FLAT", "NIFTY"], feed, now=ts)
    assert feed.seen == [["SBIN", "UP16", "FLAT"]]   # NIFTY is the index, not a stock
    assert rows == [{"symbol": "SBIN", "prev_close": 400.0, "current": 420.0,
                     "chg_pct": 5.0, "as_of_ist": "15:16"}]


def test_cached_chain_http_deduplicates_urls():
    calls = []

    def fetcher(url, timeout):
        calls.append(url)
        return json.dumps({"ok": True, "url": url}).encode()

    wrapped = _CachedChainHttp(ChainHttp(fetcher=fetcher, delay=0))
    a = wrapped.get_json("https://example.com/chain?symbol=NIFTY")
    b = wrapped.get_json("https://example.com/chain?symbol=NIFTY")
    assert a == b
    assert len(calls) == 1


def test_run_global_scan_unifies_scanners_and_cli(tmp_path, monkeypatch):
    today = date(2026, 12, 2)
    expiry = (today + timedelta(days=20)).strftime("%d-%b-%Y")

    # Stub ChainHttp payload (NIFTY, BANKNIFTY, and S9 F&O equity)
    def fetcher(url, timeout):
        if "contract-info" in url:
            if "CUPID" in url:
                return json.dumps({"expiryDates": []}).encode()
            return json.dumps({"expiryDates": [expiry]}).encode()
        if "NIFTY" in url:
            spot = 26000.0 if "BANKNIFTY" not in url else 54000.0
            return json.dumps({
                "records": {
                    "underlyingValue": spot,
                    "data": [
                        {"strikePrice": spot - 200, "CE": {"openInterest": 500, "lastPrice": 250.0, "totalTradedVolume": 1000},
                         "PE": {"openInterest": 9000, "changeinOpenInterest": 2500, "totalTradedVolume": 8000, "lastPrice": 35.0}},
                        {"strikePrice": spot, "CE": {"openInterest": 8500, "changeinOpenInterest": -900, "totalTradedVolume": 7000, "lastPrice": 150.0,
                                                   "impliedVolatility": 15.0, "buyPrice1": 149.8, "sellPrice1": 150.2},
                         "PE": {"openInterest": 4000, "changeinOpenInterest": 300, "totalTradedVolume": 4000, "lastPrice": 140.0,
                                "impliedVolatility": 15.5, "buyPrice1": 139.8, "sellPrice1": 140.2}},
                    ],
                }
            }).encode()
        # Delivery pick S9 monthly CE
        return json.dumps({
            "records": {
                "underlyingValue": 200.0,
                "data": [
                    {"strikePrice": 195.0,
                     "CE": {"openInterest": 2200, "changeinOpenInterest": -200, "totalTradedVolume": 2500, "lastPrice": 12.0,
                            "impliedVolatility": 24.0, "buyPrice1": 11.95, "sellPrice1": 12.05},
                     "PE": {"openInterest": 1800, "changeinOpenInterest": 400, "totalTradedVolume": 1900, "lastPrice": 4.0,
                            "impliedVolatility": 25.0}},
                    {"strikePrice": 200.0,
                     "CE": {"openInterest": 3000, "changeinOpenInterest": -300, "totalTradedVolume": 3000, "lastPrice": 8.0,
                            "impliedVolatility": 24.0, "buyPrice1": 7.95, "sellPrice1": 8.05},
                     "PE": {"openInterest": 2800, "changeinOpenInterest": 500, "totalTradedVolume": 2200, "lastPrice": 7.5,
                            "impliedVolatility": 24.5}},
                ],
            }
        }).encode()

    # Daily bars for delivery swing (S0..S9 with S9 breaking out strongly)
    idx_d = pd.bdate_range("2026-03-01", periods=180, tz=IST)
    daily_frames = {}
    for i in range(10):
        slope = 0.004 if i == 9 else 0.001 + 0.0001 * i
        px = 100.0 * np.exp(slope * np.arange(180))
        if i == 9:
            px[-1] = px[-2] * 1.06
        daily_frames[f"S{i}.NS"] = pd.DataFrame({
            "open": px * 0.995, "high": px * 1.005, "low": px * 0.99,
            "close": px, "volume": np.full(180, 2_500_000.0),
        }, index=idx_d)

    # 5m bars for options scan (S9 flat OR -> no_orb_signal, just testing unified pipeline)
    idx_5 = pd.date_range("2026-12-01 09:15", periods=20, freq="5min", tz=IST)
    flat_5 = pd.DataFrame({
        "open": [200.0] * 20, "high": [201.0] * 20, "low": [199.0] * 20,
        "close": [200.0] * 20, "volume": [10_000.0] * 20,
    }, index=idx_5)

    class StubStore:
        def ohlcv(self, sym, tf, **kw):
            if tf == "5m":
                return flat_5
            return daily_frames.get(sym, daily_frames["S9.NS"])

    wl_path = tmp_path / "weekly.json"
    wl_path.write_text(json.dumps({
        "as_of_date": today.isoformat(),
        "valid_until": (today + timedelta(days=7)).isoformat(),
        "total_symbols": 10,
        "passed_count": 10,
        "passed": [{"symbol": f"S{i}", "sector": f"Sec{i % 4}", "is_financial": False, "mcap_cr": 10000.0, "roe_pct": 18.0, "days_to_earnings": 40} for i in range(10)],
    }), encoding="utf-8")

    cfg_i = load_config("indian_equities", "intraday")
    cfg_d = load_config("indian_equities", "position")
    report = run_global_scan(
        cfg_i, cfg_d,
        store=StubStore(),
        http=ChainHttp(fetcher=fetcher, delay=0),
        option_symbols=["NIFTY", "S9"],
        watchlist_path=wl_path,
        now_ist=datetime(2026, 12, 2, 16, 0, tzinfo=IST),
    )

    from tvlab.screener.options_scan import DEFAULT_INDEX_SCAN_SYMBOLS

    assert len(report.index_ltp) == len(DEFAULT_INDEX_SCAN_SYMBOLS)
    assert [r["symbol"] for r in report.index_ltp] == list(DEFAULT_INDEX_SCAN_SYMBOLS)
    assert all(r["ok"] is True for r in report.index_ltp)
    assert report.index_ltp[0]["writer_bias_note"] == "SUPPORTS CE / CAPS PE"
    assert any(c.symbol == "S9" for c in report.delivery_selected)
    assert any(
        o.symbol == "S9" and o.fo_eligible and o.option_ltp == 8.0 and o.wall_flow == "CALL_SHORT_COVERING"
        for o in report.swing_option_overlays
    )

    # CLI smoke test
    out_json = tmp_path / "global.json"
    sample_rep = GlobalScanReport(
        as_of_ist="2026-12-02 13:30",
        index_ltp=report.index_ltp,
        options_weak_approved=[OptionScanCandidate(
            symbol="TVSMOTOR", as_of_ist="13:30", spot=4400.0, or_low=4350.0, or_high=4390.0,
            or_pct=0.91, action="BUY CE", strike=4400.0, option_type="CE", expiry="30Dec2026",
            option_ltp=150.0, opt_entry_limit=152.0, opt_entry_low=148.0, opt_entry_high=152.0,
            spot_entry_low=4390.0, spot_entry_high=4405.0, underlying_stop=4350.0,
            entry_prem_stop=110.0, entry_prem_target=230.0, recommended_lots=2,
            cur_r=0.1, wall_flow="CALL_SHORT_COVERING",
            oi_pcr=0.86, index_net_writer_bias=report.index_ltp[0]["net_writer_bias"], approved=True,
        )],
        options_short_covering=[OptionScanCandidate(
            symbol="VETOEDSC", as_of_ist="13:30", spot=1000.0, or_low=990.0, or_high=998.0,
            or_pct=0.80, action="BUY CE", cur_r=1.4, wall_flow="CALL_SHORT_COVERING",
            approved=False, vetoes=["extended_entry"],
        )],
        delivery_selected=report.delivery_selected,
        delivery_meta=report.delivery_meta,
        swing_option_overlays=report.swing_option_overlays,
    )
    monkeypatch.setattr(cli_mod, "_chain_client", lambda: ChainHttp(fetcher=fetcher, delay=0))
    monkeypatch.setattr(gscan, "run_global_scan", lambda *a, **kw: sample_rep)
    runner = CliRunner()
    res = runner.invoke(cli, ["global", "--cached", "--no-log", "--out", str(out_json), "--json"])
    res_table = runner.invoke(cli, ["global", "--cached", "--no-log"])
    assert res.exit_code == 0, res.output
    assert res_table.exit_code == 0, res_table.output
    assert "SUPPORTS CE" in res_table.output
    parsed = json.loads(res.output)
    assert parsed["options"]["weak_approved"][0]["symbol"] == "TVSMOTOR"
    assert out_json.exists()

    # global --approved-only omits short-covering watch and prints full Execution Plans
    res_gl_app = runner.invoke(cli, ["global", "--cached", "--no-log", "--approved-only"])
    res_gl_app_json = runner.invoke(cli, ["global", "--cached", "--no-log", "--approved-only", "--json"])
    assert res_gl_app.exit_code == 0 and res_gl_app_json.exit_code == 0
    assert "VETOEDSC" not in res_gl_app.output
    assert "Intraday Option Execution Plan (Approved):" in res_gl_app.output
    assert "Delivery Swing Execution Plan (* PICK):" in res_gl_app.output
    gl_app_data = json.loads(res_gl_app_json.output)
    assert "short_covering" not in gl_app_data["options"]

    # tvlab approved prints ONLY approved stocks + Entry/Exit/F&O ALT and excludes vetoed/short-covering
    app_out = tmp_path / "approved.json"
    res_app = runner.invoke(cli, ["approved", "--cached", "--no-log"])
    res_app_json = runner.invoke(cli, ["approved", "--cached", "--no-log", "--out", str(app_out), "--json"])
    assert res_app.exit_code == 0, res_app.output
    assert res_app_json.exit_code == 0, res_app_json.output
    assert "TVLAB APPROVED STOCKS ONLY" in res_app.output
    assert "TVSMOTOR" in res_app.output and "S9" in res_app.output
    assert "VETOEDSC" not in res_app.output
    assert "ENTRY:" in res_app.output and "EXIT:" in res_app.output and "F&O ALT:" in res_app.output
    app_payload = json.loads(res_app_json.output)
    assert app_payload["options_approved"][0]["symbol"] == "TVSMOTOR"
    assert app_payload["options_approved"][0]["opt_entry_limit"] == 152.0
    assert app_payload["options_approved"][0]["entry_prem_stop"] == 110.0
    assert app_payload["delivery_approved"][0]["symbol"] == "S9"
    assert app_out.exists()

    # tvlab approved --strong-only when only weak options exist and no delivery picks
    empty_strong = GlobalScanReport(
        as_of_ist="2026-12-02 15:00",
        options_weak_approved=sample_rep.options_weak_approved,
        delivery_meta={"breadth_pct": 60.0, "breadth_ok": True},
    )
    monkeypatch.setattr(gscan, "run_global_scan", lambda *a, **kw: empty_strong)
    res_strong_empty = runner.invoke(cli, ["approved", "--cached", "--no-log", "--strong-only"])
    assert res_strong_empty.exit_code == 0, res_strong_empty.output
    assert "No approved stocks passed all filters right now." in res_strong_empty.output


def test_global_scan_forwards_index_tape_to_high_scan(monkeypatch, tmp_path):
    today = date(2026, 12, 2)
    expiry = (today + timedelta(days=20)).strftime("%d-%b-%Y")

    def fetcher(url, timeout):
        if "contract-info" in url:
            return json.dumps({"expiryDates": [expiry]}).encode()
        return json.dumps({
            "records": {
                "underlyingValue": 26000.0,
                "data": [
                    {"strikePrice": 26000.0,
                     "CE": {"openInterest": 9000, "changeinOpenInterest": 2500, "totalTradedVolume": 7000, "lastPrice": 150.0},
                     "PE": {"openInterest": 4000, "changeinOpenInterest": 500, "totalTradedVolume": 4000, "lastPrice": 140.0}},
                ],
            }
        }).encode()

    idx_5 = pd.date_range("2026-12-02 09:15", periods=5, freq="5min", tz=IST)
    idx_d = pd.bdate_range("2026-03-01", periods=80, tz=IST)
    bear_5 = pd.DataFrame({
        "open": [26000.0] * 5, "high": [26020.0] * 5, "low": [25980.0] * 3 + [25920.0] * 2,
        "close": [26000.0] * 3 + [25930.0] * 2, "volume": [10_000.0] * 5,
    }, index=idx_5)
    df1 = pd.DataFrame({
        "open": [26000.0] * 80, "high": [26050.0] * 80, "low": [25950.0] * 80,
        "close": [26000.0] * 80, "volume": [1_000_000.0] * 80,
    }, index=idx_d)

    class StubStore:
        def ohlcv(self, sym, tf, **kw):
            return bear_5 if tf == "5m" else df1

    captured = {}

    def fake_high(*a, **kw):
        captured["index_intraday_side"] = kw.get("index_intraday_side")
        captured["index_net_writer_bias"] = kw.get("index_net_writer_bias")
        return [], {}

    monkeypatch.setattr(gscan, "scan_high_momentum", fake_high)
    wl_path = tmp_path / "weekly.json"
    wl_path.write_text(json.dumps({
        "as_of_date": today.isoformat(), "valid_until": (today + timedelta(days=7)).isoformat(),
        "total_symbols": 1, "passed_count": 0, "passed": [],
    }), encoding="utf-8")

    run_global_scan(
        load_config("indian_equities", "intraday"),
        load_config("indian_equities", "position"),
        store=StubStore(),
        http=ChainHttp(fetcher=fetcher, delay=0),
        option_symbols=["NIFTY"],
        watchlist_path=wl_path,
        now_ist=datetime(2026, 12, 2, 10, 0, tzinfo=IST),
    )
    assert captured["index_net_writer_bias"] == -2000
    assert captured["index_intraday_side"] == -1
