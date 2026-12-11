"""Tests for the -high option breakout scanner and --top-fo 100 expansion."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from tvlab import cli as cli_mod
from tvlab.cli import cli
from tvlab.config import load_config
from tvlab.data.option_chain import ChainHttp
from tvlab.execution.openalgo import order_from_option_candidate
from tvlab.screener import global_scan as gscan
from tvlab.screener import high_scan as hscan
from tvlab.screener.delivery_swing import DeliverySwingCandidate
from tvlab.screener.global_scan import GlobalScanReport
from tvlab.screener.high_scan import (
    HighFilterConfig,
    HighScanCandidate,
    evaluate_high_candidate,
    pick_convex_liquid_call,
    scan_high_momentum,
)

IST = ZoneInfo("Asia/Kolkata")


def _chain_with_stale_and_liquid(spot: float = 11410.0) -> dict:
    return {
        "underlyingValue": spot,
        "data": [
            # Stale +693% odd strike trap: low OI=7, low Vol=35, stale LTP=470 vs bid/ask=588/600
            {
                "strikePrice": 11100.0,
                "CE": {
                    "openInterest": 7,
                    "changeinOpenInterest": 7,
                    "totalTradedVolume": 35,
                    "lastPrice": 470.0,
                    "pChange": 693.25,
                    "impliedVolatility": 23.8,
                    "buyPrice1": 588.6,
                    "sellPrice1": 600.7,
                },
                "PE": {"openInterest": 50, "lastPrice": 100.0},
            },
            # Real liquid convex contract: Vol=1500, OI=185, spread ~1.1%, LTP matches mid
            {
                "strikePrice": 11400.0,
                "CE": {
                    "openInterest": 185,
                    "changeinOpenInterest": -420,
                    "totalTradedVolume": 1500,
                    "lastPrice": 435.0,
                    "pChange": 87.0,
                    "impliedVolatility": 32.0,
                    "buyPrice1": 433.0,
                    "sellPrice1": 437.8,
                },
                "PE": {
                    "openInterest": 1900,
                    "changeinOpenInterest": 600,
                    "totalTradedVolume": 2000,
                    "lastPrice": 390.0,
                    "impliedVolatility": 33.0,
                },
            },
            # Strong far resistance wall
            {
                "strikePrice": 12000.0,
                "CE": {
                    "openInterest": 4500,
                    "changeinOpenInterest": -300,
                    "totalTradedVolume": 3000,
                    "lastPrice": 180.0,
                    "impliedVolatility": 34.0,
                },
                "PE": {"openInterest": 100, "lastPrice": 700.0},
            },
        ],
    }


def test_pick_convex_liquid_call_avoids_stale_pct_trap():
    cfg = HighFilterConfig()
    rec = _chain_with_stale_and_liquid(spot=11410.0)
    pick = pick_convex_liquid_call(
        rec, spot=11410.0, dte=21, rv20_frac=0.30, cfg=cfg,
        symbol="NAVINFLUOR", lot_map={"NAVINFLUOR": 175},
    )
    assert pick is not None
    assert pick["strike"] == 11400.0
    assert pick["volume"] == 1500
    assert pick["oi"] == 185
    assert pick["spread_pct"] < 2.0
    assert pick["ltp_mid_diff_pct"] < 1.0


def test_evaluate_high_candidate_rules_and_targets():
    cfg = HighFilterConfig()
    rec = _chain_with_stale_and_liquid(spot=11410.0)
    opt = pick_convex_liquid_call(
        rec, spot=11410.0, dte=21, rv20_frac=0.30, cfg=cfg,
        symbol="NAVINFLUOR", lot_map={"NAVINFLUOR": 1},
    )
    ltp = {
        "oi_pcr": 0.95,
        "vol_pcr": 0.90,
        "res_strike": 12000.0,
        "res_state": "STRONG",
        "res_oi_chg": -300,
        "ce_oi_chg": -720,
        "pe_oi_chg": 600,
        "coa_regime": "BULLISH",
    }
    ok = evaluate_high_candidate(
        symbol="NAVINFLUOR",
        as_of_ist="14:15",
        spot=11410.0,
        prev_close=11049.0,
        pdh=11200.0,
        traded_value_cr=180.0,
        rs_pct=96.0,
        mom_125_5_pct=42.0,
        trigger="DONCHIAN_20+PDH",
        donchian_20_high=11250.0,
        spot_stop=10650.0,
        rv20_pct=30.0,
        expiry="29-Dec-2026",
        dte=21,
        option=opt,
        ltp=ltp,
        rules=cfg,
    )
    assert ok.approved is True, ok.vetoes
    assert ok.wall_flow == "CALL_SHORT_COVERING"
    assert ok.prem_stop == pytest.approx(round(ok.opt_entry_limit * 0.65 / 0.05) * 0.05, abs=0.10)
    assert ok.prem_target1 == pytest.approx(round(ok.opt_entry_limit * 1.50 / 0.05) * 0.05, abs=0.10)
    assert ok.prem_target2 == pytest.approx(round(ok.opt_entry_limit * 1.90 / 0.05) * 0.05, abs=0.10)

    # Order mapping works seamlessly with OpenAlgo execution bridge
    req = order_from_option_candidate(ok, tier="HIGH")
    assert req.symbol == "NAVINFLUOR29DEC2611400CE"
    assert req.exchange == "NFO"
    assert req.option_target == ok.prem_target1

    # Missing CALL_SHORT_COVERING or RS < 90 or low OI are vetoed
    no_cov = evaluate_high_candidate(
        symbol="NAVINFLUOR", as_of_ist="14:15", spot=11410.0, prev_close=11049.0,
        pdh=11200.0, traded_value_cr=180.0, rs_pct=96.0, mom_125_5_pct=42.0,
        trigger="DONCHIAN_20", rv20_pct=30.0, expiry="29-Dec-2026", dte=21,
        option=opt, ltp={**ltp, "res_oi_chg": 200, "ce_oi_chg": 300, "pe_oi_chg": 900},
        rules=cfg,
    )
    assert no_cov.approved is False
    assert any("no_call_short_covering" in v for v in no_cov.vetoes)

    low_rs = evaluate_high_candidate(
        symbol="LAGGER", as_of_ist="14:15", spot=11410.0, prev_close=11049.0,
        pdh=11200.0, traded_value_cr=180.0, rs_pct=82.0, mom_125_5_pct=10.0,
        trigger="DONCHIAN_20", rv20_pct=30.0, expiry="29-Dec-2026", dte=21,
        option=opt, ltp=ltp, rules=cfg,
    )
    assert low_rs.approved is False
    assert any("rs_below_90" in v for v in low_rs.vetoes)

    # BEARISH COA, ORB-only below PDH, and lagging intraday 1D sector RS are vetoed
    bearish_coa = evaluate_high_candidate(
        symbol="COFORGE", as_of_ist="10:20", spot=11410.0, prev_close=11049.0,
        pdh=11500.0, traded_value_cr=180.0, rs_pct=92.0, mom_125_5_pct=42.0,
        trigger="ORB", rv20_pct=30.0, expiry="29-Dec-2026", dte=21,
        option=opt, ltp={**ltp, "coa_regime": "BEARISH"},
        sector="IT", sector_status="LEADING", sector_rs_1w=4.3, sector_rs_1d=-0.34,
        rules=cfg,
    )
    assert bearish_coa.approved is False
    assert "bearish_coa_regime" in bearish_coa.vetoes
    assert "orb_only_below_pdh" in bearish_coa.vetoes
    assert any("lagging_intraday_sector" in v for v in bearish_coa.vetoes)

    counter_idx = evaluate_high_candidate(
        symbol="NAVINFLUOR", as_of_ist="14:15", spot=11410.0, prev_close=11049.0,
        pdh=11200.0, traded_value_cr=180.0, rs_pct=96.0, mom_125_5_pct=42.0,
        trigger="DONCHIAN_20+PDH", donchian_20_high=11250.0, spot_stop=10650.0,
        rv20_pct=30.0, expiry="29-Dec-2026", dte=21, option=opt, ltp=ltp,
        index_intraday_side=-1, index_net_writer_bias=-350000, rules=cfg,
    )
    assert counter_idx.approved is False
    assert "counter_index_intraday(idx=-1)" in counter_idx.vetoes
    assert "counter_index_writer_bias(-350000)" in counter_idx.vetoes


def test_scan_high_momentum_filters_rs_leaders_and_runs_end_to_end():
    today = date(2026, 12, 8)
    expiry = (today + timedelta(days=21)).strftime("%d-%b-%Y")
    idx_d = pd.bdate_range("2026-03-01", periods=180, tz=IST)
    idx_5 = pd.date_range("2026-12-08 09:15", periods=10, freq="5min", tz=IST)

    # 12 stocks: S11 is the RS>=90% leader breaking out strongly on the last bar
    daily = {}
    for i in range(12):
        slope = 0.005 if i == 11 else 0.0005 + 0.0001 * i
        px = 100.0 * np.exp(slope * np.arange(180))
        if i == 11:
            px[-1] = px[-2] * 1.04
        daily[f"S{i}.NS"] = pd.DataFrame({
            "open": px * 0.995, "high": px * 1.005, "low": px * 0.99,
            "close": px, "volume": np.full(180, 1_500_000.0),
        }, index=idx_d)

    lead_spot = float(daily["S11.NS"]["close"].iloc[-1]) * 1.02
    df5_lead = pd.DataFrame({
        "open": [lead_spot * 0.98] * 10,
        "high": [lead_spot * 1.002] * 10,
        "low": [lead_spot * 0.975] * 10,
        "close": [lead_spot * 0.985] * 3 + [lead_spot] * 7,
        "volume": [10_000.0] * 10,
    }, index=idx_5)
    df5_flat = pd.DataFrame({
        "open": [100.0] * 10, "high": [101.0] * 10, "low": [99.0] * 10,
        "close": [100.0] * 10, "volume": [10_000.0] * 10,
    }, index=idx_5)

    class StubStore:
        def ohlcv(self, sym, tf, **kw):
            if tf == "5m":
                return df5_lead if sym == "S11.NS" else df5_flat
            return daily[sym]

    class StubNse:
        def market_watch(self, idx):
            return [
                {"symbol": f"S{i}", "series": "EQ", "lastPrice": lead_spot if i == 11 else 100.0,
                 "previousClose": 100.0, "totalTradedValue": 8e8}
                for i in range(12)
            ]

    chain_calls = []

    def fetcher(url, timeout):
        chain_calls.append(url)
        if "contract-info" in url:
            return json.dumps({"expiryDates": [expiry]}).encode()
        return json.dumps({
            "records": {
                "underlyingValue": lead_spot,
                "data": [
                    {
                        "strikePrice": round(lead_spot, 0),
                        "CE": {
                            "openInterest": 220, "changeinOpenInterest": -450,
                            "totalTradedVolume": 1800, "lastPrice": 12.5,
                            "impliedVolatility": 16.0, "buyPrice1": 12.40, "sellPrice1": 12.60,
                        },
                        "PE": {
                            "openInterest": 2400, "changeinOpenInterest": 800,
                            "totalTradedVolume": 1900, "lastPrice": 8.0,
                            "impliedVolatility": 16.5,
                        },
                    },
                    {
                        "strikePrice": round(lead_spot * 1.10, 0),
                        "CE": {"openInterest": 5000, "changeinOpenInterest": -500, "totalTradedVolume": 2500, "lastPrice": 2.0},
                        "PE": {"openInterest": 200, "lastPrice": 30.0},
                    },
                ],
            }
        }).encode()

    cfg = load_config("indian_equities", "intraday")
    rows, errs = scan_high_momentum(
        cfg, store=StubStore(), http=ChainHttp(fetcher=fetcher, delay=0),
        nse_source=StubNse(),
        rules=HighFilterConfig(top_fo=100, max_cost_pct_of_prem=10.0),
        lot_map={"S11": 100},
        today=today,
        now_ist=datetime(2026, 12, 8, 14, 30, tzinfo=IST),
    )
    assert not errs
    # Only RS>=90% breakout survivor(s) should hit Stage-2 option chain
    assert all("S11" in u for u in chain_calls)
    assert len(rows) == 1
    assert rows[0].symbol == "S11"
    assert rows[0].approved is True, rows[0].vetoes


def test_scan_high_momentum_orb_tightens_spot_stop_and_vetoes_orb_only():
    today = date(2026, 12, 8)
    expiry = (today + timedelta(days=21)).strftime("%d-%b-%Y")
    idx_d = pd.bdate_range("2026-03-01", periods=180, tz=IST)
    idx_5 = pd.date_range("2026-12-08 09:15", periods=10, freq="5min", tz=IST)

    # S11 breaks PDH+Donchian+ORB; S10 is also RS>=90% but breaks ORB only below PDH
    daily = {}
    for i in range(12):
        slope = 0.005 if i == 11 else (0.0045 if i == 10 else 0.0005 + 0.0001 * i)
        px = 100.0 * np.exp(slope * np.arange(180))
        if i == 11:
            px[-1] = px[-2] * 1.04
        hi = px * 1.005
        if i == 10:
            hi[-1] = px[-1] * 1.06  # high PDH so S10 stays below PDH intraday
        daily[f"S{i}.NS"] = pd.DataFrame({
            "open": px * 0.995, "high": hi, "low": px * 0.99,
            "close": px, "volume": np.full(180, 1_500_000.0),
        }, index=idx_d)

    s11_spot = float(daily["S11.NS"]["close"].iloc[-1]) * 1.02
    s10_spot = float(daily["S10.NS"]["close"].iloc[-1]) * 1.02  # > OR high, < PDH (1.06x)
    df5_s11 = pd.DataFrame({
        "open": [s11_spot * 0.985] * 3 + [s11_spot * 0.995] * 7,
        "high": [s11_spot * 0.99] * 3 + [s11_spot * 1.002] * 7,
        "low": [s11_spot * 0.978] * 3 + [s11_spot * 0.992] * 7,
        "close": [s11_spot * 0.988] * 3 + [s11_spot] * 7,
        "volume": [10_000.0] * 10,
    }, index=idx_5)
    df5_s10 = pd.DataFrame({
        "open": [s10_spot * 0.985] * 3 + [s10_spot * 0.995] * 7,
        "high": [s10_spot * 0.99] * 3 + [s10_spot * 1.002] * 7,
        "low": [s10_spot * 0.978] * 3 + [s10_spot * 0.992] * 7,
        "close": [s10_spot * 0.988] * 3 + [s10_spot] * 7,
        "volume": [10_000.0] * 10,
    }, index=idx_5)
    df5_flat = pd.DataFrame({
        "open": [100.0] * 10, "high": [101.0] * 10, "low": [99.0] * 10,
        "close": [100.0] * 10, "volume": [10_000.0] * 10,
    }, index=idx_5)

    class StubStore:
        def ohlcv(self, sym, tf, **kw):
            if tf == "5m":
                if sym == "S11.NS":
                    return df5_s11
                if sym == "S10.NS":
                    return df5_s10
                return df5_flat
            return daily[sym]

    class StubNse:
        def market_watch(self, idx):
            return [
                {"symbol": f"S{i}", "series": "EQ",
                 "lastPrice": s11_spot if i == 11 else (s10_spot if i == 10 else 100.0),
                 "previousClose": 100.0, "totalTradedValue": 8e8}
                for i in range(12)
            ]

    def fetcher(url, timeout):
        if "contract-info" in url:
            return json.dumps({"expiryDates": [expiry]}).encode()
        spot = s10_spot if "S10" in url else s11_spot
        return json.dumps({
            "records": {
                "underlyingValue": spot,
                "data": [
                    {
                        "strikePrice": round(spot, 0),
                        "CE": {
                            "openInterest": 220, "changeinOpenInterest": -450,
                            "totalTradedVolume": 1800, "lastPrice": 12.5,
                            "impliedVolatility": 16.0, "buyPrice1": 12.40, "sellPrice1": 12.60,
                        },
                        "PE": {
                            "openInterest": 2400, "changeinOpenInterest": 800,
                            "totalTradedVolume": 1900, "lastPrice": 8.0,
                            "impliedVolatility": 16.5,
                        },
                    },
                    {
                        "strikePrice": round(spot * 1.10, 0),
                        "CE": {"openInterest": 5000, "changeinOpenInterest": -500, "totalTradedVolume": 2500, "lastPrice": 2.0},
                        "PE": {"openInterest": 200, "lastPrice": 30.0},
                    },
                ],
            }
        }).encode()

    cfg = load_config("indian_equities", "intraday")
    rows, errs = scan_high_momentum(
        cfg, store=StubStore(), http=ChainHttp(fetcher=fetcher, delay=0),
        nse_source=StubNse(),
        rules=HighFilterConfig(top_fo=100, max_cost_pct_of_prem=10.0),
        lot_map={"S11": 100, "S10": 100},
        today=today,
        now_ist=datetime(2026, 12, 8, 14, 30, tzinfo=IST),
    )
    assert not errs
    by_sym = {r.symbol: r for r in rows}
    assert "S11" in by_sym and "S10" in by_sym
    assert by_sym["S11"].approved is True, by_sym["S11"].vetoes
    assert "ORB" in by_sym["S11"].trigger
    assert by_sym["S11"].spot_stop == pytest.approx(round(float(df5_s11["low"].iloc[:3].min()), 2), abs=0.05)
    assert by_sym["S10"].approved is False
    assert "orb_only_below_pdh" in by_sym["S10"].vetoes


def test_scan_high_momentum_confirm_close_blocks_wick_fakeout():
    today = date(2026, 12, 8)
    idx_d = pd.bdate_range("2026-03-01", periods=180, tz=IST)
    idx_5 = pd.date_range("2026-12-08 09:15", periods=5, freq="5min", tz=IST)

    daily = {}
    for i in range(12):
        slope = 0.005 if i == 11 else 0.0005 + 0.0001 * i
        px = 100.0 * np.exp(slope * np.arange(180))
        hi = px * 1.10  # high PDH so only ORB can trigger
        daily[f"S{i}.NS"] = pd.DataFrame({
            "open": px * 0.995, "high": hi, "low": px * 0.99,
            "close": px, "volume": np.full(180, 1_500_000.0),
        }, index=idx_d)

    s11_base = float(daily["S11.NS"]["close"].iloc[-1])
    # Bar 3 wicks above OR high (1.01x) to 1.025x, closes back inside at 1.005x; bar 4 closes at 1.012x
    # Note: bar 4 hasn't triggered ORB on confirm_close if we test at bar 3 (4 bars total)
    idx_4 = idx_5[:4]
    df5_wick = pd.DataFrame({
        "open": [s11_base] * 3 + [s11_base * 1.005],
        "high": [s11_base * 1.01] * 3 + [s11_base * 1.025],
        "low": [s11_base * 0.99] * 3 + [s11_base * 1.00],
        "close": [s11_base] * 3 + [s11_base * 1.005],
        "volume": [10_000.0] * 4,
    }, index=idx_4)

    df5_flat = pd.DataFrame({
        "open": [100.0] * 4, "high": [101.0] * 4, "low": [99.0] * 4,
        "close": [100.0] * 4, "volume": [10_000.0] * 4,
    }, index=idx_4)

    class StubStore:
        def ohlcv(self, sym, tf, **kw):
            if tf == "5m":
                return df5_wick if sym == "S11.NS" else df5_flat
            return daily[sym]

    class StubNse:
        def market_watch(self, idx):
            return [
                {"symbol": f"S{i}", "series": "EQ", "lastPrice": s11_base,
                 "previousClose": 100.0, "totalTradedValue": 8e8}
                for i in range(12)
            ]

    cfg = load_config("indian_equities", "intraday")
    rows_closed, _ = scan_high_momentum(
        cfg, store=StubStore(), http=ChainHttp(fetcher=lambda u, t: b"{}", delay=0),
        nse_source=StubNse(),
        rules=HighFilterConfig(top_fo=100, require_daily_breakout=False, confirm_close=True),
        today=today,
        now_ist=datetime(2026, 12, 8, 9, 35, tzinfo=IST),
    )
    assert rows_closed == []


def test_cli_high_global_approved_and_top_fo_100(monkeypatch, tmp_path):
    monkeypatch.setattr(cli_mod.console, "_width", 140, raising=False)
    runner = CliRunner()

    # Verify --top-fo defaults changed from 40 -> 100 across CLI commands
    for sub in (["options", "scan", "--help"], ["global", "--help"], ["approved", "--help"], ["high", "--help"], ["paper", "scan-trade", "--help"]):
        res = runner.invoke(cli, sub)
        assert res.exit_code == 0
        assert "100" in res.output

    # Mock high scan and global scan to verify CLI rendering & JSON wiring
    hi = HighScanCandidate(
        symbol="NAVINFLUOR", as_of_ist="14:30", spot=11410.0, prev_close=11049.0,
        pdh=11200.0, day_chg_pct=3.27, rs_pct=96.0, trigger="DONCHIAN_20+PDH",
        spot_stop=10650.0, expiry="29-Dec-2026", dte=21, strike=11400.0, option_type="CE",
        option_ltp=435.0, bid=433.0, ask=437.8, spread_pct=1.1, option_volume=1500, option_oi=185,
        delta=0.52, iv_rv_ratio=1.08, wall_flow="CALL_SHORT_COVERING", oi_pcr=0.95,
        lot_size=175, recommended_lots=1, opt_entry_limit=436.4, prem_stop=283.65,
        prem_target1=654.6, prem_target2=829.15, approved=True,
    )
    vetoed_hi = HighScanCandidate(
        symbol="COFORGE", as_of_ist="14:30", spot=2250.0, rs_pct=95.0, trigger="DONCHIAN_20",
        expiry="29-Dec-2026", strike=2200.0, option_type="CE", option_ltp=107.75,
        option_volume=800, option_oi=400, spread_pct=1.2, wall_flow="PUT_SUPPORT_BUILD",
        approved=False, vetoes=("no_call_short_covering(PUT_SUPPORT_BUILD)",),
    )
    monkeypatch.setattr(cli_mod, "_chain_client", lambda: ChainHttp(fetcher=lambda u, t: b"{}", delay=0))
    monkeypatch.setattr(hscan, "scan_high_momentum", lambda *a, **kw: ([hi, vetoed_hi], {}))

    r_high = runner.invoke(cli, ["high", "--cached"])
    assert r_high.exit_code == 0, r_high.output
    assert "NAVINFLUOR" in r_high.output and "654.6" in r_high.output and "COFORGE" in r_high.output

    rep = GlobalScanReport(
        as_of_ist="2026-12-08 14:30",
        high_approved=[hi],
        high_all=[hi],
        delivery_selected=[DeliverySwingCandidate(
            symbol="CUPID", as_of_date="2026-12-07", setup="DONCHIAN_20", sector="FMCG",
            is_financial=False, close=453.75, entry_ref=453.75, entry_max_open=460.56,
            stop_price=420.71, target_price=536.36, stop_pct=7.3, target_pct=18.2,
            max_hold_days=25, rs_pct=100.0, recommended_shares=27, slot_notional_inr=12251.0,
            est_rt_cost_inr=49.0, approved=True, portfolio_selected=True,
        )],
        delivery_meta={"as_of_date": "2026-12-07", "breadth_pct": 56.0, "breadth_ok": True},
    )
    monkeypatch.setattr(gscan, "run_global_scan", lambda *a, **kw: rep)

    r_glob = runner.invoke(cli, ["global", "--cached"])
    assert r_glob.exit_code == 0, r_glob.output
    assert "2b. High-Convexity" in r_glob.output and "NAVINFLUOR" in r_glob.output

    r_app = runner.invoke(cli, ["approved", "--cached", "--no-log"])
    assert r_app.exit_code == 0, r_app.output
    assert "High=1" in r_app.output and "NAVINFLUOR" in r_app.output

    out_app = tmp_path / "approved.json"
    r_app_j = runner.invoke(cli, ["approved", "--cached", "--no-log", "--out", str(out_app), "--json"])
    assert r_app_j.exit_code == 0
    assert json.loads(out_app.read_text(encoding="utf-8"))["options_high_approved"][0]["symbol"] == "NAVINFLUOR"
