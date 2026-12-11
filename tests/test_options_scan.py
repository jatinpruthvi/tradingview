"""Tests for the 5 codified live option-buying execution rules."""
import json

import pandas as pd
import pytest
from click.testing import CliRunner

from tvlab import cli as cli_mod
from tvlab.cli import cli
from tvlab.data.option_chain import ChainHttp
from tvlab.screener.options_scan import (
    OptionFilterConfig,
    evaluate_option_candidate,
    pick_option_contract,
    rank_option_candidates,
)


def _good_opt(**overrides):
    base = {
        "option_type": "CE",
        "strike": 1360.0,
        "ltp": 54.2,
        "bid": 54.05,
        "ask": 54.35,
        "spread_pct": 0.55,
        "oi": 4465,
        "volume": 5112,
        "strike_iv": 25.86,
        "atm_iv": 24.78,
        "delta": 0.59,
    }
    base.update(overrides)
    return base


def _good_ltp(**overrides):
    base = {
        "res_strike": 1400.0,
        "res_state": "WTT",
        "sup_strike": 1350.0,
        "sup_state": "WTT+WTB",
        "coa_regime": "MIXED",
        "eos": 1324.0,
        "eor": 1410.85,
    }
    base.update(overrides)
    return base


def test_reliance_archetype_passes_all_five_rules():
    c = evaluate_option_candidate(
        symbol="RELIANCE", as_of_ist="13:41", spot=1373.2,
        or_low=1362.0, or_high=1373.8, side=1, orb_time="10:25",
        breakout_level=1373.8, underlying_stop=1362.0, cur_r=-0.05,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=42.3,
        expiry="29-Dec-2026", dte=33, option=_good_opt(), ltp=_good_ltp(),
    )
    assert c.approved is True
    assert c.vetoes == ()
    assert c.action == "BUY CE"
    assert c.iv_rv_ratio == pytest.approx(0.59)
    assert c.premium_stop == pytest.approx(54.2 * 0.60, abs=0.05)


def test_rule_1_vetoes_extended_entry():
    # HDFCBANK-like +0.89R extended entry
    c = evaluate_option_candidate(
        symbol="HDFCBANK", as_of_ist="13:41", spot=865.0,
        or_low=845.75, or_high=855.95, side=1, orb_time="09:30",
        breakout_level=855.95, underlying_stop=845.75, cur_r=0.89,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=29.0,
        option=_good_opt(strike=860.0, ltp=29.6, atm_iv=25.09, volume=17815, oi=8127, spread_pct=0.51),
        ltp=_good_ltp(res_strike=900.0, res_state="STRONG"),
    )
    assert c.approved is False
    assert any(v.startswith("extended_entry") for v in c.vetoes)


def test_rule_2_vetoes_put_near_strong_support_and_call_near_strong_resistance():
    # ICICIBANK-like spot 1614.5 sitting 0.90% above 1600 STRONG Put wall
    pe = evaluate_option_candidate(
        symbol="ICICIBANK", as_of_ist="13:42", spot=1614.5,
        or_low=1627.4, or_high=1648.9, side=-1, orb_time="09:40",
        breakout_level=1627.4, underlying_stop=1648.9, cur_r=0.20,
        stopped=False, htf_trend=-1, index_htf_trend=-1, rv20_pct=32.2,
        option=_good_opt(option_type="PE", strike=1650.0, ltp=50.0, delta=-0.60, atm_iv=19.73),
        ltp=_good_ltp(sup_strike=1600.0, sup_state="STRONG"),
    )
    assert pe.approved is False
    assert any(v.startswith("strong_put_wall_near") for v in pe.vetoes)

    # Call < 1.5% below STRONG call resistance
    ce = evaluate_option_candidate(
        symbol="TEST", as_of_ist="10:30", spot=990.0,
        or_low=980.0, or_high=988.0, side=1, orb_time="10:00",
        breakout_level=988.0, underlying_stop=980.0, cur_r=0.25,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=30.0,
        option=_good_opt(atm_iv=25.0),
        ltp=_good_ltp(res_strike=1000.0, res_state="STRONG"),
    )
    assert ce.approved is False
    assert any(v.startswith("strong_call_wall_near") for v in ce.vetoes)


def test_rule_3_vetoes_counter_htf_and_counter_index_htf():
    c = evaluate_option_candidate(
        symbol="ICICIBANK", as_of_ist="13:42", spot=1614.5,
        or_low=1627.4, or_high=1648.9, side=-1, orb_time="09:40",
        breakout_level=1627.4, underlying_stop=1648.9, cur_r=0.20,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=32.2,
        option=_good_opt(option_type="PE", strike=1650.0, ltp=50.0, delta=-0.60, atm_iv=19.73),
        ltp=_good_ltp(sup_strike=1500.0, sup_state="WTT"),
    )
    assert c.approved is False
    assert any("htf_mismatch" in v for v in c.vetoes)
    assert any("counter_index_htf" in v for v in c.vetoes)


def test_rule_4_and_5_veto_illiquid_wide_spread_and_rich_iv():
    c = evaluate_option_candidate(
        symbol="THIN", as_of_ist="10:30", spot=1000.0,
        or_low=990.0, or_high=998.0, side=1, orb_time="10:00",
        breakout_level=998.0, underlying_stop=990.0, cur_r=0.25,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=20.0,
        option=_good_opt(volume=500, oi=400, spread_pct=1.25, atm_iv=28.0),
        ltp=_good_ltp(res_strike=1100.0, res_state="WTT"),
    )
    assert c.approved is False
    assert any("low_option_volume" in v for v in c.vetoes)
    assert any("low_option_oi" in v for v in c.vetoes)
    assert any("wide_option_spread" in v for v in c.vetoes)
    assert any("iv_too_rich" in v for v in c.vetoes)


def test_rank_orders_approved_first_by_cheapest_iv_rv():
    a = evaluate_option_candidate(
        symbol="A", as_of_ist="10:30", spot=100.0, or_low=99.0, or_high=100.0,
        side=1, orb_time="10:00", breakout_level=100.0, underlying_stop=99.0,
        cur_r=0.10, stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=30.0,
        option=_good_opt(atm_iv=27.0), ltp=_good_ltp(res_strike=120.0),
    )
    b = evaluate_option_candidate(
        symbol="B", as_of_ist="10:30", spot=100.0, or_low=99.0, or_high=100.0,
        side=1, orb_time="10:00", breakout_level=100.0, underlying_stop=99.0,
        cur_r=0.10, stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=40.0,
        option=_good_opt(atm_iv=24.0), ltp=_good_ltp(res_strike=120.0),
    )
    bad = evaluate_option_candidate(
        symbol="BAD", as_of_ist="10:30", spot=100.0, or_low=99.0, or_high=100.0,
        side=1, orb_time="10:00", breakout_level=100.0, underlying_stop=99.0,
        cur_r=0.80, stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=40.0,
        option=_good_opt(atm_iv=20.0), ltp=_good_ltp(res_strike=120.0),
    )
    ranked = rank_option_candidates([bad, a, b])
    assert [x.symbol for x in ranked] == ["B", "A", "BAD"]


def test_pick_option_contract_selects_target_delta_and_spread():
    rec = {
        "underlyingValue": 1000.0,
        "data": [
            {"strikePrice": 980.0,
             "CE": {"lastPrice": 35.0, "impliedVolatility": 25.0, "openInterest": 5000,
                    "totalTradedVolume": 8000, "buyPrice1": 34.9, "sellPrice1": 35.1},
             "PE": {"lastPrice": 10.0, "impliedVolatility": 25.0, "openInterest": 3000,
                    "totalTradedVolume": 4000}},
            {"strikePrice": 1000.0,
             "CE": {"lastPrice": 22.0, "impliedVolatility": 24.0, "openInterest": 6000,
                    "totalTradedVolume": 9000, "buyPrice1": 21.95, "sellPrice1": 22.05},
             "PE": {"lastPrice": 18.0, "impliedVolatility": 24.5, "openInterest": 5500,
                    "totalTradedVolume": 7000}},
        ],
    }
    picked = pick_option_contract(rec, spot=1000.0, dte=30, rv20_frac=0.25, side=1, target_delta=0.65)
    assert picked is not None
    assert picked["strike"] == 980.0
    assert picked["spread_pct"] == pytest.approx((35.1 - 34.9) / 35.0 * 100, abs=0.02)


def test_cli_options_group_preserves_sweep_and_exposes_scan(monkeypatch):
    runner = CliRunner()
    res_help = runner.invoke(cli, ["options", "--help"])
    assert res_help.exit_code == 0
    assert "scan" in res_help.output

    # Backward-compatible sweep invocation with no subcommand
    res_sweep = runner.invoke(cli, [
        "options", "--market", "indian_equities", "--style", "intraday",
        "--data-source", "synthetic", "--symbols", "RELIANCE.NS",
        "--set", "data.synthetic_bars=400",
    ])
    assert res_sweep.exit_code == 0, res_sweep.output
    assert "Option buying sweep" in res_sweep.output

    # Live scan command using mocked chain + synthetic bars
    monkeypatch.setattr(cli_mod, "_chain_client",
                        lambda: ChainHttp(fetcher=lambda u, t: json.dumps({"expiryDates": []}).encode(), delay=0))
    res_scan = runner.invoke(cli, [
        "options", "scan", "--symbols", "RELIANCE", "--cached", "--json",
        "--no-log",  # a test must not append to the forward log
    ])
    assert res_scan.exit_code == 0, res_scan.output
    payload = json.loads(res_scan.output)
    assert "approved" in payload and "all" in payload


def test_pick_option_contract_derives_iv_and_extracts_depth():
    from tvlab.backtest.options_sim import bs_price

    spot, dte, vol = 1000.0, 20, 0.25
    t_yrs = dte / 365.0
    p_atm_c = round(bs_price(spot, 1000.0, t_yrs, vol, 1), 2)
    p_atm_p = round(bs_price(spot, 1000.0, t_yrs, vol, -1), 2)
    p_itm_c = round(bs_price(spot, 980.0, t_yrs, vol, 1), 2)
    rec = {
        "underlyingValue": spot,
        "marketLot": 500,
        "data": [
            {"strikePrice": 980.0,
             "CE": {"lastPrice": p_itm_c, "impliedVolatility": 0.0, "openInterest": 5000,
                    "totalTradedVolume": 8000, "buyPrice1": p_itm_c - 0.1, "sellPrice1": p_itm_c + 0.1,
                    "buyQuantity1": 1500, "sellQuantity1": 2000}},
            {"strikePrice": 1000.0,
             "CE": {"lastPrice": p_atm_c, "impliedVolatility": 0.0, "openInterest": 6000,
                    "totalTradedVolume": 9000, "buyPrice1": p_atm_c - 0.1, "sellPrice1": p_atm_c + 0.1},
             "PE": {"lastPrice": p_atm_p, "impliedVolatility": 0.0, "openInterest": 5500,
                    "totalTradedVolume": 7000, "buyPrice1": p_atm_p - 0.1, "sellPrice1": p_atm_p + 0.1}},
        ],
    }
    picked = pick_option_contract(rec, spot=spot, dte=dte, rv20_frac=0.30, side=1, target_delta=0.65, symbol="TEST")
    assert picked is not None
    assert picked["iv_source"] == "derived"
    assert picked["atm_iv"] == pytest.approx(25.0, abs=0.5)
    assert picked["lot_size"] == 500
    assert picked["top_book_lots"] == pytest.approx(3.0)


def test_execution_safety_rules_depth_spread_stop_cost_and_delivery():
    # 1. Thin top-book depth + stop inside spread + excessive rupee cost drag on low premium
    c = evaluate_option_candidate(
        symbol="THINBOOK", as_of_ist="10:30", spot=100.0, or_low=99.0, or_high=100.0,
        side=1, orb_time="10:00", breakout_level=100.0, underlying_stop=99.0,
        cur_r=0.10, stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=30.0,
        option=_good_opt(
            ltp=2.0, bid=1.5, ask=2.5, spread_pct=0.50, atm_iv=25.0,
            lot_size=100, bid_qty=100, ask_qty=100, top_book_lots=1.0,
        ),
        ltp=_good_ltp(res_strike=120.0),
    )
    assert c.approved is False
    assert any("thin_top_book" in v for v in c.vetoes)
    assert any("stop_inside_spread" in v for v in c.vetoes)
    assert any("excessive_cost_drag" in v for v in c.vetoes)

    # 2. Opt-in delivery cap & losing-time-stop IST guidance
    rules = OptionFilterConfig(max_prev_delivery_pct=55.0, losing_time_stop_fraction=0.50)
    gated = evaluate_option_candidate(
        symbol="RELIANCE", as_of_ist="10:25", spot=1373.2, or_low=1362.0, or_high=1373.8,
        side=1, orb_time="10:25", breakout_level=1373.8, underlying_stop=1362.0,
        cur_r=-0.05, stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=42.3,
        option=_good_opt(lot_size=500, bid_qty=2500, ask_qty=2500, top_book_lots=5.0),
        ltp=_good_ltp(),
        rules=rules,
        prev_delivery_pct=62.5,
    )
    assert gated.approved is False
    assert any("high_prev_delivery" in v for v in gated.vetoes)
    assert gated.losing_time_stop_ist == "12:55"


def test_default_scan_prioritizes_nifty_chase_cap_and_cagr_columns():
    from tvlab.screener.options_scan import DEFAULT_OPTION_SCAN_SYMBOLS
    from tvlab.backtest.options_sim import run_option_study
    from tvlab.config import load_config

    assert DEFAULT_OPTION_SCAN_SYMBOLS[0] == "NIFTY"
    cfg_rules = OptionFilterConfig()
    # Aligned to the measured rule (docs/SIGNAL_QUALITY_PLAN.md item 1): the
    # preset's stop mode and the chase cap the limit-entry variant measured.
    assert cfg_rules.max_chase_ratio == 0.75
    assert cfg_rules.stop_mode == "midpoint_on_wide"
    assert cfg_rules.min_dte_index == 5
    assert cfg_rules.min_rv20_pct == 11.0
    assert cfg_rules.max_rv20_pct_index == 22.0
    assert cfg_rules.risk_per_trade == 0.02
    assert cfg_rules.max_premium_pct == 0.15

    cfg = load_config("indian_equities", "intraday").merge({
        "strategy.name": "orb",
        "data.synthetic_bars": 800,
    })
    df = run_option_study(cfg, symbols=["RELIANCE.NS"])
    assert "cagr_pct" in df.columns
    assert "avg_alloc_pct" in df.columns
    assert "itm65_5dte_rupee_2pct" in set(df["config"])
    assert "itm65_5dte_idx_rv11_22" in set(df["config"])


def test_rv20_gate_distinguishes_index_vs_high_beta_stocks_and_donchian_engine():
    # RELIANCE (stock) with RV20 = 42.3% stays approved (high_idx_rv20 only applies to indices)
    stk = evaluate_option_candidate(
        symbol="RELIANCE", as_of_ist="10:25", spot=1373.2, or_low=1362.0, or_high=1373.8,
        side=1, orb_time="10:25", breakout_level=1373.8, underlying_stop=1368.0,
        cur_r=0.10, stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=42.3,
        option=_good_opt(), ltp=_good_ltp(),
    )
    assert stk.approved is True

    # NIFTY (index) with RV20 = 28.0% (> 22.0%) is vetoed; any symbol < 11.0% is vetoed
    idx_hi = evaluate_option_candidate(
        symbol="NIFTY", as_of_ist="10:25", spot=24500.0, or_low=24450.0, or_high=24520.0,
        side=1, orb_time="10:25", breakout_level=24520.0, underlying_stop=24485.0,
        cur_r=0.10, stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=28.0,
        option=_good_opt(strike=24400.0, atm_iv=21.0), ltp=_good_ltp(res_strike=25200.0),
    )
    assert idx_hi.approved is False
    assert any("high_idx_rv20" in v for v in idx_hi.vetoes)

    low_rv = evaluate_option_candidate(
        symbol="NIFTY", as_of_ist="10:25", spot=24500.0, or_low=24450.0, or_high=24520.0,
        side=1, orb_time="10:25", breakout_level=24520.0, underlying_stop=24485.0,
        cur_r=0.10, stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=9.5,
        option=_good_opt(strike=24400.0, atm_iv=9.0), ltp=_good_ltp(res_strike=25200.0),
    )
    assert low_rv.approved is False
    assert any("low_rv20" in v for v in low_rv.vetoes)

    # Test scan_live_options with donchian / both engine cleanly
    from tvlab.screener.options_scan import scan_live_options
    from tvlab.config import load_config

    idx = pd.date_range("2026-11-25 09:15", periods=75, freq="5min", tz="Asia/Kolkata")
    closes = [24460.0 if i < 3 else 24460.0 + (i - 2) * 3.0 for i in range(75)]
    df5 = pd.DataFrame({
        "open": [c - 1.0 for c in closes],
        "high": [c + 2.0 for c in closes],
        "low": [c - 2.0 for c in closes],
        "close": closes,
        "volume": [50_000.0] * 75,
    }, index=idx)
    idx_d = pd.bdate_range("2026-08-01", periods=80, tz="Asia/Kolkata")
    df1 = pd.DataFrame({
        "open": [24000.0 + i * 5 for i in range(80)],
        "high": [24020.0 + i * 5 for i in range(80)],
        "low": [23980.0 + i * 5 for i in range(80)],
        "close": [24010.0 + i * 5 for i in range(80)],
        "volume": [1_000_000.0] * 80,
    }, index=idx_d)

    class StubStore:
        def ohlcv(self, sym, tf, **kwargs):
            return df5 if tf == "5m" else df1

    cfg = load_config("indian_equities", "intraday")
    cands, errs = scan_live_options(
        cfg, ["NIFTY"], store=StubStore(),
        http=ChainHttp(fetcher=lambda u, t: json.dumps({"expiryDates": []}).encode(), delay=0),
        rules=OptionFilterConfig(include_delivery=False),
        signal_engine="both",
        today=idx[0].date(),
    )
    assert not errs
    assert any(c.setup == "ORB" for c in cands)
    assert all(c.symbol == "NIFTY" for c in cands)


def test_entry_and_exit_price_plan_for_approved_and_pullback_entries():
    # 1. Approved setup: tight inside bid-ask book + anchored stop/target
    ok = evaluate_option_candidate(
        symbol="RELIANCE", as_of_ist="10:25", spot=1373.2, or_low=1362.0, or_high=1373.8,
        side=1, orb_time="10:25", breakout_level=1373.8, underlying_stop=1368.0,
        cur_r=-0.10, stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=42.3,
        expiry="29-Dec-2026", dte=29, option=_good_opt(ltp=54.2, bid=54.05, ask=54.35),
        ltp=_good_ltp(),
    )
    assert ok.approved is True
    assert ok.spot_entry_low == pytest.approx(1373.8)
    assert ok.spot_entry_high == pytest.approx(1373.8 + 0.35 * 5.8, abs=0.05)
    assert ok.opt_entry_limit == pytest.approx(54.25)  # mid 54.20 + 0.05 tick inside ask 54.35
    assert ok.entry_prem_stop == pytest.approx(32.55)
    assert ok.entry_prem_target == pytest.approx(108.5)

    # 2. Extended CE pullback (INFY-like +0.74R): suggests lower pullback option limit price
    ext_ce = evaluate_option_candidate(
        symbol="INFY", as_of_ist="11:40", spot=1177.4, or_low=1154.8, or_high=1171.3,
        side=1, orb_time="09:30", breakout_level=1171.3, underlying_stop=1163.05,
        cur_r=0.74, stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=33.6,
        expiry="29-Dec-2026", dte=29,
        option=_good_opt(strike=1160.0, ltp=52.35, bid=52.10, ask=52.30, delta=0.61, strike_iv=30.44, atm_iv=30.77),
        ltp=_good_ltp(res_strike=1200.0, res_state="STRONG"),
    )
    assert ext_ce.approved is False
    assert ext_ce.spot_entry_low == pytest.approx(1171.3)
    assert ext_ce.spot_entry_high == pytest.approx(1174.19, abs=0.02)
    assert ext_ce.opt_entry_limit is not None
    assert ext_ce.opt_entry_low < ext_ce.opt_entry_limit < 52.35
    assert ext_ce.entry_prem_stop < ext_ce.opt_entry_limit < ext_ce.entry_prem_target

    # 3. Extended PE pullback (side=-1): spot bounce zone is ordered low..high below breakout
    ext_pe = evaluate_option_candidate(
        symbol="TESTPE", as_of_ist="11:00", spot=985.0, or_low=990.0, or_high=1000.0,
        side=-1, orb_time="10:00", breakout_level=990.0, underlying_stop=995.0,
        cur_r=1.0, stopped=False, htf_trend=-1, index_htf_trend=-1, rv20_pct=30.0,
        expiry="29-Dec-2026", dte=29,
        option=_good_opt(option_type="PE", strike=1000.0, ltp=30.0, bid=29.9, ask=30.1, delta=-0.60, strike_iv=25.0, atm_iv=25.0),
        ltp=_good_ltp(sup_strike=950.0, sup_state="WTT"),
    )
    assert ext_pe.spot_entry_high == pytest.approx(990.0)
    assert ext_pe.spot_entry_low == pytest.approx(990.0 - 0.35 * 5.0)
    assert ext_pe.opt_entry_low < ext_pe.opt_entry_high < 30.0


def test_top_fo_selector_and_stage2_skips_chain_on_no_signal():
    from tvlab.screener.options_scan import DEFAULT_OPTION_SCAN_SYMBOLS, scan_live_options, select_active_fo_symbols
    from tvlab.config import load_config

    class StubNse:
        def market_watch(self, index):
            assert index == "SECURITIES IN F&O"
            return [
                {"symbol": "ZOMATO", "series": "EQ", "totalTradedValue": 5e10},
                {"symbol": "RELIANCE", "series": "EQ", "totalTradedValue": 9e10},
                {"symbol": "TRENT", "series": "EQ", "totalTradedValue": 3e10},
            ]

    class BrokenNse:
        def market_watch(self, index):
            raise RuntimeError("offline")

    cfg = load_config("indian_equities", "intraday")
    top = select_active_fo_symbols(cfg, top_n=2, nse_source=StubNse())
    assert top == ["NIFTY", "RELIANCE", "ZOMATO"]
    assert select_active_fo_symbols(cfg, top_n=2, nse_source=BrokenNse()) == list(DEFAULT_OPTION_SCAN_SYMBOLS)

    # Flat prices -> side == 0 -> Stage 2 MUST make zero option-chain HTTP calls
    chain_calls = []

    def tracking_fetcher(url, timeout):
        chain_calls.append(url)
        return json.dumps({"expiryDates": []}).encode()

    idx = pd.date_range("2026-11-25 09:15", periods=30, freq="5min", tz="Asia/Kolkata")
    flat5 = pd.DataFrame({
        "open": [1000.0] * 30, "high": [1002.0] * 30,
        "low": [998.0] * 30, "close": [1000.0] * 30, "volume": [1000.0] * 30,
    }, index=idx)
    idx_d = pd.bdate_range("2026-08-01", periods=80, tz="Asia/Kolkata")
    flat1d = pd.DataFrame({
        "open": [1000.0] * 80, "high": [1002.0] * 80,
        "low": [998.0] * 80, "close": [1000.0] * 80, "volume": [100_000.0] * 80,
    }, index=idx_d)

    class FlatStore:
        def ohlcv(self, sym, tf, **kwargs):
            return flat5 if tf == "5m" else flat1d

    cands, errs = scan_live_options(
        cfg, store=FlatStore(),
        http=ChainHttp(fetcher=tracking_fetcher, delay=0),
        rules=OptionFilterConfig(include_delivery=False),
        top_fo=2, nse_source=StubNse(),
        today=idx[0].date(),
    )
    from tvlab.screener.options_scan import DEFAULT_INDEX_SCAN_SYMBOLS
    assert not errs
    assert len(cands) == 2 + len(DEFAULT_INDEX_SCAN_SYMBOLS)
    assert chain_calls == []
    assert all(c.vetoes == ("no_orb_signal",) for c in cands)


def test_rule_2_does_not_veto_cleared_strong_wall():
    # DIVISLAB-like: spot (12229) already broke ABOVE STRONG call wall (12000 -> -1.87%)
    ce = evaluate_option_candidate(
        symbol="DIVISLAB", as_of_ist="10:20", spot=12229.0,
        or_low=12076.0, or_high=12200.0, side=1, orb_time="09:45",
        breakout_level=12200.0, underlying_stop=12138.0, cur_r=0.20,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=48.0,
        option=_good_opt(strike=12100.0, ltp=490.0, bid=489.0, ask=491.0, spread_pct=0.41, atm_iv=29.0),
        ltp=_good_ltp(res_strike=12000.0, res_state="STRONG"),
    )
    assert ce.approved is True
    assert ce.strong_wall_dist_pct == pytest.approx(-1.87)
    assert not any(v.startswith("strong_call_wall_near") for v in ce.vetoes)

    # PE: spot (1580) already broke BELOW STRONG put wall (1600 -> -1.27%)
    pe = evaluate_option_candidate(
        symbol="ICICIBANK", as_of_ist="10:20", spot=1580.0,
        or_low=1585.0, or_high=1600.0, side=-1, orb_time="09:45",
        breakout_level=1585.0, underlying_stop=1600.0, cur_r=0.20,
        stopped=False, htf_trend=-1, index_htf_trend=-1, rv20_pct=32.0,
        option=_good_opt(option_type="PE", strike=1600.0, ltp=50.0, delta=-0.60, atm_iv=20.0),
        ltp=_good_ltp(sup_strike=1600.0, sup_state="STRONG"),
    )
    assert pe.approved is True
    assert pe.strong_wall_dist_pct == pytest.approx(-1.27)
    assert not any(v.startswith("strong_put_wall_near") for v in pe.vetoes)


def test_strong_default_vs_weak_preset_and_liquid_strike_picker(monkeypatch):
    from tvlab.screener import options_scan as oscan

    strong = OptionFilterConfig()
    weak = OptionFilterConfig.weak()
    assert strong.min_option_volume == 3000 and strong.max_spread_pct == 0.60
    assert weak.stop_mode == "midpoint_on_wide" and weak.max_chase_ratio == 0.75 and weak.max_entry_r == 0.35
    assert weak.effective_liquidity_floors(is_index=False) == (750, 750, 1.25)
    assert weak.effective_liquidity_floors(is_index=True) == (1000, 2000, 0.80)

    # Stock monthly option with realistic morning depth fails strong, passes weak
    maruti_opt = _good_opt(strike=13500.0, ltp=470.0, bid=467.0, ask=471.5, spread_pct=0.96, volume=1691, oi=1304, atm_iv=25.0)
    c_strong = evaluate_option_candidate(
        symbol="MARUTI", as_of_ist="10:20", spot=13605.0, or_low=13380.0, or_high=13591.0,
        side=1, orb_time="10:00", breakout_level=13591.0, underlying_stop=13485.5,
        cur_r=0.13, stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=38.45,
        option=maruti_opt, ltp=_good_ltp(res_strike=14000.0), rules=strong,
    )
    c_weak = evaluate_option_candidate(
        symbol="MARUTI", as_of_ist="10:20", spot=13605.0, or_low=13380.0, or_high=13591.0,
        side=1, orb_time="10:00", breakout_level=13591.0, underlying_stop=13485.5,
        cur_r=0.13, stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=38.45,
        option=maruti_opt, ltp=_good_ltp(res_strike=14000.0), rules=weak,
    )
    assert c_strong.approved is False
    assert c_weak.approved is True

    # prefer_liquid=True steps from thin 0.60-delta strike (980) to liquid 0.50-delta strike (1000)
    rec = {
        "underlyingValue": 1000.0,
        "data": [
            {"strikePrice": 980.0,
             "CE": {"lastPrice": 35.0, "impliedVolatility": 25.0, "openInterest": 200,
                    "totalTradedVolume": 150, "buyPrice1": 34.0, "sellPrice1": 36.0}},
            {"strikePrice": 1000.0,
             "CE": {"lastPrice": 22.0, "impliedVolatility": 24.0, "openInterest": 6000,
                    "totalTradedVolume": 9000, "buyPrice1": 21.95, "sellPrice1": 22.05},
             "PE": {"lastPrice": 18.0, "impliedVolatility": 24.5, "openInterest": 5500,
                    "totalTradedVolume": 7000}},
        ],
    }
    strict_pick = pick_option_contract(rec, spot=1000.0, dte=30, rv20_frac=0.25, side=1, target_delta=0.65)
    liq_pick = pick_option_contract(
        rec, spot=1000.0, dte=30, rv20_frac=0.25, side=1, target_delta=0.65,
        prefer_liquid=True, min_volume=750, min_oi=750, max_spread_pct=1.25,
    )
    assert strict_pick["strike"] == 980.0
    assert liq_pick["strike"] == 1000.0

    # CLI wires --weak -> OptionFilterConfig.weak(), while default remains strict strong
    captured = []
    monkeypatch.setattr(cli_mod, "_chain_client", lambda: ChainHttp(fetcher=lambda u, t: b"{}", delay=0))
    monkeypatch.setattr(oscan, "scan_live_options", lambda cfg, syms, **kw: (captured.append(kw["rules"]) or [], {}))
    runner = CliRunner()
    res_strong = runner.invoke(cli, ["options", "scan", "--symbols", "RELIANCE", "--cached", "--json", "--no-log"])
    res_weak = runner.invoke(cli, ["options", "scan", "--symbols", "RELIANCE", "--cached", "--weak", "--json", "--no-log"])
    assert res_strong.exit_code == 0 and res_weak.exit_code == 0
    assert captured[0].prefer_liquid_strike is False and captured[0].stock_max_spread_pct is None
    assert captured[1].prefer_liquid_strike is True and captured[1].stock_max_spread_pct == 1.25


def test_advisory_oi_pcr_vol_pcr_and_wall_short_covering_flow():
    from tvlab.data.option_chain import ltp_features
    from tvlab.screener.scan_log import record_from_candidate

    rec = {
        "underlyingValue": 1000.0,
        "data": [
            {
                "strikePrice": 980.0,
                "CE": {"openInterest": 1000, "changeinOpenInterest": 100, "totalTradedVolume": 2000, "lastPrice": 35.0},
                "PE": {"openInterest": 8000, "changeinOpenInterest": 3000, "totalTradedVolume": 6000, "lastPrice": 10.0},
            },
            {
                "strikePrice": 1020.0,
                "CE": {"openInterest": 9000, "changeinOpenInterest": -1200, "totalTradedVolume": 5000, "lastPrice": 15.0},
                "PE": {"openInterest": 2000, "changeinOpenInterest": 500, "totalTradedVolume": 3000, "lastPrice": 30.0},
            },
        ],
    }
    ltp = ltp_features(rec)
    assert ltp is not None
    assert ltp["oi_pcr"] == pytest.approx(1.0)
    assert ltp["vol_pcr"] == pytest.approx(9000 / 7000, abs=0.01)
    assert ltp["ce_oi_chg"] == -1100
    assert ltp["pe_oi_chg"] == 3500
    assert ltp["net_writer_bias"] == 4600
    assert ltp["res_oi_chg"] == -1200

    # Advisory fields attach cleanly and log to scan_log without creating new vetoes
    ce = evaluate_option_candidate(
        symbol="FLOW", as_of_ist="10:30", spot=1000.0,
        or_low=990.0, or_high=998.0, side=1, orb_time="10:00",
        breakout_level=998.0, underlying_stop=990.0, cur_r=0.20,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=30.0,
        option=_good_opt(atm_iv=20.0), ltp=ltp,
        index_net_writer_bias=-600000,
    )
    assert ce.approved is True
    assert ce.wall_flow == "CALL_SHORT_COVERING"
    assert ce.oi_pcr == pytest.approx(1.0)
    assert ce.net_writer_bias == 4600
    assert ce.index_net_writer_bias == -600000
    row = record_from_candidate(ce, session="2026-12-02")
    assert row["wall_flow"] == "CALL_SHORT_COVERING" and row["vol_pcr"] == ltp["vol_pcr"]
    assert row["index_net_writer_bias"] == -600000

    # Call writing cap vs Put short covering
    ltp_cap = {**ltp, "res_oi_chg": 2000, "ce_oi_chg": 4000, "pe_oi_chg": 500}
    ce_cap = evaluate_option_candidate(
        symbol="CAP", as_of_ist="10:30", spot=1000.0,
        or_low=990.0, or_high=998.0, side=1, orb_time="10:00",
        breakout_level=998.0, underlying_stop=990.0, cur_r=0.20,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=30.0,
        option=_good_opt(atm_iv=20.0), ltp=ltp_cap,
    )
    assert ce_cap.approved is True  # advisory only, zero extra veto
    assert ce_cap.wall_flow == "CALL_WRITING_CAP"


def test_options_scan_approved_only_cli(monkeypatch):
    import json
    from click.testing import CliRunner
    import tvlab.cli as cli_mod
    import tvlab.screener.options_scan as oscan
    from tvlab.cli import cli
    from tvlab.data.option_chain import ChainHttp

    good = evaluate_option_candidate(
        symbol="GOODOPT", as_of_ist="11:00", spot=1000.0,
        or_low=990.0, or_high=998.0, side=1, orb_time="10:00",
        breakout_level=998.0, underlying_stop=990.0, cur_r=0.25,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=30.0,
        option=_good_opt(atm_iv=20.0),
    )
    bad = evaluate_option_candidate(
        symbol="BADOPT", as_of_ist="11:00", spot=1010.0,
        or_low=990.0, or_high=998.0, side=1, orb_time="10:00",
        breakout_level=998.0, underlying_stop=990.0, cur_r=1.50,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=30.0,
        option=_good_opt(atm_iv=20.0),
    )
    assert good.approved is True and bad.approved is False

    monkeypatch.setattr(cli_mod, "_chain_client", lambda: ChainHttp(fetcher=lambda u, t: b"{}", delay=0))
    monkeypatch.setattr(oscan, "scan_live_options", lambda *a, **kw: ([good, bad], {}))
    runner = CliRunner()

    res_json = runner.invoke(cli, ["options", "scan", "--symbols", "GOODOPT", "--cached", "--no-log", "--approved-only", "--json"])
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    assert [r["symbol"] for r in payload["approved"]] == ["GOODOPT"]
    assert "all" not in payload

    res_tbl = runner.invoke(cli, ["options", "scan", "--symbols", "GOODOPT", "--cached", "--no-log", "--approved-only"])
    assert res_tbl.exit_code == 0, res_tbl.output
    assert "GOODOPT" in res_tbl.output
    assert "BADOPT" not in res_tbl.output
    assert "Execution Plan (Approved):" in res_tbl.output
    assert "ENTRY:" in res_tbl.output and "EXIT:" in res_tbl.output

    # When curR < 0 puts passive limit below breakout zone, label it clearly as breakout opt zone
    dip = evaluate_option_candidate(
        symbol="DIPOPT", as_of_ist="11:30", spot=995.0,
        or_low=980.0, or_high=998.0, side=1, orb_time="09:40",
        breakout_level=998.0, underlying_stop=980.0, cur_r=-0.17,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=30.0,
        dte=22,
        option=_good_opt(strike=990.0, ltp=48.0, bid=47.9, ask=48.1, atm_iv=20.0),
        ltp=_good_ltp(),
    )
    assert dip.approved is True
    monkeypatch.setattr(oscan, "scan_live_options", lambda *a, **kw: ([dip], {}))
    res_dip = runner.invoke(cli, ["options", "scan", "--symbols", "DIPOPT", "--cached", "--no-log", "--approved-only"])
    assert res_dip.exit_code == 0, res_dip.output
    flat_out = " ".join(res_dip.output.split())
    assert "breakout opt zone" in flat_out
    assert "COA=" in flat_out


def test_late_session_cutoff_and_weak_flow_index_guards():
    weak = OptionFilterConfig.weak()
    assert weak.max_scan_tod == "14:15"
    assert weak.block_opposing_wall_flow is True
    assert weak.block_counter_index_tape is True

    # 1. Late session cutoff blocks afternoon re-entries (<70m before 15:25 square-off)
    late = evaluate_option_candidate(
        symbol="TVSMOTOR", as_of_ist="15:02", spot=4410.0,
        or_low=4333.7, or_high=4397.5, side=1, orb_time="10:00",
        breakout_level=4397.5, underlying_stop=4333.7, cur_r=0.20,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=34.0,
        option=_good_opt(strike=4400.0, ltp=147.5, atm_iv=28.0),
        ltp=_good_ltp(res_strike=4600.0), rules=weak,
    )
    assert late.approved is False
    assert "late_session_cutoff(15:02>14:15)" in late.vetoes

    # 2. Weak mode blocks MARUTI-style CALL_WRITING_CAP + bearish NIFTY intraday / writer bias
    cap_ltp = {
        **_good_ltp(res_strike=14500.0),
        "res_oi_chg": 589, "ce_oi_chg": 2016, "pe_oi_chg": 65,
    }
    maruti_blocked = evaluate_option_candidate(
        symbol="MARUTI", as_of_ist="10:20", spot=13605.0,
        or_low=13380.0, or_high=13591.0, side=1, orb_time="10:00",
        breakout_level=13591.0, underlying_stop=13485.5, cur_r=0.13,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=38.45,
        option=_good_opt(strike=13500.0, ltp=470.0, volume=1691, oi=1304, spread_pct=0.96, atm_iv=25.0),
        ltp=cap_ltp, rules=weak,
        index_intraday_side=-1, index_net_writer_bias=-4519,
    )
    assert maruti_blocked.approved is False
    assert "opposing_wall_flow(CALL_WRITING_CAP)" in maruti_blocked.vetoes
    assert "counter_index_intraday(idx=-1)" in maruti_blocked.vetoes
    assert "counter_index_writer_bias(-4519)" in maruti_blocked.vetoes

    # 3. Put side blocked on PUT_WRITING_FLOOR + positive index writer bias
    put_floor_ltp = {**_good_ltp(sup_strike=950.0), "sup_oi_chg": 900, "pe_oi_chg": 3000, "ce_oi_chg": 200}
    pe_blocked = evaluate_option_candidate(
        symbol="BEAR", as_of_ist="10:30", spot=980.0,
        or_low=990.0, or_high=1000.0, side=-1, orb_time="10:00",
        breakout_level=990.0, underlying_stop=1000.0, cur_r=0.20,
        stopped=False, htf_trend=-1, index_htf_trend=-1, rv20_pct=30.0,
        option=_good_opt(option_type="PE", atm_iv=20.0), ltp=put_floor_ltp,
        rules=weak, index_intraday_side=1, index_net_writer_bias=2500,
    )
    assert pe_blocked.approved is False
    assert "opposing_wall_flow(PUT_WRITING_FLOOR)" in pe_blocked.vetoes
    assert "counter_index_intraday(idx=+1)" in pe_blocked.vetoes
    assert "counter_index_writer_bias(+2500)" in pe_blocked.vetoes

    # 4. Aligned index tape + CALL_SHORT_COVERING before 14:15 passes cleanly
    clean_ce = evaluate_option_candidate(
        symbol="LEADER", as_of_ist="10:25", spot=1220.0,
        or_low=1190.0, or_high=1215.0, side=1, orb_time="10:00",
        breakout_level=1215.0, underlying_stop=1202.5, cur_r=0.25,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=35.0,
        option=_good_opt(strike=1220.0, ltp=40.0, volume=1500, oi=1500, spread_pct=0.80, atm_iv=22.0),
        ltp={**_good_ltp(res_strike=1200.0), "res_oi_chg": -900, "ce_oi_chg": -400, "pe_oi_chg": 1200},
        rules=weak, index_intraday_side=1, index_net_writer_bias=3200,
    )
    assert clean_ce.approved is True
    assert clean_ce.wall_flow == "CALL_SHORT_COVERING"


def test_derive_wall_flow_rejects_two_sided_unwind_as_short_covering():
    from tvlab.screener.options_scan import _derive_wall_flow

    # Both CE and PE OI falling (COFORGE case: ce=-443, pe=-38) is unwinding, not covering
    assert _derive_wall_flow(1, {"res_oi_chg": -150, "ce_oi_chg": -443, "pe_oi_chg": -38}) == "CALL_UNWINDING"
    # Genuine call short covering requires puts not unwinding (pe_oi_chg >= 0)
    assert _derive_wall_flow(1, {"res_oi_chg": -150, "ce_oi_chg": -443, "pe_oi_chg": 120}) == "CALL_SHORT_COVERING"
    # Symmetric bearish case: both PE and CE falling is PUT_UNWINDING, not PUT_SHORT_COVERING
    assert _derive_wall_flow(-1, {"sup_oi_chg": -200, "pe_oi_chg": -500, "ce_oi_chg": -40}) == "PUT_UNWINDING"
    assert _derive_wall_flow(-1, {"sup_oi_chg": -200, "pe_oi_chg": -500, "ce_oi_chg": 80}) == "PUT_SHORT_COVERING"


def test_opposing_coa_regime_and_lagging_sector_rs_1d_vetoed():
    ce_bear_coa = evaluate_option_candidate(
        symbol="COFORGE", as_of_ist="10:20", spot=2255.3,
        or_low=2221.2, or_high=2251.9, side=1, orb_time="09:55",
        breakout_level=2251.9, underlying_stop=2221.2, cur_r=0.11,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=35.4,
        option=_good_opt(strike=2240.0, ltp=76.85, atm_iv=32.9),
        ltp=_good_ltp(coa_regime="BEARISH"),
        sector="IT", sector_status="LEADING", sector_rs_1d=-0.34,
        rules=OptionFilterConfig.weak(),
    )
    assert ce_bear_coa.approved is False
    assert "opposing_coa_regime(BEARISH)" in ce_bear_coa.vetoes
    assert any("lagging_intraday_sector" in v for v in ce_bear_coa.vetoes)

    pe_bull_coa = evaluate_option_candidate(
        symbol="BULLPE", as_of_ist="10:30", spot=980.0,
        or_low=990.0, or_high=1000.0, side=-1, orb_time="10:00",
        breakout_level=990.0, underlying_stop=1000.0, cur_r=0.20,
        stopped=False, htf_trend=-1, index_htf_trend=-1, rv20_pct=30.0,
        option=_good_opt(option_type="PE", atm_iv=20.0),
        ltp=_good_ltp(coa_regime="BULLISH"),
        sector="Auto", sector_status="LEADING", sector_rs_1d=0.55,
    )
    assert pe_bull_coa.approved is False
    assert "opposing_coa_regime(BULLISH)" in pe_bull_coa.vetoes
    assert any("strong_intraday_sector_for_pe" in v for v in pe_bull_coa.vetoes)


def test_scan_live_options_defaults_to_confirm_close_blocking_wick_fakeout():
    from datetime import date, timedelta
    from zoneinfo import ZoneInfo
    from tvlab.config import load_config
    from tvlab.screener.options_scan import scan_live_options

    ist = ZoneInfo("Asia/Kolkata")
    day = date(2026, 12, 7)
    idx5 = pd.date_range("2026-12-07 09:15", periods=5, freq="5min", tz=ist)
    # Bar 3 wicks above OR high (100.5) to 100.9, but closes back inside at 100.2; bar 4 also stays inside
    df5 = pd.DataFrame({
        "open": [100.0, 100.0, 100.0, 100.2, 100.1],
        "high": [100.5, 100.4, 100.3, 100.9, 100.3],
        "low": [99.5, 99.6, 99.7, 100.0, 99.9],
        "close": [100.1, 100.0, 100.2, 100.2, 100.1],
        "volume": [100_000.0] * 5,
    }, index=idx5)
    idx1d = pd.bdate_range("2026-08-01", periods=80, tz=ist)
    df1d = pd.DataFrame({
        "open": [90.0 + i * 0.12 for i in range(80)],
        "high": [91.5 + i * 0.12 for i in range(80)],
        "low": [88.5 + i * 0.12 for i in range(80)],
        "close": [90.5 + i * 0.12 for i in range(80)],
        "volume": [1_000_000.0] * 80,
    }, index=idx1d)

    class StubStore:
        def ohlcv(self, sym, tf, **kw):
            return df5 if tf == "5m" else df1d

    expiry = (day + timedelta(days=20)).strftime("%d-%b-%Y")
    cfg = load_config("indian_equities", "intraday")
    cands_default, _ = scan_live_options(
        cfg, ["RELIANCE"], store=StubStore(),
        http=ChainHttp(fetcher=lambda u, t: json.dumps({"expiryDates": [expiry]}).encode(), delay=0),
        rules=OptionFilterConfig(include_delivery=False, require_htf_alignment=False),
        today=day,
    )
    assert cands_default[0].approved is False
    assert "no_orb_signal" in cands_default[0].vetoes

    cands_wick, _ = scan_live_options(
        cfg, ["RELIANCE"], store=StubStore(),
        http=ChainHttp(fetcher=lambda u, t: json.dumps({"expiryDates": [expiry]}).encode(), delay=0),
        rules=OptionFilterConfig(include_delivery=False, require_htf_alignment=False, confirm_close=False),
        today=day,
    )
    assert "no_orb_signal" not in cands_wick[0].vetoes


def test_vol_regime_sizing_scales_live_lots_and_defaults_off():
    base = dict(
        symbol="RELIANCE", as_of_ist="10:25", spot=1373.2,
        or_low=1362.0, or_high=1373.8, side=1, orb_time="10:25",
        breakout_level=1373.8, underlying_stop=1362.0, cur_r=-0.05,
        stopped=False, htf_trend=1, index_htf_trend=1,
        option=_good_opt(atm_iv=24.0, lot_size=10), ltp=_good_ltp(),
    )
    sized_rules = OptionFilterConfig(vol_regime_sizing=True)

    cheap = evaluate_option_candidate(**base, rv20_pct=30.0, rules=sized_rules)  # IV/RV 0.80
    rich = evaluate_option_candidate(**base, rv20_pct=24.0, rules=sized_rules)   # IV/RV 1.00
    assert cheap.approved is True and rich.approved is True
    assert cheap.recommended_lots > rich.recommended_lots

    # Flag off: the same two candidates size identically - the rule is opt-in.
    flat_cheap = evaluate_option_candidate(**base, rv20_pct=30.0)
    flat_rich = evaluate_option_candidate(**base, rv20_pct=24.0)
    assert flat_cheap.recommended_lots == flat_rich.recommended_lots

    defaults = OptionFilterConfig()
    assert defaults.vol_regime_sizing is False
    assert defaults.vol_size_min == 0.5 and defaults.vol_size_max == 1.5
    assert defaults.vol_size_cheap_iv_rv == 0.90 and defaults.vol_size_rich_iv_rv == 1.05


def test_live_iv_percentile_gate_and_warmup():
    from datetime import date
    import pandas as pd
    from tvlab.screener.options_scan import iv_percentile_from_panel
    from tvlab.screener.scan_log import record_from_candidate

    panel = pd.DataFrame([
        {"as_of": "2026-11-20", "symbol": "RELIANCE", "atm_iv": 16.0},
        {"as_of": "2026-11-21", "symbol": "RELIANCE", "atm_iv": 18.0},
        {"as_of": "2026-11-22", "symbol": "RELIANCE", "atm_iv": 20.0},
        {"as_of": "2026-11-23", "symbol": "RELIANCE", "atm_iv": 22.0},
        {"as_of": "2026-11-24", "symbol": "RELIANCE", "atm_iv": 24.0},
        # Same-day row on as_of must be excluded so the rank stays causal
        {"as_of": "2026-11-25", "symbol": "RELIANCE", "atm_iv": 99.0},
        {"as_of": "2026-11-24", "symbol": "INFY", "atm_iv": 20.0},
    ])

    # Warmup shortfall (< 5 sessions) leaves rank None (gate inert)
    assert iv_percentile_from_panel(
        panel, "INFY", 30.0, as_of=date(2026, 11, 25), min_sessions=5,
    ) is None

    # 5 prior sessions [16, 18, 20, 22, 24]: 26.0 is above all 5 -> 1.0; 17.0 -> 0.2
    assert iv_percentile_from_panel(
        panel, "RELIANCE.NS", 26.0, as_of=date(2026, 11, 25), min_sessions=5,
    ) == pytest.approx(1.0)
    assert iv_percentile_from_panel(
        panel, "RELIANCE", 17.0, as_of=date(2026, 11, 25), min_sessions=5,
    ) == pytest.approx(0.2)

    base = dict(
        symbol="RELIANCE", as_of_ist="10:25", spot=1373.2,
        or_low=1362.0, or_high=1373.8, side=1, orb_time="10:25",
        breakout_level=1373.8, underlying_stop=1362.0, cur_r=-0.05,
        stopped=False, htf_trend=1, index_htf_trend=1, rv20_pct=30.0,
        ltp=_good_ltp(), as_of=date(2026, 11, 25), chain_panel=panel,
    )
    gated = OptionFilterConfig(max_iv_pctile=0.80, iv_pctile_min_sessions=5)

    # Expensive vs trailing panel (26.0 -> rank 1.0 > 0.80) is vetoed even though IV/RV < 1.05
    rich = evaluate_option_candidate(**base, option=_good_opt(atm_iv=26.0), rules=gated)
    assert rich.approved is False
    assert rich.iv_pctile_rank == pytest.approx(1.0)
    assert any(v.startswith("high_iv_pctile(") for v in rich.vetoes)

    # Cheap vs trailing panel (17.0 -> rank 0.2 <= 0.80) passes and records rank
    cheap = evaluate_option_candidate(**base, option=_good_opt(atm_iv=17.0), rules=gated)
    assert cheap.approved is True
    assert cheap.iv_pctile_rank == pytest.approx(0.2)
    rec = record_from_candidate(cheap, session="2026-11-25")
    assert rec["iv_pctile_rank"] == pytest.approx(0.2)

    # Gate off by default -> iv_pctile_rank stays None and rich IV passes
    off = evaluate_option_candidate(**base, option=_good_opt(atm_iv=26.0))
    assert off.approved is True
    assert off.iv_pctile_rank is None
    assert OptionFilterConfig().max_iv_pctile is None

    # Warmup shortfall on INFY leaves the gated scan inert, not vetoed
    warmup = evaluate_option_candidate(
        **{**base, "symbol": "INFY"}, option=_good_opt(atm_iv=26.0), rules=gated,
    )
    assert warmup.approved is True
    assert warmup.iv_pctile_rank is None


def test_cli_options_scan_max_iv_pctile_wiring(monkeypatch):
    from click.testing import CliRunner
    import tvlab.cli as cli_mod
    import tvlab.screener.options_scan as oscan
    from tvlab.cli import cli
    from tvlab.data.option_chain import ChainHttp

    captured = []
    monkeypatch.setattr(cli_mod, "_chain_client", lambda: ChainHttp(fetcher=lambda u, t: b"{}", delay=0))
    monkeypatch.setattr(oscan, "scan_live_options", lambda cfg, syms, **kw: (captured.append(kw["rules"]) or [], {}))
    runner = CliRunner()
    res_def = runner.invoke(cli, ["options", "scan", "--symbols", "RELIANCE", "--cached", "--json", "--no-log"])
    res_set = runner.invoke(cli, [
        "options", "scan", "--symbols", "RELIANCE", "--cached", "--json", "--no-log",
        "--max-iv-pctile", "0.8",
    ])
    assert res_def.exit_code == 0 and res_set.exit_code == 0
    assert captured[0].max_iv_pctile is None
    assert captured[1].max_iv_pctile == pytest.approx(0.8)


def test_all_nse_indices_in_defaults_and_1d_fallback():
    from tvlab.config import load_config
    from tvlab.data.base import DataError
    from tvlab.screener.options_scan import (
        DEFAULT_INDEX_SCAN_SYMBOLS,
        DEFAULT_OPTION_SCAN_SYMBOLS,
        INDEX_YF_MAP,
        _stage1_scan_symbol,
        select_active_fo_symbols,
    )
    from tvlab.strategy import get

    assert set(DEFAULT_INDEX_SCAN_SYMBOLS) == {
        "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50",
    }
    for sym in DEFAULT_INDEX_SCAN_SYMBOLS:
        assert sym in DEFAULT_OPTION_SCAN_SYMBOLS
        assert sym in INDEX_YF_MAP

    class StubNse:
        def market_watch(self, index):
            return [{"symbol": "RELIANCE", "series": "EQ", "totalTradedValue": 9e10}]

    cfg = load_config("indian_equities", "intraday")
    with_all = select_active_fo_symbols(
        cfg, top_n=1, nse_source=StubNse(), indices=DEFAULT_INDEX_SCAN_SYMBOLS,
    )
    assert with_all == [*DEFAULT_INDEX_SCAN_SYMBOLS, "RELIANCE"]

    idx5 = pd.date_range("2026-12-07 09:15", periods=10, freq="5min", tz="Asia/Kolkata")
    df5 = pd.DataFrame({
        "open": [100.0] * 10, "high": [101.0] * 10, "low": [99.0] * 10,
        "close": [100.5] * 10, "volume": [1000.0] * 10,
    }, index=idx5)

    class MidcpStore:
        def ohlcv(self, sym, tf, **kw):
            if tf == "1d":
                raise DataError("only 1 bars returned")
            return df5

    strat_orb = get("orb")({"session_tz": "Asia/Kolkata", "exit_tod": "15:25", "allow_short": True})
    st, err = _stage1_scan_symbol(
        "MIDCPNIFTY", store=MidcpStore(), strat_orb=strat_orb, strat_don=None,
        engine="orb", source=None, use_cache=True, rules=OptionFilterConfig(),
    )
    assert err is None and st is not None
    assert st["htf"] == 0 and st["df1d"] is None
