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
    assert not errs
    assert len(cands) == 3
    assert chain_calls == []
    assert all(c.vetoes == ("no_orb_signal",) for c in cands)
