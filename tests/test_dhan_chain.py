"""Tests for Dhan option-chain adapter, feed-health assessment, and auto-fallback."""

import pandas as pd
import pytest

from tvlab.config import load_config
from tvlab.data.base import DataError
from tvlab.data.dhan_chain import (
    DhanChainAdapter,
    DhanCredentials,
    DhanUnderlyingSpec,
    dhan_to_nse_record,
    load_dhan_instrument_master,
)
from tvlab.data.option_chain import ChainHttp, FeedHealthState, assess_chain_health
from tvlab.screener.options_scan import OptionFilterConfig, scan_live_options


def _dhan_payload(iv=22.5, bid_qty=1500, ask_qty=2000):
    return {
        "data": {
            "last_price": 24500.0,
            "oc": {
                "24400.000000": {
                    "ce": {
                        "last_price": 210.0, "implied_volatility": iv, "oi": 12000, "volume": 25000,
                        "top_bid_price": 209.5, "top_ask_price": 210.3,
                        "top_bid_quantity": bid_qty, "top_ask_quantity": ask_qty,
                    },
                    "pe": {
                        "last_price": 90.0, "implied_volatility": iv, "oi": 8000, "volume": 14000,
                        "top_bid_price": 89.8, "top_ask_price": 90.2,
                        "top_bid_quantity": bid_qty, "top_ask_quantity": ask_qty,
                    },
                },
                "24500.000000": {
                    "ce": {
                        "last_price": 145.0, "implied_volatility": iv, "oi": 18000, "volume": 40000,
                        "top_bid_price": 144.6, "top_ask_price": 145.2,
                        "top_bid_quantity": bid_qty, "top_ask_quantity": ask_qty,
                    },
                    "pe": {
                        "last_price": 135.0, "implied_volatility": iv, "oi": 16000, "volume": 35000,
                        "top_bid_price": 134.5, "top_ask_price": 135.1,
                        "top_bid_quantity": bid_qty, "top_ask_quantity": ask_qty,
                    },
                },
            },
        }
    }


def test_dhan_to_nse_record_and_health_classification(tmp_path):
    rec = dhan_to_nse_record(_dhan_payload(), lot_size=75)
    assert rec["underlyingValue"] == 24500.0
    assert rec["marketLot"] == 75
    assert [r["strikePrice"] for r in rec["data"]] == [24400.0, 24500.0]
    assert rec["data"][0]["CE"]["buyQuantity1"] == 1500

    health_ok = assess_chain_health(rec, require_depth=True)
    assert health_ok.state == FeedHealthState.EXECUTABLE
    assert health_ok.canonical_eligible is True

    rec_no_iv = dhan_to_nse_record(_dhan_payload(iv=0.0), lot_size=75)
    health_iv = assess_chain_health(rec_no_iv, require_depth=True)
    assert health_iv.state == FeedHealthState.SCHEMA_INCOMPLETE
    assert health_iv.derived_iv_eligible is True

    rec_no_depth = dhan_to_nse_record(_dhan_payload(bid_qty=0, ask_qty=0), lot_size=75)
    health_depth = assess_chain_health(rec_no_depth, require_depth=True)
    assert health_depth.state == FeedHealthState.DEPTH_UNAVAILABLE

    master_csv = tmp_path / "dhan_master.csv"
    master_csv.write_text(
        "SEM_EXM_EXCH_ID,SEM_TRADING_SYMBOL,SEM_SMST_SECURITY_ID,SEM_INSTRUMENT_NAME,SEM_LOT_UNITS\n"
        "NSE,RELIANCE,2885,EQUITY,1\n"
        "NSE,RELIANCE-29Dec2026-1360-CE,55001,OPTSTK,500\n",
        encoding="utf-8",
    )
    specs = load_dhan_instrument_master(master_csv)
    assert specs["RELIANCE"].security_id == 2885
    assert specs["RELIANCE"].lot_size == 500


def test_scan_live_options_auto_falls_back_to_dhan(monkeypatch):
    def fake_dhan(path, body):
        if path == "/optionchain/expirylist":
            return {"data": ["2026-12-29"]}
        if path == "/optionchain":
            return _dhan_payload(iv=22.0, bid_qty=1500, ask_qty=1500)
        raise AssertionError(path)

    adapter = DhanChainAdapter(
        DhanCredentials("cid", "tok"),
        min_interval_sec=0.0,
        request_fn=fake_dhan,
    )
    adapter.register_spec(DhanUnderlyingSpec("RELIANCE", 2885, "NSE_EQ", lot_size=500))

    def failing_nse(url, timeout):
        raise DataError("NSE interstitial")

    # Build deterministic 5m + 1d fake DataStore (breakout at bar 6 ~09:45 IST, cur_r ~ +0.20R)
    idx = pd.date_range("2026-11-25 09:15", periods=75, freq="5min", tz="Asia/Kolkata")
    closes = [1368.0 if i < 3 else (1375.2 if i >= 6 else 1372.0) for i in range(75)]
    df5 = pd.DataFrame({
        "open": [1365.0 if i < 3 else closes[i] - 0.3 for i in range(75)],
        "high": [1374.0 if i < 3 else closes[i] + 0.3 for i in range(75)],
        "low": [1362.0 if i < 3 else closes[i] - 0.3 for i in range(75)],
        "close": closes,
        "volume": [10_000.0] * 75,
    }, index=idx)
    idx_d = pd.bdate_range("2026-08-01", periods=80, tz="Asia/Kolkata")
    df1 = pd.DataFrame({
        "open": [1300.0 + i for i in range(80)],
        "high": [1305.0 + i for i in range(80)],
        "low": [1295.0 + i for i in range(80)],
        "close": [1302.0 + i for i in range(80)],
        "volume": [1_000_000.0] * 80,
    }, index=idx_d)

    class StubStore:
        def ohlcv(self, sym, tf, **kwargs):
            return df5 if tf == "5m" else df1

    cfg = load_config("indian_equities", "intraday")
    cands, errs = scan_live_options(
        cfg, ["RELIANCE"], store=StubStore(),
        http=ChainHttp(fetcher=failing_nse, delay=0.0),
        rules=OptionFilterConfig(include_delivery=False),
        chain_source="auto",
        dhan_client=adapter,
        today=idx[0].date(),
    )
    assert not errs
    assert len(cands) == 1
    assert cands[0].feed_health == "EXECUTABLE"
    assert cands[0].lot_size == 500
    assert cands[0].option_ltp is not None
