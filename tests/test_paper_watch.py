"""Tests for the rate-safe continuous paper watcher (``PaperWatchSession`` & ``tvlab paper watch``)."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from click.testing import CliRunner

from tvlab import cli as cli_mod
from tvlab.cli import cli
from tvlab.config import load_config
from tvlab.data.option_chain import ChainHttp
from tvlab.execution.openalgo import OpenAlgoClient, OpenAlgoConfig
from tvlab.execution.watch import PaperWatchSession, WatchConfig

IST = ZoneInfo("Asia/Kolkata")


def _sample_frames(day_str: str = "2026-12-09"):
    # 5m bars: first 3 OR bars 99.5..100.5 (~1%), 4th+ bars break out to 100.7 for M&M, flat for FLAT
    idx5 = pd.date_range(f"{day_str} 09:15", periods=6, freq="5min", tz=IST)
    df5_break = pd.DataFrame({
        "open": [100.0, 100.0, 100.0, 100.5, 100.6, 100.6],
        "high": [100.5, 100.4, 100.3, 100.8, 100.8, 100.8],
        "low": [99.5, 99.6, 99.7, 100.4, 100.5, 100.5],
        "close": [100.1, 100.0, 100.2, 100.7, 100.7, 100.7],
        "volume": [100_000.0] * 6,
    }, index=idx5)
    df5_flat = pd.DataFrame({
        "open": [100.0] * 6, "high": [100.5] * 6, "low": [99.5] * 6,
        "close": [100.0] * 6, "volume": [50_000.0] * 6,
    }, index=idx5)

    idx1d = pd.bdate_range("2026-08-01", periods=80, tz=IST)
    df1d = pd.DataFrame({
        "open": [90.0 + i * 0.12 for i in range(80)],
        "high": [91.5 + i * 0.12 for i in range(80)],
        "low": [88.5 + i * 0.12 for i in range(80)],
        "close": [90.5 + i * 0.12 for i in range(80)],
        "volume": [1_000_000.0] * 80,
    }, index=idx1d)
    return df5_break, df5_flat, df1d


def test_watch_session_caches_daily_and_prefilters_quiet_vs_breakout():
    df5_break, df5_flat, df1d = _sample_frames()
    calls_1d = []
    calls_5m = []
    spark_prices = {"M&M": 100.0, "FLATSTOCK": 100.0}  # quiet cycle first (inside 99.5..100.5)

    class StubStore:
        def ohlcv(self, sym, tf, **kw):
            if tf == "1d":
                calls_1d.append(sym)
                return df1d
            calls_5m.append(sym)
            return df5_break if sym.startswith("M&M") else df5_flat

        def source(self, name):
            return StubNse()

    class StubNse:
        def trading_holidays(self):
            return set()

    class StubSpark:
        def fetch_spark(self, symbols, **kw):
            return {s: {"ltp": spark_prices.get(s, 100.0)} for s in symbols}

    expiry = (date(2026, 12, 9) + timedelta(days=20)).strftime("%d-%b-%Y")

    def chain_fetcher(url, timeout):
        if "contract-info" in url:
            return json.dumps({"expiryDates": [expiry]}).encode()
        return json.dumps({
            "records": {
                "underlyingValue": 100.7,
                "data": [
                    {
                        "strikePrice": 100.0,
                        "CE": {
                            "openInterest": 5000, "changeinOpenInterest": -400,
                            "totalTradedVolume": 6000, "lastPrice": 4.2,
                            "impliedVolatility": 18.0, "buyPrice1": 4.18, "sellPrice1": 4.20,
                            "buyQty1": 5000, "sellQty1": 5000,
                        },
                        "PE": {
                            "openInterest": 6000, "changeinOpenInterest": 800,
                            "totalTradedVolume": 5000, "lastPrice": 3.0,
                            "impliedVolatility": 19.0, "buyPrice1": 2.98, "sellPrice1": 3.02,
                        },
                    },
                    {
                        "strikePrice": 120.0,
                        "CE": {"openInterest": 9000, "changeinOpenInterest": -1200, "totalTradedVolume": 8000, "lastPrice": 0.4},
                        "PE": {"openInterest": 1000, "lastPrice": 20.0},
                    },
                ],
            }
        }).encode()

    placed = []
    closed = []

    def poster(url, payload, timeout):
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True, "mode": "analyze"}}
        if url.endswith("/orderbook"):
            return {"status": "success", "data": {"orders": placed}}
        if url.endswith("/positionbook"):
            return {"status": "success", "data": []}
        if url.endswith("/placeorder"):
            placed.append(payload)
            return {"status": "success", "orderid": f"OA-{len(placed)}"}
        if url.endswith("/closeposition"):
            closed.append(payload)
            return {"status": "success", "closed_positions": len(placed)}
        raise AssertionError(f"unexpected URL: {url}")

    clock = {"now": datetime(2026, 12, 9, 9, 20, tzinfo=IST)}  # before 09:30 -> WAIT_OR
    client = OpenAlgoClient(OpenAlgoConfig(api_key="test_k"), poster=poster)
    sess = PaperWatchSession(
        load_config("indian_equities", "intraday"),
        WatchConfig(
            interval_sec=15, tier="weak", auto_execute=True,
            include_delivery=False, include_sector_rs=False, include_news=False,
            max_orders_per_day=1,
        ),
        client=client,
        symbols=["M&M", "FLATSTOCK"],
        store=StubStore(),
        http=ChainHttp(fetcher=chain_fetcher, delay=0),
        nse_source=StubNse(),
        spark_source=StubSpark(),
        now_fn=lambda: clock["now"],
        sleep_fn=lambda _: None,
    )
    # Bypass lot lookup gap on synthetic price by giving M&M valid lot via OptionFilterConfig?
    # M&M has lot size in option_costs fallback; let's verify cycle progression:

    # Cycle 1: 09:20 IST -> WAIT_OR (0 bars/chain calls)
    r1 = sess.run_once()
    assert r1.state == "WAIT_OR"
    assert calls_1d == [] and calls_5m == []

    # Cycle 2: 09:35 IST -> warms 1d & OR once; neither breaks -> triggered=[]
    clock["now"] = datetime(2026, 12, 9, 9, 35, tzinfo=IST)
    r2 = sess.run_once()
    assert r2.state == "SCANNED"
    assert r2.prefilter_source == "yahoo_spark"
    assert r2.triggered_symbols == ()
    c1d_after_warm = len(calls_1d)
    assert c1d_after_warm > 0

    # Cycle 3: quiet minute -> ZERO 1d calls and ZERO 5m calls!
    calls_5m.clear()
    r3 = sess.run_once()
    assert r3.triggered_symbols == ()
    assert len(calls_1d) == c1d_after_warm
    assert calls_5m == []

    # Cycle 4: M&M breaks OR high -> ONLY ^NSEI + M&M probed (FLATSTOCK skipped!), ^NSEI 1d fetched once
    spark_prices["M&M"] = 100.7
    r4 = sess.run_once()
    assert r4.triggered_symbols == ("M&M",)
    assert "M&M.NS" in calls_5m
    assert "FLATSTOCK.NS" not in calls_5m
    assert set(calls_1d) == {"M&M.NS", "FLATSTOCK.NS", "^NSEI"}
    total_1d_after_r4 = len(calls_1d)

    # Cycle 4b: repeat trigger -> ZERO new 1d fetches for any symbol or ^NSEI
    r4b = sess.run_once()
    assert r4b.triggered_symbols == ("M&M",)
    assert len(calls_1d) == total_1d_after_r4

    # Cycle 5: 15:02 IST -> NO_NEW_ENTRIES
    clock["now"] = datetime(2026, 12, 9, 15, 2, tzinfo=IST)
    r5 = sess.run_once()
    assert r5.state == "NO_NEW_ENTRIES"

    # Cycle 6: 15:16 IST -> EOD_CLOSED, but no positions are open and no
    # strategy can be attributed, so the account-wide /closeposition is NOT sent.
    clock["now"] = datetime(2026, 12, 9, 15, 16, tzinfo=IST)
    r6 = sess.run_once()
    assert r6.state == "EOD_CLOSED"
    assert closed == []


def _eod_watch(force: bool):
    placed, globals_ = [], []

    def poster(url, payload, timeout):
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/positionbook"):
            return {"status": "success", "data": [
                {"symbol": "AAA29DEC26100CE", "exchange": "NFO", "product": "MIS", "quantity": 175},
            ]}
        if url.endswith("/tradebook"):
            return {"status": "success", "data": [
                {"strategy": "tvlab_weak", "symbol": "AAA29DEC26100CE", "exchange": "NFO",
                 "product": "MIS", "action": "BUY", "quantity": 175},
            ]}
        if url.endswith("/placeorder"):
            placed.append(payload)
            return {"status": "success", "orderid": "CLS-1"}
        if url.endswith("/closeposition"):
            globals_.append(payload)
            return {"status": "success", "closed_positions": 1}
        raise AssertionError(f"unexpected URL: {url}")

    class FakeNse:
        def trading_holidays(self):
            return []

    client = OpenAlgoClient(OpenAlgoConfig(api_key="k", strategy="tvlab"), poster=poster)
    sess = PaperWatchSession(
        load_config("indian_equities", "intraday"),
        WatchConfig(
            auto_execute=True, product="MIS", include_sector_rs=False,
            force_global_squareoff=force,
        ),
        client=client,
        symbols=[],
        nse_source=FakeNse(),
        now_fn=lambda: datetime(2026, 12, 9, 15, 16, tzinfo=IST),
    )
    return sess, placed, globals_


def test_watch_eod_is_strategy_scoped_and_global_close_needs_force():
    sess, placed, globals_ = _eod_watch(force=False)
    res = sess.run_once()
    assert res.state == "EOD_CLOSED"
    assert [(p["symbol"], p["action"], p["strategy"]) for p in placed] == [
        ("AAA29DEC26100CE", "SELL", "tvlab_weak")
    ]
    assert globals_ == []

    forced_sess, forced_placed, forced_globals = _eod_watch(force=True)
    forced_res = forced_sess.run_once()
    assert forced_res.state == "EOD_CLOSED"
    assert forced_placed == []
    assert len(forced_globals) == 1
    assert forced_globals[0]["strategy"] == "tvlab"

    # --force-global-close still flattens after tagged exits succeeded.
    tagged_sess, tagged_placed, tagged_globals = _eod_watch(force=True)
    from tvlab.execution.openalgo import OpenAlgoOrderRequest

    tagged_sess.exit_manager.register_order(
        OpenAlgoOrderRequest(
            symbol="AAA29DEC26100CE", exchange="NFO", action="BUY", quantity=175,
            price=80.0, product="MIS", strategy="tvlab_weak", underlying="AAA",
        ),
        opened_at=datetime(2026, 12, 9, 10, 0, tzinfo=IST),
    )
    tagged_res = tagged_sess.run_once()
    assert tagged_res.state == "EOD_CLOSED"
    assert [(p["action"], p["strategy"]) for p in tagged_placed] == [("SELL", "tvlab_weak")]
    assert len(tagged_globals) == 1


def test_run_loop_survives_a_failed_cycle():
    from tvlab.execution.watch import WatchCycleResult

    class FakeNse:
        def trading_holidays(self):
            return []

    sess = PaperWatchSession(
        load_config("indian_equities", "intraday"),
        WatchConfig(interval_sec=1),
        symbols=[],
        nse_source=FakeNse(),
        sleep_fn=lambda _: None,
    )
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("broker hiccup")
        return WatchCycleResult(timestamp_ist="2026-12-09 10:05:00", state="SCANNED")

    sess.run_once = flaky  # type: ignore[method-assign]
    history = sess.run_loop(max_cycles=2)
    assert [r.state for r in history] == ["CYCLE_ERROR", "SCANNED"]
    assert "broker hiccup" in history[0].errors["cycle"]
    assert calls["n"] == 2


def test_cli_paper_watch_once_json(monkeypatch):
    from tvlab.execution.watch import WatchCycleResult

    class StubSess:
        def run_loop(self, *, max_cycles=0, on_cycle=None):
            res = WatchCycleResult(
                timestamp_ist="2026-12-09 10:50:00",
                state="SCANNED",
                triggered_symbols=("M&M",),
                approved_symbols=("M&M",),
                orders=({
                    "symbol": "M&M29DEC263400CE", "exchange": "NFO", "action": "BUY",
                    "quantity": 175, "price": 88.05, "execution_status": "SUGGESTION",
                },),
                prefilter_source="yahoo_spark",
            )
            if on_cycle:
                on_cycle(res)
            return [res]

    monkeypatch.setattr(cli_mod, "_chain_client", lambda: object())
    monkeypatch.setattr(cli_mod, "_make_watch_session", lambda *a, **kw: StubSess())

    runner = CliRunner()
    res = runner.invoke(cli, ["paper", "watch", "--once", "--no-spark", "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output.strip())
    assert payload["state"] == "SCANNED"
    assert payload["orders"][0]["symbol"] == "M&M29DEC263400CE"
