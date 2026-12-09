"""Tests for orderbook lifecycle sync, stale LIMIT cancel, broker SL-M ratchet, and MIS restart guard."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from click.testing import CliRunner

from tvlab.cli import cli
from tvlab.config import load_config
from tvlab.execution.exit_manager import ExitPolicyConfig, PositionExitManager
from tvlab.execution.openalgo import OpenAlgoClient, OpenAlgoConfig, OpenAlgoOrderRequest
from tvlab.execution.watch import PaperWatchSession, WatchConfig

IST = ZoneInfo("Asia/Kolkata")


def test_openalgo_client_modify_and_cancel_schemas():
    sent = []

    def poster(url, payload, timeout):
        sent.append((url, payload))
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        return {"status": "success"}

    client = OpenAlgoClient(OpenAlgoConfig(api_key="mykey", strategy="tvlab"), poster=poster)
    sl_req = OpenAlgoOrderRequest(
        symbol="SBIN29DEC26800CE",
        exchange="NFO",
        action="SELL",
        quantity=750,
        pricetype="SL-M",
        product="MIS",
        price=99.0,  # SL-M coerces price -> 0.0
        trigger_price=32.5,
        strategy="tvlab_weak",
    )
    client.modify_order("ORD-123", sl_req)
    mod_url, mod_body = sent[-1]
    assert mod_url.endswith("/modifyorder")
    assert mod_body["orderid"] == "ORD-123"
    assert mod_body["strategy"] == "tvlab_weak"
    assert mod_body["pricetype"] == "SL-M"
    assert mod_body["price"] == 0.0
    assert mod_body["trigger_price"] == 32.5
    assert mod_body["disclosed_quantity"] == 0

    client.cancel_order("ORD-123", strategy="tvlab_weak")
    can_url, can_body = sent[-1]
    assert can_url.endswith("/cancelorder")
    assert can_body == {"apikey": "mykey", "orderid": "ORD-123", "strategy": "tvlab_weak"}


def test_pending_limit_entry_fill_sync_and_timeout_cancel():
    t0 = datetime(2026, 12, 9, 10, 0, tzinfo=IST)
    ob_orders = []
    pos_book = []
    cancelled = []

    def poster(url, payload, timeout):
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/orderbook"):
            return {"status": "success", "data": {"orders": ob_orders}}
        if url.endswith("/positionbook"):
            return {"status": "success", "data": pos_book}
        if url.endswith("/cancelorder"):
            cancelled.append(payload)
            return {"status": "success"}
        raise AssertionError(url)

    client = OpenAlgoClient(OpenAlgoConfig(api_key="k"), poster=poster)
    mgr = PositionExitManager(ExitPolicyConfig(mode="dynamic", entry_timeout_min=5.0))

    # Case 1: LIMIT stays open then fills at 19.50 (better than 20.00 limit)
    req_fill = OpenAlgoOrderRequest(
        symbol="SBIN29DEC26800CE", exchange="NFO", action="BUY", quantity=750,
        pricetype="LIMIT", product="MIS", price=20.0, strategy="tvlab_weak",
        underlying="SBIN", spot_stop=790.0, option_stop=12.0, option_target=40.0,
    )
    tp = mgr.register_order(req_fill, spot_entry=800.0, opened_at=t0, lot_size=750, entry_orderid="E-1")
    assert tp.entry_status == "PENDING"

    ob_orders.append({
        "orderid": "E-1", "symbol": "SBIN29DEC26800CE", "exchange": "NFO",
        "strategy": "tvlab_weak", "order_status": "open", "price": 20.0,
    })
    # Tick at +2 min: still unfilled, no action taken
    assert mgr.sync_and_evaluate(client, spot_prices={"SBIN": 801.0}, now_ist=t0 + timedelta(minutes=2)) == []
    assert cancelled == []

    # Tick at +3 min: fills at 19.50 and appears in positionbook
    ob_orders[0]["order_status"] = "complete"
    ob_orders[0]["average_price"] = 19.50
    pos_book.append({
        "symbol": "SBIN29DEC26800CE", "exchange": "NFO", "product": "MIS",
        "quantity": 750, "average_price": 19.50, "ltp": 21.0,
    })
    evs_fill = mgr.sync_and_evaluate(client, spot_prices={"SBIN": 802.0}, now_ist=t0 + timedelta(minutes=3))
    assert evs_fill == []
    assert tp.entry_status == "FILLED"
    assert tp.entry_price == 19.50
    assert tp.best_option_ltp >= tp.entry_price

    # Case 2: Second pending LIMIT never fills within 5m -> cancelled cleanly
    ob_orders.append({
        "orderid": "E-2", "symbol": "INFY29DEC261600CE", "exchange": "NFO",
        "strategy": "tvlab_strong", "order_status": "open", "price": 30.0,
    })
    req_stale = OpenAlgoOrderRequest(
        symbol="INFY29DEC261600CE", exchange="NFO", action="BUY", quantity=400,
        pricetype="LIMIT", product="MIS", price=30.0, strategy="tvlab_strong",
        underlying="INFY", spot_stop=1580.0, option_stop=18.0, option_target=60.0,
    )
    mgr.register_order(req_stale, spot_entry=1600.0, opened_at=t0, lot_size=400, entry_orderid="E-2")
    evs_cancel = mgr.sync_and_evaluate(client, spot_prices={"SBIN": 802.0, "INFY": 1601.0}, now_ist=t0 + timedelta(minutes=6))
    can_ev = [e for e in evs_cancel if e.get("execution_status") == "ENTRY_CANCELLED"]
    assert len(can_ev) == 1
    assert can_ev[0]["reason"] == "ENTRY_TIMEOUT"
    assert cancelled == [{"apikey": "k", "orderid": "E-2", "strategy": "tvlab_strong"}]


def test_favorable_limit_fill_does_not_trigger_false_trailing_stop():
    t0 = datetime(2026, 12, 9, 10, 0, tzinfo=IST)
    ob_orders = [{
        "orderid": "E-1", "symbol": "SBIN29DEC26800CE", "exchange": "NFO",
        "strategy": "tvlab_weak", "order_status": "open", "price": 20.0,
    }]
    pos_book = []

    def poster(url, payload, timeout):
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/orderbook"):
            return {"status": "success", "data": {"orders": ob_orders}}
        if url.endswith("/positionbook"):
            return {"status": "success", "data": pos_book}
        raise AssertionError(url)

    client = OpenAlgoClient(OpenAlgoConfig(api_key="k"), poster=poster)
    mgr = PositionExitManager(ExitPolicyConfig(mode="dynamic", entry_timeout_min=0.0))
    req = OpenAlgoOrderRequest(
        symbol="SBIN29DEC26800CE", exchange="NFO", action="BUY", quantity=750,
        pricetype="LIMIT", product="MIS", price=20.0, strategy="tvlab_weak",
        underlying="SBIN", option_stop=8.0, option_target=40.0,
    )
    tp = mgr.register_order(req, spot_entry=800.0, opened_at=t0, lot_size=750, entry_orderid="E-1")
    assert tp is not None and tp.entry_status == "PENDING"

    # Deeply favorable fill at 12.00, then the option trades at 13.00.
    ob_orders[0].update({"order_status": "complete", "average_price": 12.0})
    pos_book.append({
        "symbol": "SBIN29DEC26800CE", "exchange": "NFO", "product": "MIS",
        "quantity": 750, "average_price": 12.0, "ltp": 13.0,
    })
    events = mgr.sync_and_evaluate(client, spot_prices={"SBIN": 800.0}, now_ist=t0 + timedelta(minutes=3))
    assert events == []
    assert tp.entry_price == 12.0
    assert tp.best_option_ltp == 13.0
    assert tp.active_option_stop is None or tp.active_option_stop <= 12.0


def test_register_order_uses_request_lot_size_for_partial_tp(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tvlab.execution.openalgo import order_from_option_candidate

    monkeypatch.setattr("tvlab.execution.exit_manager.resolve_lot_size", lambda *a, **k: None)
    cand = SimpleNamespace(
        symbol="SBIN", expiry="29-Dec-2026", strike=800.0, option_type="CE",
        lot_size=750, recommended_lots=2, option_ltp=40.0, opt_entry_limit=40.0,
        premium_stop=24.0, premium_target=80.0, underlying_stop=790.0, setup="ORB",
    )
    req = order_from_option_candidate(cand, strategy="tvlab", tier="WEAK")
    assert req.quantity == 1500
    assert req.lot_size == 750

    mgr = PositionExitManager(ExitPolicyConfig(mode="dynamic"), state_path=tmp_path / "p.json")
    tp = mgr.register_order(
        req, spot_entry=800.0, opened_at=datetime(2026, 12, 9, 10, 0, tzinfo=IST),
    )
    assert tp is not None
    assert tp.lot_size == 750
    assert tp.qty_remaining // tp.lot_size == 2


def test_broker_protective_sl_child_place_modify_cancel_and_native_fill():
    t0 = datetime(2026, 12, 9, 10, 0, tzinfo=IST)
    calls = []
    ob_orders = []
    ltp = {"val": 100.0}

    def poster(url, payload, timeout):
        calls.append((url.rsplit("/", 1)[-1], payload))
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/orderbook"):
            return {"status": "success", "data": {"orders": ob_orders}}
        if url.endswith("/positionbook"):
            return {
                "status": "success",
                "data": [{
                    "symbol": "SBIN29DEC26800CE", "exchange": "NFO", "product": "MIS",
                    "quantity": 750, "average_price": 100.0, "ltp": ltp["val"],
                }],
            }
        if url.endswith("/placeorder"):
            oid = f"SL-{len(calls)}"
            ob_orders.append({
                "orderid": oid, "symbol": payload["symbol"], "exchange": payload["exchange"],
                "strategy": payload["strategy"], "order_status": "trigger pending",
                "trigger_price": payload["trigger_price"],
            })
            return {"status": "success", "orderid": oid}
        if url.endswith("/modifyorder"):
            for o in ob_orders:
                if o["orderid"] == payload["orderid"]:
                    o["trigger_price"] = payload["trigger_price"]
            return {"status": "success", "orderid": payload["orderid"]}
        if url.endswith("/cancelorder"):
            for o in ob_orders:
                if o["orderid"] == payload["orderid"]:
                    o["order_status"] = "cancelled"
            return {"status": "success"}
        raise AssertionError(url)

    client = OpenAlgoClient(OpenAlgoConfig(api_key="k"), poster=poster)
    mgr = PositionExitManager(
        ExitPolicyConfig(
            mode="dynamic",
            protect_broker_sl=True,
            breakeven_at_gain_pct=0.35,
            trail_after_gain_pct=0.50,
            trail_drawdown_pct=0.20,
        )
    )
    req = OpenAlgoOrderRequest(
        symbol="SBIN29DEC26800CE", exchange="NFO", action="BUY", quantity=750,
        pricetype="MARKET", product="MIS", price=100.0, strategy="tvlab_weak",
        underlying="SBIN", spot_stop=790.0, option_stop=60.0, option_target=200.0,
    )
    tp = mgr.register_order(req, fill_price=100.0, spot_entry=800.0, opened_at=t0, lot_size=750)

    # Tick 1: places resting SELL SL-M at 60.0
    ev1 = mgr.sync_and_evaluate(client, spot_prices={"SBIN": 801.0}, now_ist=t0 + timedelta(minutes=1))
    assert ev1[0]["execution_status"] == "BROKER_SL_PLACED"
    assert tp.sl_orderid is not None and tp.sl_order_trigger == 60.0

    # Tick 2: option rallies to 140 -> modifies existing SL-M up to 102.0 (breakeven +2%)
    ltp["val"] = 140.0
    ev2 = mgr.sync_and_evaluate(client, spot_prices={"SBIN": 808.0}, now_ist=t0 + timedelta(minutes=10))
    assert any(e["execution_status"] == "BROKER_SL_MODIFIED" and e["active_stop"] == 102.0 for e in ev2)

    # Tick 3: spot stop breaks -> cancels resting SL-M FIRST, then sends SELL MARKET
    ltp["val"] = 115.0
    ev3 = mgr.sync_and_evaluate(client, spot_prices={"SBIN": 788.0}, now_ist=t0 + timedelta(minutes=15))
    assert ev3[0]["execution_status"] == "EXIT_EXECUTED"
    assert ev3[0]["reason"] == "STOP_SPOT"
    last_actions = [c[0] for c in calls if c[0] != "analyzer"][-2:]
    assert last_actions == ["cancelorder", "placeorder"]

    # Verify native broker SL-M execution reconciliation avoids duplicate SELL
    ob_orders.clear()
    tp2 = mgr.register_order(req, fill_price=100.0, spot_entry=800.0, opened_at=t0, lot_size=750)
    mgr.sync_and_evaluate(client, spot_prices={"SBIN": 801.0}, now_ist=t0 + timedelta(minutes=1))
    ob_orders[-1]["order_status"] = "complete"
    ob_orders[-1]["average_price"] = 59.5
    ob_orders[-1]["filled_quantity"] = 750
    ev_native = mgr.sync_and_evaluate(client, spot_prices={"SBIN": 801.0}, now_ist=t0 + timedelta(minutes=5))
    assert len(ev_native) == 1
    assert ev_native[0]["execution_status"] == "EXIT_FILLED_BY_BROKER_SL"
    assert len(mgr.positions) == 0


def test_watch_session_preserves_todays_mis_positions_across_restart(tmp_path):
    state_file = tmp_path / "open_positions.json"
    mgr_seed = PositionExitManager(ExitPolicyConfig(mode="dynamic"), state_path=state_file)
    # Yesterday stale MIS + Today live MIS
    mgr_seed.register_order(
        OpenAlgoOrderRequest(symbol="OLD29DEC26100CE", exchange="NFO", action="BUY", quantity=100, price=20.0, product="MIS", strategy="tvlab_weak"),
        opened_at=datetime(2026, 12, 8, 10, 0, tzinfo=IST),
    )
    mgr_seed.register_order(
        OpenAlgoOrderRequest(symbol="SBIN29DEC26800CE", exchange="NFO", action="BUY", quantity=750, price=50.0, product="MIS", strategy="tvlab_weak"),
        opened_at=datetime(2026, 12, 9, 10, 0, tzinfo=IST),
    )
    assert len(mgr_seed.positions) == 2

    class FakeNse:
        def trading_holidays(self):
            return []

    class StubSess(PaperWatchSession):
        def _batch_live_prices(self):
            return ({}, "stub")

        def _select_triggered_symbols(self, live_prices, d):
            return []

    sess = StubSess(
        load_config("indian_equities", style="intraday"),
        WatchConfig(
            product="MIS",
            use_batch_prefilter=False,
            include_sector_rs=False,
            exit_state_path=state_file,
        ),
        nse_source=FakeNse(),
        now_fn=lambda: datetime(2026, 12, 9, 10, 15, tzinfo=IST),
    )
    r = sess.run_once()
    assert r.state == "SCANNED"
    remaining_syms = {p.symbol for p in sess.exit_manager.positions.values()}
    assert remaining_syms == {"SBIN29DEC26800CE"}


def test_cli_help_shows_broker_sl_and_entry_timeout():
    res = CliRunner().invoke(cli, ["paper", "watch", "--help"])
    assert res.exit_code == 0
    assert "--protect-broker-sl" in res.output
    assert "--entry-timeout-min" in res.output


def test_double_sell_race_guard_and_limit_target_init():
    t0 = datetime(2026, 12, 9, 10, 0, tzinfo=IST)
    sell_market_calls = []
    ob_calls = {"n": 0}

    def poster(url, payload, timeout):
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/orderbook"):
            ob_calls["n"] += 1
            # First orderbook check says trigger pending; second check after cancel failure says complete!
            st = "trigger pending" if ob_calls["n"] <= 2 else "complete"
            return {
                "status": "success",
                "data": {
                    "orders": [
                        {
                            "orderid": "E-1", "symbol": "SBIN29DEC26800CE",
                            "order_status": "complete", "average_price": 40.0,
                        },
                        {
                            "orderid": "SL-99", "symbol": "SBIN29DEC26800CE",
                            "order_status": st, "average_price": 24.0, "filled_quantity": 750,
                        },
                    ]
                },
            }
        if url.endswith("/positionbook"):
            return {
                "status": "success",
                "data": [{
                    "symbol": "SBIN29DEC26800CE", "exchange": "NFO", "product": "MIS",
                    "quantity": 750, "average_price": 40.0, "ltp": 35.0,
                }],
            }
        if url.endswith("/cancelorder"):
            raise RuntimeError("order already filled")
        if url.endswith("/placeorder"):
            sell_market_calls.append(payload)
            return {"status": "success", "orderid": "MKT-ERR"}
        raise AssertionError(url)

    client = OpenAlgoClient(OpenAlgoConfig(api_key="k"), poster=poster)
    mgr = PositionExitManager(ExitPolicyConfig(mode="dynamic", default_sl_pct=0.40, default_tp_mult=2.0))
    # Request has NO option_stop or option_target initially; fills via orderbook at 40.0
    req = OpenAlgoOrderRequest(
        symbol="SBIN29DEC26800CE", exchange="NFO", action="BUY", quantity=750,
        pricetype="LIMIT", product="MIS", price=0.0, strategy="tvlab_weak",
        underlying="SBIN", spot_stop=790.0,
    )
    tp = mgr.register_order(req, opened_at=t0, lot_size=750, entry_orderid="E-1")
    mgr.sync_and_evaluate(client, spot_prices={"SBIN": 800.0}, now_ist=t0 + timedelta(minutes=1))
    assert tp.entry_price == 40.0
    assert tp.initial_option_stop == 24.0
    assert tp.option_target == 80.0

    # Attach resting SL-M id and trigger SPOT_STOP where cancel_order raises because SL-M just filled
    tp.sl_orderid = "SL-99"
    tp.sl_order_trigger = 24.0
    evs = mgr.sync_and_evaluate(client, spot_prices={"SBIN": 788.0}, now_ist=t0 + timedelta(minutes=5))
    assert sell_market_calls == []
    assert evs[0]["execution_status"] == "EXIT_FILLED_BY_BROKER_SL"
    assert len(mgr.positions) == 0


def test_watch_batch_prices_includes_tracked_delivery_underlyings():
    seen_spark = []

    class StubSpark:
        def fetch_spark(self, symbols, interval="1m", range_str="1d", chunk_size=20):
            seen_spark.append(list(symbols))
            return {s: {"ltp": 115.0} for s in symbols}

    class FakeNse:
        def trading_holidays(self):
            return []

    sess = PaperWatchSession(
        load_config("indian_equities", style="intraday"),
        WatchConfig(use_batch_prefilter=True, include_sector_rs=False),
        symbols=["SBIN"],
        nse_source=FakeNse(),
        spark_source=StubSpark(),
        now_fn=lambda: datetime(2026, 12, 9, 10, 0, tzinfo=IST),
    )
    sess.exit_manager.register_order(
        OpenAlgoOrderRequest(
            symbol="CUPID", exchange="NSE", action="BUY", quantity=20,
            price=110.0, product="CNC", strategy="tvlab_delivery", underlying="CUPID",
        ),
        opened_at=datetime(2026, 12, 9, 9, 35, tzinfo=IST),
    )
    sess._reset_for_day(datetime(2026, 12, 9, 10, 0, tzinfo=IST).date())
    prices, src = sess._batch_live_prices()
    assert src == "yahoo_spark"
    assert "CUPID" in seen_spark[0] and "SBIN" in seen_spark[0]
    assert prices["CUPID"] == 115.0


def test_close_all_uses_exit_state_scan_trade_logs_and_live_tradebook_archive(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from tvlab import cli as cli_mod
    from tvlab.execution.report import archive_live_trades, build_scanner_report

    # 1. close-all with exit-state cancels resting SL-M + closes tagged arm + resets state file
    state_file = tmp_path / "open_pos.json"
    mgr = PositionExitManager(ExitPolicyConfig(mode="dynamic"), state_path=state_file)
    tp = mgr.register_order(
        OpenAlgoOrderRequest(
            symbol="SBIN29DEC26800CE", exchange="NFO", action="BUY", quantity=750,
            price=40.0, product="MIS", strategy="tvlab_weak__dynamic", underlying="SBIN",
        ),
        opened_at=datetime(2026, 12, 9, 10, 0, tzinfo=IST),
    )
    tp.sl_orderid = "SL-77"
    tp.sl_order_trigger = 24.0
    mgr._save_state()

    calls = []

    def poster(url, payload, timeout):
        calls.append((url.rsplit("/", 1)[-1], payload))
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/positionbook"):
            return {
                "status": "success",
                "data": [{"symbol": "SBIN29DEC26800CE", "exchange": "NFO", "product": "MIS", "quantity": 750, "ltp": 45.0}],
            }
        return {"status": "success", "orderid": "CLS-1"}

    monkeypatch.setattr(cli_mod, "_openalgo_client", lambda *a, **k: OpenAlgoClient(OpenAlgoConfig(api_key="k"), poster=poster))
    runner = CliRunner()
    res_close = runner.invoke(cli, ["paper", "close-all", "--single", "--exit-state", str(state_file)])
    assert res_close.exit_code == 0, res_close.output
    assert any(c[0] == "cancelorder" and c[1]["orderid"] == "SL-77" for c in calls)
    assert any(c[0] == "placeorder" and c[1]["strategy"] == "tvlab_weak__dynamic" for c in calls)
    assert json.loads(state_file.read_text(encoding="utf-8")) == []

    # 2. paper scan-trade --log appends candidates per tier
    import tvlab.screener.options_scan as opt_scan
    log_path = tmp_path / "scan_log.jsonl"
    cand = SimpleNamespace(
        symbol="SBIN", direction="CE", approved=True, expiry="29-Dec-2026", strike=800.0,
        opt_entry_limit=22.0, option_ltp=22.0, lot_size=750,
        premium_stop=13.2, premium_target=44.0, underlying_stop=790.0, setup="ORB", spot=805.0,
        as_of_ist="10:30", vetoes=[],
    )
    monkeypatch.setattr(cli_mod, "_chain_client", lambda: object())
    monkeypatch.setattr(opt_scan, "scan_live_options", lambda *a, **k: ([cand], {}))
    res_st = runner.invoke(cli, ["paper", "scan-trade", "--tier", "weak", "--log", str(log_path), "--json"])
    assert res_st.exit_code == 0, res_st.output
    assert log_path.exists()
    assert json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])["tier"] == "WEAK"

    # 3. Live tradebook archival + scorecard (--source live)
    live_path = tmp_path / "live_trades.jsonl"

    class StubLiveClient:
        def tradebook(self):
            return [
                {
                    "tradeid": "LT-1", "orderid": "LO-1", "symbol": "SBIN29DEC26800CE",
                    "exchange": "NFO", "action": "BUY", "quantity": 100, "average_price": 40.0,
                    "product": "MIS", "strategy": "tvlab_weak__dynamic",
                    "timestamp": "2026-12-09 10:00:00", "total_charges": 25.0,
                },
                {
                    "tradeid": "LT-2", "orderid": "LO-2", "symbol": "SBIN29DEC26800CE",
                    "exchange": "NFO", "action": "SELL", "quantity": 100, "average_price": 65.0,
                    "product": "MIS", "strategy": "tvlab_weak__dynamic",
                    "timestamp": "2026-12-09 11:30:00", "total_charges": 25.0,
                },
            ]

    assert archive_live_trades(StubLiveClient(), archive_path=live_path) == 2
    assert archive_live_trades(StubLiveClient(), archive_path=live_path) == 0  # deduped!

    card_live = build_scanner_report(
        db_path=tmp_path / "missing_sandbox.db",
        live_trades_path=live_path,
        source="live",
    )
    assert card_live.totals["source"] == "live"
    assert card_live.totals["net_pnl"] == 2450.0
    assert card_live.best_exit_mode == "DYNAMIC"

    res_rep = runner.invoke(
        cli, ["paper", "report", "--db", str(tmp_path / "missing_sandbox.db"),
              "--live-trades", str(live_path), "--source", "live", "--no-scan-log"]
    )
    assert res_rep.exit_code == 0, res_rep.output
    assert "Source: live" in res_rep.output
    assert "DYNAMIC" in res_rep.output


def test_watch_eod_sweeps_untracked_and_other_ab_arms_without_other_bot_noise():
    placed = []

    def poster(url, payload, timeout):
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/positionbook"):
            return {
                "status": "success",
                "data": [
                    {"symbol": "SBIN29DEC26800CE", "exchange": "NFO", "product": "MIS", "quantity": 1500},
                    {"symbol": "INFY29DEC261600CE", "exchange": "NFO", "product": "MIS", "quantity": 400},
                    {"symbol": "TCS29DEC264000CE", "exchange": "NFO", "product": "MIS", "quantity": 150},
                ],
            }
        if url.endswith("/tradebook"):
            return {
                "status": "success",
                "data": [
                    # Sibling A/B arms sharing SBIN29DEC26800CE (750 tracked dynamic + 750 untracked static)
                    {"strategy": "tvlab_weak__dynamic", "symbol": "SBIN29DEC26800CE", "exchange": "NFO",
                     "product": "MIS", "action": "BUY", "quantity": 750},
                    {"strategy": "tvlab_weak__static", "symbol": "SBIN29DEC26800CE", "exchange": "NFO",
                     "product": "MIS", "action": "BUY", "quantity": 750},
                    # Untracked tvlab_strong position on INFY
                    {"strategy": "tvlab_strong", "symbol": "INFY29DEC261600CE", "exchange": "NFO",
                     "product": "MIS", "action": "BUY", "quantity": 400},
                    # Unrelated bot strategy on TCS (must NOT be exited and must NOT flag unattributed)
                    {"strategy": "other_bot", "symbol": "TCS29DEC264000CE", "exchange": "NFO",
                     "product": "MIS", "action": "BUY", "quantity": 150},
                ],
            }
        if url.endswith("/placeorder"):
            placed.append(payload)
            return {"status": "success", "orderid": f"EOD-{len(placed)}"}
        if url.endswith("/closeposition"):
            raise AssertionError("global closeposition must not run when force_global_squareoff=False")
        raise AssertionError(url)

    class FakeNse:
        def trading_holidays(self):
            return []

    client = OpenAlgoClient(OpenAlgoConfig(api_key="k", strategy="tvlab"), poster=poster)
    sess = PaperWatchSession(
        load_config("indian_equities", "intraday"),
        WatchConfig(auto_execute=True, product="MIS", include_sector_rs=False),
        client=client,
        symbols=[],
        nse_source=FakeNse(),
        now_fn=lambda: datetime(2026, 12, 9, 15, 16, tzinfo=IST),
    )
    # Only tvlab_weak__dynamic is tracked in exit_manager
    sess.exit_manager.register_order(
        OpenAlgoOrderRequest(
            symbol="SBIN29DEC26800CE", exchange="NFO", action="BUY", quantity=750,
            price=40.0, product="MIS", strategy="tvlab_weak__dynamic", underlying="SBIN",
        ),
        opened_at=datetime(2026, 12, 9, 10, 0, tzinfo=IST),
    )

    res = sess.run_once()
    assert res.state == "EOD_CLOSED"
    assert res.errors == {}
    closed_pairs = sorted((p["strategy"], p["symbol"], p["quantity"]) for p in placed)
    assert closed_pairs == [
        ("tvlab_strong", "INFY29DEC261600CE", 400),
        ("tvlab_weak__dynamic", "SBIN29DEC26800CE", 750),
        ("tvlab_weak__static", "SBIN29DEC26800CE", 750),
    ]


def test_strategy_open_positions_unattributed_excludes_other_strategies_and_supports_historical_nrml():
    placed = []

    def poster(url, payload, timeout):
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/positionbook"):
            return {
                "status": "success",
                "data": [
                    {"symbol": "TRENT29DEC265000CE", "exchange": "NFO", "product": "NRML", "quantity": 100},
                    {"symbol": "RELIANCE", "exchange": "NSE", "product": "CNC", "quantity": 50},
                ],
            }
        if url.endswith("/tradebook"):
            # Today has no fills for TRENT (opened yesterday), only RELIANCE bought by external_algo
            return {
                "status": "success",
                "data": [
                    {"strategy": "external_algo", "symbol": "RELIANCE", "exchange": "NSE",
                     "product": "CNC", "action": "BUY", "quantity": 50},
                ],
            }
        if url.endswith("/placeorder"):
            placed.append(payload)
            return {"status": "success", "orderid": "NRML-1"}
        raise AssertionError(url)

    hist = [
        {"strategy": "tvlab_swing_opt", "symbol": "TRENT29DEC265000CE", "exchange": "NFO",
         "product": "NRML", "action": "BUY", "quantity": 100},
    ]
    client = OpenAlgoClient(OpenAlgoConfig(api_key="k", strategy="tvlab"), poster=poster)
    out = client.close_strategy_positions(strategy_prefix="tvlab", historical_trades=hist)
    assert out["truly_unattributed"] == 0
    assert out["other_strategies"] == 50
    assert [(p["strategy"], p["symbol"], p["quantity"]) for p in out["executed"]] == [
        ("tvlab_swing_opt", "TRENT29DEC265000CE", 100),
    ]
    assert placed[0]["strategy"] == "tvlab_swing_opt"


