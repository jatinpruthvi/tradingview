"""End-to-end tests for concurrent A/B exit-mode fanout (dynamic | static | off)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from click.testing import CliRunner

from tvlab import cli as cli_mod
from tvlab.cli import cli
from tvlab.config import load_config
from tvlab.execution.exit_manager import parse_exit_modes
from tvlab.execution.openalgo import (
    OpenAlgoClient,
    OpenAlgoConfig,
    execute_paper_orders,
    order_from_option_candidate,
    resolve_strategy_name,
)
from tvlab.execution.report import (
    build_scanner_report,
    strategy_to_exit_mode,
    strategy_to_tier,
)
from tvlab.execution.watch import PaperWatchSession, WatchConfig

IST = ZoneInfo("Asia/Kolkata")


def test_parse_exit_modes_and_strategy_tagging():
    assert parse_exit_modes("ab") == ("dynamic", "static", "off")
    assert parse_exit_modes("all") == ("dynamic", "static", "off")
    assert parse_exit_modes("dynamic,static") == ("dynamic", "static")
    assert parse_exit_modes("static") == ("static",)
    with pytest.raises(ValueError):
        parse_exit_modes("bogus")

    assert resolve_strategy_name("tvlab", "WEAK", "dynamic") == "tvlab_weak__dynamic"
    assert resolve_strategy_name("tvlab", "HIGH", "static") == "tvlab_high__static"
    assert resolve_strategy_name("tvlab", "STRONG", "off") == "tvlab_strong__off"

    assert strategy_to_tier("tvlab_weak__dynamic") == "WEAK"
    assert strategy_to_exit_mode("tvlab_weak__dynamic") == "DYNAMIC"
    assert strategy_to_exit_mode("tvlab_weak__static") == "STATIC"
    assert strategy_to_exit_mode("tvlab_weak__off") == "OFF"
    assert strategy_to_exit_mode("tvlab_weak") == "DEFAULT"


def test_execute_paper_orders_ab_dedupes_per_strategy():
    ob_orders = []
    cand = SimpleNamespace(
        symbol="SBIN", direction="CE", approved=True, expiry="29-Dec-2026", strike=800.0,
        opt_entry_limit=50.0, option_ltp=50.0, lot_size=750,
        premium_stop=30.0, premium_target=100.0, underlying_stop=790.0, setup="ORB", spot=805.0,
    )
    orders = [
        order_from_option_candidate(cand, strategy="tvlab", tier="WEAK", exit_mode=em)
        for em in ("dynamic", "static", "off")
    ]

    def poster(url, payload, timeout):
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/orderbook"):
            return {"status": "success", "data": {"orders": ob_orders}}
        if url.endswith("/positionbook"):
            return {"status": "success", "data": []}
        if url.endswith("/placeorder"):
            ob_orders.append({
                "symbol": payload["symbol"],
                "exchange": payload["exchange"],
                "strategy": payload["strategy"],
                "order_status": "complete",
            })
            return {"status": "success", "orderid": f"AB-{len(ob_orders)}"}
        raise AssertionError(url)

    client = OpenAlgoClient(OpenAlgoConfig(api_key="k"), poster=poster)
    r1 = execute_paper_orders(client, orders, dry_run=False, skip_duplicates=True)
    assert [x["execution_status"] for x in r1] == [
        "SUBMITTED_ANALYZER",
        "SUBMITTED_ANALYZER",
        "SUBMITTED_ANALYZER",
    ]
    assert [x["strategy"] for x in r1] == [
        "tvlab_weak__dynamic",
        "tvlab_weak__static",
        "tvlab_weak__off",
    ]

    # Repeat pass skips all 3 cleanly per (symbol, exchange, strategy)
    r2 = execute_paper_orders(client, orders, dry_run=False, skip_duplicates=True)
    assert [x["execution_status"] for x in r2] == [
        "SKIPPED_DUPLICATE",
        "SKIPPED_DUPLICATE",
        "SKIPPED_DUPLICATE",
    ]


def test_watch_session_ab_runs_three_independent_exits_on_same_contract():
    placed = []
    net_qty = {"qty": 0}
    ltp_state = {"opt": 100.0, "spot": 805.0}

    def poster(url, payload, timeout):
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/orderbook"):
            return {"status": "success", "data": {"orders": placed}}
        if url.endswith("/positionbook"):
            if net_qty["qty"] <= 0:
                return {"status": "success", "data": []}
            return {
                "status": "success",
                "data": [{
                    "symbol": "SBIN29DEC26800CE",
                    "exchange": "NFO",
                    "product": "MIS",
                    "quantity": net_qty["qty"],
                    "average_price": 100.0,
                    "ltp": ltp_state["opt"],
                }],
            }
        if url.endswith("/placeorder"):
            placed.append({**payload, "order_status": "complete"})
            if payload["action"] == "BUY":
                net_qty["qty"] += int(payload["quantity"])
            else:
                net_qty["qty"] -= int(payload["quantity"])
            return {"status": "success", "orderid": f"OID-{len(placed)}"}
        if url.endswith("/closeposition"):
            raise AssertionError("Tagged close_all_eod should prevent generic closeposition")
        raise AssertionError(url)

    class FakeNse:
        def trading_holidays(self):
            return []

    clock = {"now": datetime(2026, 12, 9, 10, 0, tzinfo=IST)}
    cfg = load_config("indian_equities", style="intraday")

    class StubSess(PaperWatchSession):
        def _batch_live_prices(self):
            return ({"SBIN": ltp_state["spot"]}, "stub")

        def _select_triggered_symbols(self, live_prices, d):
            return ["SBIN"]

    import tvlab.execution.watch as watch_mod
    orig_scan = watch_mod.scan_live_options
    try:
        cand = SimpleNamespace(
            symbol="SBIN", direction="CE", approved=True, expiry="29-Dec-2026", strike=800.0,
            opt_entry_limit=100.0, option_ltp=100.0, lot_size=750,
            premium_stop=60.0, premium_target=200.0, underlying_stop=790.0,
            setup="ORB", spot=805.0, as_of_ist="10:00",
        )
        watch_mod.scan_live_options = lambda *a, **k: ([cand], {})
        client = OpenAlgoClient(OpenAlgoConfig(api_key="k", strategy="tvlab"), poster=poster)
        sess = StubSess(
            cfg,
            WatchConfig(
                tier="weak",
                auto_execute=True,
                use_batch_prefilter=False,
                include_sector_rs=False,
                exit_mode="ab",
            ),
            client=client,
            symbols=["SBIN"],
            nse_source=FakeNse(),
            now_fn=lambda: clock["now"],
        )

        # Cycle 1: submits 3 BUY orders (750 each -> 2250 total open)
        r1 = sess.run_once()
        assert r1.state == "SCANNED"
        assert net_qty["qty"] == 2250
        assert [o["strategy"] for o in r1.orders] == [
            "tvlab_weak__dynamic",
            "tvlab_weak__static",
            "tvlab_weak__off",
        ]

        # Stop returning new entries cleanly on subsequent ticks
        watch_mod.scan_live_options = lambda *a, **k: ([], {})

        # Cycle 2: option hits 170 (+70%) -> dynamic trails to 136; static stays waiting (target=200); off ignores
        ltp_state["opt"] = 170.0
        clock["now"] = datetime(2026, 12, 9, 11, 0, tzinfo=IST)
        r2 = sess.run_once()
        assert net_qty["qty"] == 2250
        assert len([o for o in r2.orders if o.get("execution_status") == "SL_UPDATED"]) == 1

        # Cycle 3: pulls back to 132 -> ONLY tvlab_weak__dynamic exits 750; net_qty drops to 1500!
        ltp_state["opt"] = 132.0
        clock["now"] = datetime(2026, 12, 9, 11, 30, tzinfo=IST)
        r3 = sess.run_once()
        exits3 = [o for o in r3.orders if o.get("execution_status") == "EXIT_EXECUTED"]
        assert len(exits3) == 1
        assert exits3[0]["strategy"] == "tvlab_weak__dynamic"
        assert exits3[0]["reason"] == "STOP_TRAILING"
        assert exits3[0]["quantity"] == 750
        assert net_qty["qty"] == 1500

        # Cycle 4: surges to 205 -> ONLY tvlab_weak__static exits 750 via TARGET_HIT; tvlab_weak__off stays open (750)!
        ltp_state["opt"] = 205.0
        clock["now"] = datetime(2026, 12, 9, 13, 30, tzinfo=IST)
        r4 = sess.run_once()
        exits4 = [o for o in r4.orders if o.get("execution_status") == "EXIT_EXECUTED"]
        assert len(exits4) == 1
        assert exits4[0]["strategy"] == "tvlab_weak__static"
        assert exits4[0]["reason"] == "TARGET_HIT"
        assert net_qty["qty"] == 750

        # Cycle 5: 15:16 IST -> EOD tagged squareoff closes tvlab_weak__off with its exact strategy tag!
        ltp_state["opt"] = 90.0
        clock["now"] = datetime(2026, 12, 9, 15, 16, tzinfo=IST)
        r5 = sess.run_once()
        assert r5.state == "EOD_CLOSED"
        assert len(r5.orders) == 1
        assert r5.orders[0]["strategy"] == "tvlab_weak__off"
        assert r5.orders[0]["execution_status"] == "EOD_EXIT_EXECUTED"
        assert net_qty["qty"] == 0
    finally:
        watch_mod.scan_live_options = orig_scan


def test_ab_report_comparison_and_scan_trade_ab_cli(tmp_path, monkeypatch):
    db_path = tmp_path / "sandbox.db"
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute(
        "CREATE TABLE sandbox_orders (id INTEGER PRIMARY KEY AUTOINCREMENT, strategy TEXT, symbol TEXT, exchange TEXT, action TEXT, quantity INTEGER, price REAL, product TEXT, order_status TEXT, order_timestamp TEXT)"
    )
    cur.execute(
        "CREATE TABLE sandbox_trades (id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, exchange TEXT, action TEXT, quantity INTEGER, price REAL, product TEXT, strategy TEXT, trade_timestamp TEXT, total_charges REAL)"
    )
    cur.execute(
        "CREATE TABLE sandbox_positions (id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, exchange TEXT, product TEXT, quantity INTEGER, average_price REAL, ltp REAL, pnl REAL, accumulated_realized_pnl REAL)"
    )
    rows = [
        # dynamic: +6000 net
        ("tvlab_weak__dynamic", "BUY", 100.0, "2026-12-09 10:00:00"),
        ("tvlab_weak__dynamic", "SELL", 162.0, "2026-12-09 11:30:00"),
        # static: +2500 net
        ("tvlab_weak__static", "BUY", 100.0, "2026-12-09 10:00:00"),
        ("tvlab_weak__static", "SELL", 127.0, "2026-12-09 13:30:00"),
        # off (held to EOD): -1200 net
        ("tvlab_weak__off", "BUY", 100.0, "2026-12-09 10:00:00"),
        ("tvlab_weak__off", "SELL", 90.0, "2026-12-09 15:15:00"),
    ]
    for strat, act, px, ts in rows:
        cur.execute(
            "INSERT INTO sandbox_orders (strategy, symbol, exchange, action, quantity, price, product, order_status, order_timestamp) VALUES (?, 'SBIN29DEC26800CE', 'NFO', ?, 100, ?, 'MIS', 'complete', ?)",
            (strat, act, px, ts),
        )
        cur.execute(
            "INSERT INTO sandbox_trades (symbol, exchange, action, quantity, price, product, strategy, trade_timestamp, total_charges) VALUES ('SBIN29DEC26800CE', 'NFO', ?, 100, ?, 'MIS', ?, ?, 100.0)",
            (act, px, strat, ts),
        )
    conn.commit()
    conn.close()

    card = build_scanner_report(db_path=db_path)
    assert card.best_exit_mode == "DYNAMIC"
    by_em = {r["exit_mode"]: r for r in card.exit_mode_summary}
    assert by_em["DYNAMIC"]["net_pnl"] == 6000.0
    assert by_em["STATIC"]["net_pnl"] == 2500.0
    assert by_em["OFF"]["net_pnl"] == -1200.0

    runner = CliRunner()
    res_rep = runner.invoke(cli, ["paper", "report", "--db", str(db_path), "--no-scan-log"])
    assert res_rep.exit_code == 0, res_rep.output
    assert "Best Exit Mode (A/B): DYNAMIC" in res_rep.output
    assert "A/B Exit Mode Comparison" in res_rep.output

    # scan-trade --tier weak --exit-mode ab dry-run fans out 1 suggestion into 3 orders
    monkeypatch.setattr(cli_mod, "_chain_client", lambda: object())
    import tvlab.screener.options_scan as opt_scan
    cand = SimpleNamespace(
        symbol="SBIN", direction="CE", approved=True, expiry="29-Dec-2026", strike=800.0,
        opt_entry_limit=22.0, option_ltp=22.0, lot_size=750,
        premium_stop=13.2, premium_target=44.0, underlying_stop=790.0, setup="ORB", spot=805.0,
    )
    monkeypatch.setattr(opt_scan, "scan_live_options", lambda *a, **k: ([cand], {}))

    res_st = runner.invoke(
        cli, ["paper", "scan-trade", "--tier", "weak", "--exit-mode", "ab", "--max-orders", "1", "--no-log", "--json"]
    )
    assert res_st.exit_code == 0, res_st.output
    payload = json.loads(res_st.output)
    assert [o["strategy"] for o in payload["orders"]] == [
        "tvlab_weak__dynamic",
        "tvlab_weak__static",
        "tvlab_weak__off",
    ]
