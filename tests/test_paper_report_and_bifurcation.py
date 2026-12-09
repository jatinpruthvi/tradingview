"""Tests for multi-scanner strategy tagging, single-pass global bifurcation, and OpenAlgo report."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from click.testing import CliRunner

from tvlab import cli as cli_mod
from tvlab.cli import cli
from tvlab.config import load_config
from tvlab.execution.openalgo import (
    OpenAlgoClient,
    OpenAlgoConfig,
    order_from_delivery_candidate,
    order_from_option_candidate,
    resolve_strategy_name,
)
from tvlab.execution.report import (
    build_scanner_report,
    match_fifo_round_trips,
    strategy_to_tier,
)
from tvlab.execution.watch import PaperWatchSession, WatchConfig
from tvlab.screener.global_scan import (
    GlobalScanReport,
    SwingOptionOverlay,
    _SharedBarStore,
    _SharedNseSource,
    run_global_scan,
)
from tvlab.screener.scan_log import (
    RECORD_COLUMNS,
    append_scan_log,
    load_scan_log,
    record_from_candidate,
)

IST = ZoneInfo("Asia/Kolkata")


def _create_sandbox_db(db_path, *, trades, orders, positions=()):
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE sandbox_orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            orderid TEXT,
            user_id TEXT,
            strategy TEXT,
            symbol TEXT,
            exchange TEXT,
            action TEXT,
            quantity INTEGER,
            price REAL,
            trigger_price REAL,
            price_type TEXT,
            product TEXT,
            order_status TEXT,
            average_price REAL,
            filled_quantity INTEGER,
            pending_quantity INTEGER,
            rejection_reason TEXT,
            order_timestamp TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE sandbox_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tradeid TEXT,
            orderid TEXT,
            user_id TEXT,
            symbol TEXT,
            exchange TEXT,
            action TEXT,
            quantity INTEGER,
            price REAL,
            product TEXT,
            strategy TEXT,
            trade_timestamp TEXT,
            brokerage REAL DEFAULT 0,
            stt REAL DEFAULT 0,
            exchange_charges REAL DEFAULT 0,
            sebi_charges REAL DEFAULT 0,
            stamp_duty REAL DEFAULT 0,
            gst REAL DEFAULT 0,
            total_charges REAL DEFAULT 0
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE sandbox_positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            symbol TEXT,
            exchange TEXT,
            product TEXT,
            quantity INTEGER,
            average_price REAL,
            ltp REAL,
            pnl REAL,
            accumulated_realized_pnl REAL,
            today_realized_pnl REAL,
            updated_at TEXT
        )
        """
    )
    for idx, o in enumerate(orders, 1):
        cur.execute(
            """
            INSERT INTO sandbox_orders
            (orderid, user_id, strategy, symbol, exchange, action, quantity, price, price_type, product, order_status, order_timestamp)
            VALUES (?, 'u1', ?, ?, ?, ?, ?, ?, 'LIMIT', ?, ?, ?)
            """,
            (
                o.get("orderid", f"OID{idx}"),
                o["strategy"],
                o["symbol"],
                o.get("exchange", "NFO"),
                o["action"],
                o["quantity"],
                o["price"],
                o.get("product", "MIS"),
                o.get("order_status", "complete"),
                o["ts"],
            ),
        )
    for idx, t in enumerate(trades, 1):
        cur.execute(
            """
            INSERT INTO sandbox_trades
            (tradeid, orderid, user_id, symbol, exchange, action, quantity, price, product, strategy, trade_timestamp, total_charges)
            VALUES (?, ?, 'u1', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"TID{idx}",
                f"OID{idx}",
                t["symbol"],
                t.get("exchange", "NFO"),
                t["action"],
                t["quantity"],
                t["price"],
                t.get("product", "MIS"),
                t["strategy"],
                t["ts"],
                t.get("charges", 0.0),
            ),
        )
    for p in positions:
        cur.execute(
            """
            INSERT INTO sandbox_positions
            (user_id, symbol, exchange, product, quantity, average_price, ltp, pnl, accumulated_realized_pnl, today_realized_pnl, updated_at)
            VALUES ('u1', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                p["symbol"],
                p.get("exchange", "NFO"),
                p.get("product", "MIS"),
                p["quantity"],
                p["average_price"],
                p["ltp"],
                p["pnl"],
                p.get("realized", 0.0),
                p.get("realized", 0.0),
                "2026-12-09 11:00:00",
            ),
        )
    conn.commit()
    conn.close()


def test_resolve_strategy_name_and_tier_mapping():
    assert resolve_strategy_name("tvlab", "STRONG") == "tvlab_strong"
    assert resolve_strategy_name("tvlab", "WEAK") == "tvlab_weak"
    assert resolve_strategy_name("tvlab", "HIGH") == "tvlab_high"
    assert resolve_strategy_name("tvlab", "DELIVERY") == "tvlab_delivery"
    assert resolve_strategy_name("tvlab", "swing_options") == "tvlab_swing_opt"
    assert resolve_strategy_name("tvlab_weak", "WEAK") == "tvlab_weak"

    assert strategy_to_tier("tvlab_strong") == "STRONG"
    assert strategy_to_tier("tvlab_weak") == "WEAK"
    assert strategy_to_tier("tvlab_high") == "HIGH"
    assert strategy_to_tier("tvlab_delivery") == "DELIVERY"
    assert strategy_to_tier("tvlab_swing_opt") == "SWING_OPT"
    assert strategy_to_tier("tvlab") == "LEGACY"


def test_swing_option_overlay_order_tagging_and_default_sl_tgt():
    ov = SwingOptionOverlay(
        symbol="SBIN",
        setup="DONCHIAN_20",
        spot=800.0,
        fo_eligible=True,
        expiry="29-Dec-2026",
        strike=800.0,
        dte=20,
        option_ltp=25.0,
        lot_size=750,
    )
    req = order_from_option_candidate(ov, strategy="tvlab", product="NRML", tier="SWING_OPT")
    assert req.strategy == "tvlab_swing_opt"
    assert req.symbol == "SBIN29DEC26800CE"
    assert req.quantity == 750
    assert req.option_stop == 15.0   # 0.60 * 25.0
    assert req.option_target == 50.0 # 2.00 * 25.0

    dc = SimpleNamespace(
        symbol="CUPID",
        recommended_shares=20,
        entry_max_open=105.0,
        stop_price=95.0,
        target_price=130.0,
    )
    dreq = order_from_delivery_candidate(dc, strategy="tvlab")
    assert dreq.strategy == "tvlab_delivery"
    assert dreq.exchange == "NSE"
    assert dreq.product == "CNC"


def test_shared_bar_store_and_nse_source_deduplication():
    idx = pd.date_range("2026-11-01", periods=30, freq="D", tz=IST)
    base_df = pd.DataFrame(
        {"open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 1000},
        index=idx,
    )

    bar_calls = []

    class InnerStore:
        def ohlcv(self, symbol, timeframe="1d", *, start=None, end=None, limit=None, use_cache=True):
            bar_calls.append((symbol, timeframe, start, end, limit))
            return base_df

    shared = _SharedBarStore(InnerStore())
    df1 = shared.ohlcv("SBIN", "1d", use_cache=False)
    df2 = shared.ohlcv("SBIN", "1d", use_cache=True)
    # Full series (with optional .NS suffix normalization) can also satisfy windowed sub-slice!
    df3 = shared.ohlcv("SBIN.NS", "1d", start=idx[5], end=idx[20], use_cache=False)
    assert len(bar_calls) == 1
    assert len(df1) == 30 and len(df2) == 30
    assert len(df3) == 16

    nse_calls = []

    class InnerNse:
        def market_watch(self, key):
            nse_calls.append(("mw", key))
            return [{"symbol": "SBIN"}]

        def indices(self):
            nse_calls.append(("idx",))
            return [{"index": "NIFTY 50"}]

        def trading_holidays(self):
            nse_calls.append(("hol",))
            return [date(2026, 12, 25)]

    snse = _SharedNseSource(InnerNse())
    assert snse.market_watch("SECURITIES IN F&O") == snse.market_watch("SECURITIES IN F&O")
    assert snse.indices() == snse.indices()
    assert snse.trading_holidays() == snse.trading_holidays()
    assert len(nse_calls) == 3


def test_scan_log_tier_column_and_high_candidate(tmp_path):
    log_path = tmp_path / "scan_log.jsonl"
    high_cand = SimpleNamespace(
        symbol="SBIN",
        direction="CE",
        trigger="PDH_BREAKOUT",
        approved=True,
        spot=820.0,
        spot_stop=805.0,
        expiry="29-Dec-2026",
        strike=820.0,
        option_type="CE",
        dte=20,
        option_ltp=24.0,
        opt_entry_limit=23.95,
        prem_stop=14.4,
        prem_target1=36.0,
        prem_target2=45.6,
        iv_rv_ratio=0.85,
        wall_flow="CALL_SHORT_COVERING",
        vetoes=[],
        as_of_ist="10:30",
    )
    rec_high = record_from_candidate(high_cand, session="intraday", tier="HIGH")
    assert set(rec_high.keys()) == set(RECORD_COLUMNS)
    assert rec_high["tier"] == "HIGH"
    assert rec_high["setup"] == "PDH_BREAKOUT"
    assert rec_high["underlying_stop"] == 805.0
    assert rec_high["premium_stop"] == 14.4
    assert rec_high["premium_target"] == 45.6

    # Same symbol/setup/as_of logged under STRONG and WEAK -> 2 distinct rows; duplicate STRONG -> 0
    cand_opt = SimpleNamespace(
        symbol="SBIN", direction="CE", setup="ORB", approved=True, weak_approved=True,
        spot=820.0, as_of_ist="10:30", vetoes=[],
    )
    assert append_scan_log(log_path, [cand_opt], tier="STRONG") == 1
    assert append_scan_log(log_path, [cand_opt], tier="STRONG") == 0
    assert append_scan_log(log_path, [cand_opt], tier="WEAK") == 1
    assert append_scan_log(log_path, [high_cand], tier="HIGH") == 1

    df = load_scan_log(log_path)
    assert len(df) == 3
    assert set(df["tier"].tolist()) == {"STRONG", "WEAK", "HIGH"}


def test_build_scanner_report_fifo_drawdown_and_cli(tmp_path):
    db_path = tmp_path / "sandbox.db"
    log_path = tmp_path / "scan_log.jsonl"
    now = datetime(2026, 12, 9, 15, 20, tzinfo=IST)

    orders = [
        # STRONG: 1 winning round trip (+3000 gross, 100 charges)
        {"strategy": "tvlab_strong", "symbol": "SBIN29DEC26800CE", "action": "BUY", "quantity": 100, "price": 20.0, "ts": "2026-12-08 09:45:00"},
        {"strategy": "tvlab_strong", "symbol": "SBIN29DEC26800CE", "action": "SELL", "quantity": 100, "price": 50.0, "ts": "2026-12-08 14:30:00"},
        # WEAK: 2 wins (+2000, +1000) and 1 loss (-2500), plus 1 open position & 1 rejected order
        {"strategy": "tvlab_weak", "symbol": "INFY29DEC261600CE", "action": "BUY", "quantity": 100, "price": 30.0, "ts": "2026-12-01 10:00:00"},
        {"strategy": "tvlab_weak", "symbol": "INFY29DEC261600CE", "action": "SELL", "quantity": 100, "price": 50.0, "ts": "2026-12-01 15:15:00"},
        {"strategy": "tvlab_weak", "symbol": "TCS29DEC264000CE", "action": "BUY", "quantity": 50, "price": 80.0, "ts": "2026-12-03 10:15:00"},
        {"strategy": "tvlab_weak", "symbol": "TCS29DEC264000CE", "action": "SELL", "quantity": 50, "price": 30.0, "ts": "2026-12-03 13:00:00"},
        {"strategy": "tvlab_weak", "symbol": "HDFCBANK29DEC261700CE", "action": "BUY", "quantity": 50, "price": 40.0, "ts": "2026-12-09 10:00:00"},
        {"strategy": "tvlab_weak", "symbol": "HDFCBANK29DEC261700CE", "action": "SELL", "quantity": 50, "price": 60.0, "ts": "2026-12-09 14:00:00"},
        {"strategy": "tvlab_weak", "symbol": "LT29DEC263600CE", "action": "BUY", "quantity": 50, "price": 45.0, "ts": "2026-12-09 14:30:00"},
        {"strategy": "tvlab_weak", "symbol": "RELIANCE29DEC261300CE", "action": "BUY", "quantity": 50, "price": 25.0, "order_status": "rejected", "ts": "2026-12-09 14:40:00"},
        # HIGH: losing trade (-1500)
        {"strategy": "tvlab_high", "symbol": "ICICIBANK29DEC261300CE", "action": "BUY", "quantity": 100, "price": 35.0, "ts": "2026-12-09 10:30:00"},
        {"strategy": "tvlab_high", "symbol": "ICICIBANK29DEC261300CE", "action": "SELL", "quantity": 100, "price": 20.0, "ts": "2026-12-09 12:30:00"},
        # Old outside 5d lookback trade
        {"strategy": "tvlab_strong", "symbol": "OLD29DEC26100CE", "action": "BUY", "quantity": 10, "price": 10.0, "ts": "2026-10-01 10:00:00"},
        {"strategy": "tvlab_strong", "symbol": "OLD29DEC26100CE", "action": "SELL", "quantity": 10, "price": 20.0, "ts": "2026-10-01 11:00:00"},
    ]
    trades = [
        {"strategy": "tvlab_strong", "symbol": "SBIN29DEC26800CE", "action": "BUY", "quantity": 100, "price": 20.0, "ts": "2026-12-08 09:45:01", "charges": 50.0},
        {"strategy": "tvlab_strong", "symbol": "SBIN29DEC26800CE", "action": "SELL", "quantity": 100, "price": 50.0, "ts": "2026-12-08 14:30:01", "charges": 50.0},

        # WEAK FIFO test including partial sell in first round-trip
        {"strategy": "tvlab_weak", "symbol": "INFY29DEC261600CE", "action": "BUY", "quantity": 100, "price": 30.0, "ts": "2026-12-01 10:00:01", "charges": 40.0},
        {"strategy": "tvlab_weak", "symbol": "INFY29DEC261600CE", "action": "SELL", "quantity": 100, "price": 50.0, "ts": "2026-12-01 15:15:01", "charges": 60.0},
        {"strategy": "tvlab_weak", "symbol": "TCS29DEC264000CE", "action": "BUY", "quantity": 50, "price": 80.0, "ts": "2026-12-03 10:15:01", "charges": 25.0},
        {"strategy": "tvlab_weak", "symbol": "TCS29DEC264000CE", "action": "SELL", "quantity": 50, "price": 30.0, "ts": "2026-12-03 13:00:01", "charges": 25.0},
        {"strategy": "tvlab_weak", "symbol": "HDFCBANK29DEC261700CE", "action": "BUY", "quantity": 50, "price": 40.0, "ts": "2026-12-09 10:00:01", "charges": 25.0},
        {"strategy": "tvlab_weak", "symbol": "HDFCBANK29DEC261700CE", "action": "SELL", "quantity": 50, "price": 60.0, "ts": "2026-12-09 14:00:01", "charges": 25.0},
        {"strategy": "tvlab_weak", "symbol": "LT29DEC263600CE", "action": "BUY", "quantity": 50, "price": 45.0, "ts": "2026-12-09 14:30:01", "charges": 20.0},

        {"strategy": "tvlab_high", "symbol": "ICICIBANK29DEC261300CE", "action": "BUY", "quantity": 100, "price": 35.0, "ts": "2026-12-09 10:30:01", "charges": 50.0},
        {"strategy": "tvlab_high", "symbol": "ICICIBANK29DEC261300CE", "action": "SELL", "quantity": 100, "price": 20.0, "ts": "2026-12-09 12:30:01", "charges": 50.0},
    ]
    positions = [
        {"symbol": "LT29DEC263600CE", "quantity": 50, "average_price": 45.0, "ltp": 48.0, "pnl": 150.0},
    ]
    _create_sandbox_db(db_path, trades=trades, orders=orders, positions=positions)

    append_scan_log(
        log_path,
        [SimpleNamespace(symbol="SBIN", direction="CE", setup="ORB", approved=True, spot=800.0, as_of_ist="10:00", vetoes=[])],
        tier="STRONG",
    )

    card = build_scanner_report(
        db_path=db_path, scan_log_path=log_path, include_empty_tiers=True, now_ist=now,
    )
    assert card.db_exists is True
    assert card.best_scanner == "STRONG (tvlab_strong)"

    by_tier = {s.tier: s for s in card.scanners}
    assert by_tier["STRONG"].round_trips == 1
    assert by_tier["STRONG"].gross_pnl == 3000.0
    assert by_tier["STRONG"].charges == 100.0
    assert by_tier["STRONG"].net_pnl == 2900.0
    assert by_tier["STRONG"].signals_approved == 1

    # WEAK: +1900, -2550, +950 -> net +300, max_dd 2550, 1 open position (LT)
    assert by_tier["WEAK"].round_trips == 3
    assert by_tier["WEAK"].wins == 2
    assert by_tier["WEAK"].losses == 1
    assert by_tier["WEAK"].open_positions == 1
    assert by_tier["WEAK"].orders_rejected == 1
    assert by_tier["WEAK"].net_pnl == 300.0
    assert by_tier["WEAK"].max_drawdown == 2550.0

    assert by_tier["HIGH"].net_pnl == -1600.0
    assert by_tier["DELIVERY"].round_trips == 0
    assert by_tier["SWING_OPT"].round_trips == 0

    # 5-day window excludes 2026-12-01 and 2026-12-03 fills for WEAK
    card_5d = build_scanner_report(db_path=db_path, days=5, now_ist=now)
    weak_5d = next(s for s in card_5d.scanners if s.tier == "WEAK")
    assert weak_5d.round_trips == 1
    assert weak_5d.net_pnl == 950.0

    # CLI test (--json + Rich table)
    runner = CliRunner()
    res_json = runner.invoke(
        cli, ["paper", "report", "--db", str(db_path), "--scan-log", str(log_path), "--json"]
    )
    assert res_json.exit_code == 0, res_json.output
    parsed = json.loads(res_json.output)
    assert parsed["best_scanner"] == "STRONG (tvlab_strong)"

    res_tbl = runner.invoke(
        cli, ["paper", "report", "--db", str(db_path), "--no-scan-log"]
    )
    assert res_tbl.exit_code == 0, res_tbl.output
    assert "TVLAB PAPER SCORECARD" in res_tbl.output
    assert "tvlab_strong" in res_tbl.output

    # Missing sandbox.db fails gracefully
    missing_card = build_scanner_report(db_path=tmp_path / "does_not_exist.db")
    assert missing_card.db_exists is False
    assert missing_card.scanners == []


def test_paper_scan_trade_tier_all_uses_single_global_scan(monkeypatch):
    monkeypatch.setattr(cli_mod, "_chain_client", lambda: object())
    calls = []

    strong_cand = SimpleNamespace(
        symbol="SBIN", direction="CE", approved=True, expiry="29-Dec-2026", strike=800.0,
        opt_entry_limit=22.0, option_ltp=22.1, lot_size=750, premium_stop=13.0, premium_target=44.0,
        underlying_stop=790.0, setup="ORB", spot=805.0,
    )
    weak_cand = SimpleNamespace(
        symbol="INFY", direction="CE", approved=True, expiry="29-Dec-2026", strike=1600.0,
        opt_entry_limit=30.0, option_ltp=30.2, lot_size=400, premium_stop=18.0, premium_target=60.0,
        underlying_stop=1585.0, setup="ORB", spot=1605.0,
    )
    high_cand = SimpleNamespace(
        symbol="LT", direction="CE", approved=True, expiry="29-Dec-2026", strike=3600.0,
        opt_entry_limit=45.0, option_ltp=45.2, lot_size=150, prem_stop=28.0, prem_target2=85.0,
        spot_stop=3560.0, trigger="PDH", spot=3610.0,
    )
    deliv_cand = SimpleNamespace(
        symbol="CUPID", recommended_shares=15, entry_max_open=120.0, stop_price=110.0, target_price=150.0,
    )
    swing_ov = SwingOptionOverlay(
        symbol="TRENT", setup="DONCHIAN_20", spot=5000.0, fo_eligible=True,
        expiry="29-Dec-2026", strike=5000.0, dte=20, option_ltp=90.0, lot_size=100,
    )

    def fake_global_scan(cfg_i, cfg_d, **kwargs):
        calls.append(kwargs)
        return GlobalScanReport(
            as_of_ist="10:45",
            options_strong_approved=[strong_cand],
            options_weak_approved=[weak_cand],
            high_approved=[high_cand],
            delivery_selected=[deliv_cand],
            swing_option_overlays=[swing_ov],
        )

    import tvlab.screener.global_scan as gs
    monkeypatch.setattr(gs, "run_global_scan", fake_global_scan)

    runner = CliRunner()
    res = runner.invoke(cli, ["paper", "scan-trade", "--tier", "all", "--max-orders", "10", "--no-log", "--json"])
    assert res.exit_code == 0, res.output
    assert len(calls) == 1
    assert calls[0]["include_high"] is True
    assert calls[0]["include_swing_options"] is True

    payload = json.loads(res.output)
    strats = [o["strategy"] for o in payload["orders"]]
    assert strats == [
        "tvlab_strong",
        "tvlab_weak",
        "tvlab_high",
        "tvlab_delivery",
        "tvlab_swing_opt",
    ]


def test_watch_session_tracks_submitted_strategies_at_eod(tmp_path):
    closed_strategies = []
    placed = []
    book = {"qty": 0}

    class FakeClient:
        config = OpenAlgoConfig(api_key="k", strategy="tvlab", require_analyzer=True)

        def ensure_analyzer_mode(self, auto_enable=False):
            return {"analyzer": True}

        def orderbook(self):
            return {"orders": []}

        def positionbook(self):
            if book["qty"] <= 0:
                return []
            return [{
                "symbol": "SBIN29DEC26800CE", "exchange": "NFO", "product": "MIS",
                "quantity": book["qty"], "average_price": 22.0, "ltp": 24.0,
            }]

        def tradebook(self):
            return [{
                "strategy": "tvlab_weak", "symbol": "SBIN29DEC26800CE",
                "exchange": "NFO", "product": "MIS", "action": "BUY", "quantity": 750,
            }]

        def place_order(self, order, auto_enable_analyzer=False):
            placed.append(order)
            book["qty"] += order.quantity if order.action == "BUY" else -order.quantity
            return {"status": "success", "orderid": "999"}

        def close_position(self, *, strategy=None, auto_enable_analyzer=False):
            closed_strategies.append(strategy)
            return {"status": "success"}

    class FakeNse:
        def trading_holidays(self):
            return []

    clock = {"now": datetime(2026, 12, 9, 10, 30, tzinfo=IST)}
    cfg = load_config("indian_equities", style="intraday")

    class FakeSess(PaperWatchSession):
        def _batch_live_prices(self):
            return ({"SBIN": 810.0}, "stub")

        def _select_triggered_symbols(self, live_prices, d):
            return ["SBIN"]

    import tvlab.execution.watch as watch_mod
    orig_scan = watch_mod.scan_live_options
    try:
        cand = SimpleNamespace(
            symbol="SBIN", direction="CE", approved=True, expiry="29-Dec-2026", strike=800.0,
            opt_entry_limit=22.0, option_ltp=22.1, lot_size=750, premium_stop=13.0, premium_target=44.0,
            underlying_stop=790.0, setup="ORB", spot=810.0, as_of_ist="10:30",
        )
        watch_mod.scan_live_options = lambda *a, **k: ([cand], {})
        sess = FakeSess(
            cfg,
            WatchConfig(
                tier="weak",
                auto_execute=True,
                use_batch_prefilter=False,
                include_sector_rs=False,
                scan_log_path=tmp_path / "watch_log.jsonl",
            ),
            client=FakeClient(),
            symbols=["SBIN"],
            nse_source=FakeNse(),
            now_fn=lambda: clock["now"],
        )
        r1 = sess.run_once()
        assert r1.state == "SCANNED"
        assert r1.orders[0]["strategy"] == "tvlab_weak"
        assert r1.orders[0]["execution_status"] == "SUBMITTED_ANALYZER"
        assert (tmp_path / "watch_log.jsonl").exists()

        # At EOD 15:16 IST, the tracked position is sold individually with its
        # own strategy tag; the account-wide /closeposition is never called.
        clock["now"] = datetime(2026, 12, 9, 15, 16, tzinfo=IST)
        r2 = sess.run_once()
        assert r2.state == "EOD_CLOSED"
        assert closed_strategies == []
        sells = [o for o in placed if o.action == "SELL"]
        assert len(sells) == 1
        assert sells[0].strategy == "tvlab_weak"
        assert sells[0].pricetype == "MARKET"
        assert sells[0].quantity == 750
    finally:
        watch_mod.scan_live_options = orig_scan
