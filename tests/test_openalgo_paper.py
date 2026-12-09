"""Tests for the OpenAlgo Analyzer Mode HTTP REST adapter and ``tvlab paper`` CLI."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from tvlab import cli as cli_mod
from tvlab.cli import cli
from tvlab.execution.openalgo import (
    OpenAlgoClient,
    OpenAlgoConfig,
    OpenAlgoError,
    OpenAlgoOrderRequest,
    OpenAlgoSafetyError,
    execute_paper_orders,
    format_openalgo_nfo_symbol,
    load_openalgo_config,
    order_from_delivery_candidate,
    order_from_option_candidate,
)
from tvlab.screener import options_scan as oscan
from tvlab.screener.delivery_swing import DeliverySwingCandidate
from tvlab.screener.options_scan import OptionScanCandidate


def test_format_openalgo_nfo_symbol():
    assert format_openalgo_nfo_symbol("M&M", "29-Dec-2026", 3400.0, "CE") == "M&M29DEC263400CE"
    assert format_openalgo_nfo_symbol("NIFTY", "2026-12-29", 26000, "PE") == "NIFTY29DEC2626000PE"
    assert format_openalgo_nfo_symbol("SBIN.NS", "27-Feb-2026", 782.5, "CE") == "SBIN27FEB26782.5CE"
    with pytest.raises(OpenAlgoError):
        format_openalgo_nfo_symbol("NIFTY", "bad-date", 26000, "CE")


def test_load_openalgo_config_from_env_and_file(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENALGO_API_KEY", raising=False)
    monkeypatch.delenv("OPENALGO_HOST", raising=False)
    monkeypatch.delenv("OPENALGO_ENV_FILE", raising=False)

    env_f = tmp_path / "openalgo.env"
    env_f.write_text(
        "OPENALGO_HOST=http://127.0.0.1:5055\n"
        "OPENALGO_API_KEY=secret_test_key_123\n"
        "OPENALGO_STRATEGY=my_orb\n",
        encoding="utf-8",
    )
    cfg = load_openalgo_config(env_file=env_f)
    assert cfg.host == "http://127.0.0.1:5055"
    assert cfg.api_key == "secret_test_key_123"
    assert cfg.strategy == "my_orb"

    monkeypatch.setenv("OPENALGO_API_KEY", "override_key")
    cfg2 = load_openalgo_config(env_file=env_f)
    assert cfg2.api_key == "override_key"


def test_order_mapping_from_option_and_delivery_candidates():
    opt = OptionScanCandidate(
        symbol="M&M",
        as_of_ist="14:16",
        spot=3405.0,
        or_low=3358.3,
        or_high=3398.0,
        or_pct=1.18,
        action="BUY CE",
        expiry="29-Dec-2026",
        dte=21,
        strike=3400.0,
        option_type="CE",
        option_ltp=88.45,
        opt_entry_limit=88.05,
        underlying_stop=3358.3,
        entry_prem_stop=52.85,
        entry_prem_target=176.10,
        lot_size=175,
        recommended_lots=2,
        setup="ORB",
        approved=True,
    )
    req = order_from_option_candidate(opt, strategy="tvlab", product="MIS", pricetype="LIMIT")
    assert req.symbol == "M&M29DEC263400CE"
    assert req.exchange == "NFO"
    assert req.action == "BUY"
    assert req.quantity == 350
    assert req.price == pytest.approx(88.05)
    assert req.option_stop == pytest.approx(52.85)
    assert req.option_target == pytest.approx(176.10)

    mkt_req = order_from_option_candidate(opt, pricetype="MARKET")
    assert mkt_req.to_placeorder_payload("k")["price"] == 0.0

    deliv = DeliverySwingCandidate(
        symbol="COFORGE",
        as_of_date="2026-12-07",
        setup="DONCHIAN_20",
        sector="Technology Services",
        is_financial=False,
        close=2252.0,
        entry_ref=2252.0,
        entry_max_open=2285.78,
        stop_price=2089.64,
        target_price=2657.90,
        stop_pct=7.2,
        target_pct=18.0,
        max_hold_days=25,
        recommended_shares=5,
        approved=True,
        portfolio_selected=True,
    )
    d_req = order_from_delivery_candidate(deliv)
    assert d_req.symbol == "COFORGE"
    assert d_req.exchange == "NSE"
    assert d_req.product == "CNC"
    assert d_req.quantity == 5
    assert d_req.price == pytest.approx(2285.78)


def test_safety_guard_blocks_live_orders_unless_analyzer_enabled():
    state = {"analyze_mode": False, "calls": []}

    def poster(url, payload, timeout):
        state["calls"].append((url, payload))
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": state["analyze_mode"], "mode": "analyze" if state["analyze_mode"] else "live"}}
        if url.endswith("/analyzer/toggle"):
            state["analyze_mode"] = bool(payload.get("mode"))
            return {"status": "success", "data": {"analyze_mode": state["analyze_mode"]}}
        if url.endswith("/placeorder"):
            return {"status": "success", "orderid": "OA-9001"}
        if url.endswith("/closeposition"):
            return {"status": "success", "closed_positions": 1, "mode": "analyze"}
        raise AssertionError(f"unexpected call: {url}")

    client = OpenAlgoClient(OpenAlgoConfig(api_key="k", host="http://127.0.0.1:5000"), poster=poster)
    req = OpenAlgoOrderRequest(symbol="NIFTY29DEC2626000CE", exchange="NFO", action="BUY", quantity=65, price=120.0)

    # 1. Must refuse place_order and close_position when Analyzer Mode is OFF
    with pytest.raises(OpenAlgoSafetyError):
        client.place_order(req, auto_enable_analyzer=False)
    with pytest.raises(OpenAlgoSafetyError):
        client.close_position(auto_enable_analyzer=False)
    assert not any(u.endswith("/placeorder") or u.endswith("/closeposition") for u, _ in state["calls"])

    # 2. auto_enable_analyzer=True flips Analyzer Mode ON first, then submits cleanly
    resp = client.place_order(req, auto_enable_analyzer=True)
    assert resp["orderid"] == "OA-9001"
    assert state["analyze_mode"] is True


def test_execute_paper_orders_dry_run_and_duplicate_skip():
    calls = []

    def poster(url, payload, timeout):
        calls.append(url)
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True, "mode": "analyze"}}
        if url.endswith("/orderbook"):
            return {"status": "success", "data": {"orders": [
                {"symbol": "HINDUNILVR29DEC262240CE", "exchange": "NFO", "order_status": "open"}
            ]}}
        if url.endswith("/positionbook"):
            return {"status": "success", "data": []}
        if url.endswith("/placeorder"):
            return {"status": "success", "orderid": f"ORD-{len(calls)}"}
        raise AssertionError(f"unexpected URL: {url}")

    client = OpenAlgoClient(OpenAlgoConfig(api_key="k"), poster=poster)
    o_dup = OpenAlgoOrderRequest(symbol="HINDUNILVR29DEC262240CE", exchange="NFO", action="BUY", quantity=300, price=53.4)
    o_new = OpenAlgoOrderRequest(symbol="M&M29DEC263400CE", exchange="NFO", action="BUY", quantity=175, price=88.05)

    dry = execute_paper_orders(client, [o_dup, o_new], dry_run=True)
    assert [r["execution_status"] for r in dry] == ["DRY_RUN", "DRY_RUN"]
    assert calls == []

    live_sim = execute_paper_orders(client, [o_dup, o_new], dry_run=False, skip_duplicates=True)
    assert live_sim[0]["execution_status"] == "SKIPPED_DUPLICATE"
    assert live_sim[1]["execution_status"] == "SUBMITTED_ANALYZER"
    assert live_sim[1]["orderid"] is not None


def test_execute_paper_orders_isolates_one_rejected_order():
    placed = []

    def poster(url, payload, timeout):
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/orderbook"):
            return {"status": "success", "data": {"orders": []}}
        if url.endswith("/positionbook"):
            return {"status": "success", "data": []}
        if url.endswith("/placeorder"):
            if payload["symbol"] == "BAD":
                raise OpenAlgoError("OpenAlgo placeorder returned error: rejected")
            placed.append(payload)
            return {"status": "success", "orderid": "OK-1"}
        raise AssertionError(f"unexpected URL: {url}")

    client = OpenAlgoClient(OpenAlgoConfig(api_key="k"), poster=poster)
    bad = OpenAlgoOrderRequest(symbol="BAD", exchange="NFO", action="BUY", quantity=75, price=10.0)
    good = OpenAlgoOrderRequest(symbol="GOOD", exchange="NFO", action="BUY", quantity=75, price=10.0)

    rows = execute_paper_orders(client, [bad, good], dry_run=False, skip_duplicates=False)
    assert [r["execution_status"] for r in rows] == ["ORDER_ERROR", "SUBMITTED_ANALYZER"]
    assert "rejected" in rows[0]["error"]
    assert rows[0]["orderid"] is None
    assert rows[1]["orderid"] == "OK-1"
    assert [p["symbol"] for p in placed] == ["GOOD"]


def test_close_strategy_positions_is_scoped_and_never_calls_global_close():
    calls = []
    placed = []

    def poster(url, payload, timeout):
        calls.append(url.rsplit("/", 1)[-1])
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/positionbook"):
            return {"status": "success", "data": [
                {"symbol": "AAA", "exchange": "NFO", "product": "MIS", "quantity": 150},
                {"symbol": "BBB", "exchange": "NFO", "product": "MIS", "quantity": 75},
                {"symbol": "MANUAL", "exchange": "NSE", "product": "MIS", "quantity": 10},
            ]}
        if url.endswith("/tradebook"):
            return {"status": "success", "data": [
                {"strategy": "tvlab_weak", "symbol": "AAA", "exchange": "NFO",
                 "product": "MIS", "action": "BUY", "quantity": 150},
                {"strategy": "tvlab_strong__dynamic", "symbol": "BBB", "exchange": "NFO",
                 "product": "MIS", "action": "BUY", "quantity": 75},
            ]}
        if url.endswith("/placeorder"):
            placed.append(payload)
            return {"status": "success", "orderid": f"CLS-{len(placed)}"}
        if url.endswith("/closeposition"):
            raise AssertionError("strategy-scoped close must not call /closeposition")
        raise AssertionError(f"unexpected URL: {url}")

    client = OpenAlgoClient(OpenAlgoConfig(api_key="k", strategy="tvlab"), poster=poster)

    only_weak = client.close_strategy_positions(strategy="tvlab_weak")
    assert [p["symbol"] for p in placed] == ["AAA"]
    assert placed[0]["action"] == "SELL" and placed[0]["strategy"] == "tvlab_weak"
    assert placed[0]["pricetype"] == "MARKET"
    assert only_weak["executed"][0]["quantity"] == 150
    # BBB (other strategy) and MANUAL (no strategy tag) are left alone.
    assert only_weak["unattributed"] == 85
    assert "closeposition" not in calls

    placed.clear()
    by_prefix = client.close_strategy_positions(strategy_prefix="tvlab")
    assert sorted(p["strategy"] for p in placed) == ["tvlab_strong__dynamic", "tvlab_weak"]
    assert by_prefix["unattributed"] == 10


def test_cli_close_all_requires_force_for_account_wide_squareoff(monkeypatch, tmp_path):
    calls = []
    placed = []

    def poster(url, payload, timeout):
        calls.append(url.rsplit("/", 1)[-1])
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/positionbook"):
            return {"status": "success", "data": [
                {"symbol": "AAA", "exchange": "NFO", "product": "MIS", "quantity": 150},
            ]}
        if url.endswith("/tradebook"):
            return {"status": "success", "data": [
                {"strategy": "tvlab_weak", "symbol": "AAA", "exchange": "NFO",
                 "product": "MIS", "action": "BUY", "quantity": 150},
            ]}
        if url.endswith("/placeorder"):
            placed.append(payload)
            return {"status": "success", "orderid": "CLS-1"}
        if url.endswith("/closeposition"):
            return {"status": "success", "closed_positions": 1}
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(
        cli_mod, "_openalgo_client",
        lambda *a, **k: OpenAlgoClient(OpenAlgoConfig(api_key="k"), poster=poster),
    )
    runner = CliRunner()
    exit_state = tmp_path / "no_state.json"

    scoped = runner.invoke(cli, ["paper", "close-all", "--exit-state", str(exit_state)])
    assert scoped.exit_code == 0, scoped.output
    assert [p["symbol"] for p in placed] == ["AAA"]
    assert "closeposition" not in calls

    forced = runner.invoke(cli, ["paper", "close-all", "--force", "--exit-state", str(exit_state)])
    assert forced.exit_code == 0, forced.output
    assert "closeposition" in calls


def test_cli_paper_commands_and_scan_trade(monkeypatch, tmp_path):
    monkeypatch.setattr(cli_mod.console, "_width", 140, raising=False)
    env_f = tmp_path / "openalgo.env"
    env_f.write_text("OPENALGO_API_KEY=cli_test_key\nOPENALGO_HOST=http://127.0.0.1:5000\n", encoding="utf-8")

    placed = []
    positions = []
    state = {"analyze_mode": True}

    def poster(url, payload, timeout):
        if url.endswith("/analyzer"):
            return {"status": "success", "data": {"analyze_mode": state["analyze_mode"], "mode": "analyze", "total_logs": 1}}
        if url.endswith("/analyzer/toggle"):
            state["analyze_mode"] = True
            return {"status": "success", "data": {"analyze_mode": True}}
        if url.endswith("/funds"):
            return {"status": "success", "data": {"availablecash": "1000000.00"}}
        if url.endswith("/orderbook"):
            return {"status": "success", "data": {"orders": placed}}
        if url.endswith("/positionbook"):
            return {"status": "success", "data": positions}
        if url.endswith("/tradebook"):
            return {"status": "success", "data": [
                {
                    "strategy": p.get("strategy"), "symbol": p["symbol"],
                    "exchange": p["exchange"], "product": p["product"],
                    "action": p["action"], "quantity": p["quantity"],
                }
                for p in placed
            ]}
        if url.endswith("/placeorder"):
            placed.append({"orderid": "OA-77", **payload, "order_status": "complete", "timestamp": "14:25:00"})
            positions.append({
                "symbol": payload["symbol"], "exchange": payload["exchange"],
                "product": payload["product"], "quantity": payload["quantity"],
                "average_price": payload["price"] or 88.05, "ltp": 92.0, "pnl": 691.25,
            })
            return {"status": "success", "orderid": "OA-77"}
        if url.endswith("/closeposition"):
            return {"status": "success", "closed_positions": 1, "mode": "analyze"}
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(
        cli_mod, "_openalgo_client",
        lambda host, key, strat, ef: OpenAlgoClient(
            load_openalgo_config(host=host, api_key=key, strategy=strat, env_file=ef or env_f),
            poster=poster,
        ),
    )

    cand = OptionScanCandidate(
        symbol="M&M", as_of_ist="14:16", spot=3405.0, or_low=3358.3, or_high=3398.0, or_pct=1.18,
        action="BUY CE", expiry="29-Dec-2026", dte=21, strike=3400.0, option_type="CE",
        option_ltp=88.45, opt_entry_limit=88.05, underlying_stop=3358.3,
        entry_prem_stop=52.85, entry_prem_target=176.10, lot_size=175, recommended_lots=1,
        setup="ORB", approved=True,
    )
    monkeypatch.setattr(cli_mod, "_chain_client", lambda: object())
    monkeypatch.setattr(oscan, "scan_live_options", lambda *a, **kw: ([cand], {}))

    runner = CliRunner()

    r_status = runner.invoke(cli, ["paper", "status", "--json"])
    assert r_status.exit_code == 0, r_status.output
    assert json.loads(r_status.output)["analyze_mode"] is True

    r_dry = runner.invoke(cli, ["paper", "scan-trade", "--cached", "--no-log", "--json"])
    assert r_dry.exit_code == 0, r_dry.output
    assert json.loads(r_dry.output)["orders"][0]["execution_status"] == "DRY_RUN"
    assert len(placed) == 0

    r_exec = runner.invoke(cli, ["paper", "scan-trade", "--cached", "--no-log", "--execute", "--json"])
    assert r_exec.exit_code == 0, r_exec.output
    out_exec = json.loads(r_exec.output)
    assert out_exec["orders"][0]["execution_status"] == "SUBMITTED_ANALYZER"
    assert out_exec["orders"][0]["orderid"] == "OA-77"
    assert len(placed) == 1

    # Second run skips duplicate open position
    r_dup = runner.invoke(cli, ["paper", "scan-trade", "--cached", "--no-log", "--execute", "--json"])
    assert r_dup.exit_code == 0, r_dup.output
    assert json.loads(r_dup.output)["orders"][0]["execution_status"] == "SKIPPED_DUPLICATE"

    r_pos = runner.invoke(cli, ["paper", "positions", "--json"])
    assert r_pos.exit_code == 0, r_pos.output
    assert json.loads(r_pos.output)[0]["symbol"] == "M&M29DEC263400CE"

    r_close = runner.invoke(cli, ["paper", "close-all"])
    assert r_close.exit_code == 0, r_close.output
    assert "Closed paper positions" in r_close.output
