"""Tests for the NIFTY 500 weekly fundamental screener & 1W-1M delivery COMBO scanner."""
import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from click.testing import CliRunner

from tvlab import cli as cli_mod
from tvlab.cli import cli
from tvlab.config import load_config
from tvlab.data.fundamentals import FundamentalSnapshot
from tvlab.screener import delivery_swing as dsw
from tvlab.screener.delivery_swing import (
    DeliveryScanConfig,
    DeliverySwingCandidate,
    DeliveryWatchlistConfig,
    _trim_forming_daily_bar,
    evaluate_weekly_fundamentals,
    load_weekly_watchlist,
    refresh_weekly_watchlist,
    scan_delivery_swing,
    select_portfolio_picks,
)

IST = ZoneInfo("Asia/Kolkata")


def _snap(
    symbol: str,
    sector: str = "Producer Manufacturing",
    mcap: float = 5e10,
    roe: float = 0.16,
    de: float = 0.5,
    cr: float = 1.8,
    eps_g: float = 0.20,
    rev_g: float = 0.15,
    days_ahead: int = 40,
    as_of: date = date(2026, 12, 2),
) -> FundamentalSnapshot:
    return FundamentalSnapshot(
        symbol=symbol,
        sector=sector,
        market_cap=mcap,
        roe=roe,
        debt_to_equity=de,
        current_ratio=cr,
        eps_growth_yoy=eps_g,
        revenue_growth_yoy=rev_g,
        next_earnings=pd.Timestamp(as_of + timedelta(days=days_ahead)),
    )


def test_weekly_fundamentals_sector_aware_and_blackout(tmp_path):
    today = date(2026, 12, 2)
    bank = _snap("HDFCBANK", sector="Finance", de=6.5, cr=None, roe=0.16)
    good_mfg = _snap("ABB", sector="Producer Manufacturing", de=0.1, cr=2.2, roe=0.22)
    high_debt_mfg = _snap("LEVERAGED", sector="Process Industries", de=3.1, cr=1.4, roe=0.15)
    earnings_soon = _snap("EARN", sector="Technology Services", days_ahead=4)
    low_roe = _snap("WEAK", sector="Consumer Durables", roe=0.06)

    assert evaluate_weekly_fundamentals("HDFCBANK", bank, as_of=today)["passed"] is True
    assert evaluate_weekly_fundamentals("ABB", good_mfg, as_of=today)["passed"] is True

    bad_de = evaluate_weekly_fundamentals("LEVERAGED", high_debt_mfg, as_of=today)
    assert bad_de["passed"] is False and any("de>" in r for r in bad_de["reasons"])

    bad_earn = evaluate_weekly_fundamentals("EARN", earnings_soon, as_of=today)
    assert bad_earn["passed"] is False and any("earnings_in_" in r for r in bad_earn["reasons"])

    bad_roe = evaluate_weekly_fundamentals("WEAK", low_roe, as_of=today)
    assert bad_roe["passed"] is False and any("roe<" in r for r in bad_roe["reasons"])

    class StubNse:
        def market_watch(self, idx):
            return [{"symbol": s} for s in ("HDFCBANK", "ABB", "LEVERAGED", "EARN", "WEAK", "NIFTY 50")]

    wl_path = tmp_path / "weekly.json"
    snaps = {s.symbol: s for s in (bank, good_mfg, high_debt_mfg, earnings_soon, low_roe)}
    payload = refresh_weekly_watchlist(
        cfg=DeliveryWatchlistConfig(),
        out_path=wl_path,
        nse_source=StubNse(),
        fundamentals_fetcher=lambda syms, **kw: {k: snaps[k] for k in syms if k in snaps},
        today=today,
    )
    assert payload["passed_count"] == 2
    assert {r["symbol"] for r in payload["passed"]} == {"ABB", "HDFCBANK"}
    assert load_weekly_watchlist(wl_path, today=today) is not None
    assert load_weekly_watchlist(wl_path, today=today + timedelta(days=8)) is None


def test_trim_forming_daily_bar_and_sector_portfolio_cap():
    idx = pd.date_range("2026-11-30 09:15", periods=3, freq="B", tz=IST)
    df = pd.DataFrame({
        "open": [100.0, 101.0, 102.0],
        "high": [102.0, 103.0, 104.0],
        "low": [99.0, 100.0, 101.0],
        "close": [101.0, 102.0, 103.0],
        "volume": [1e6, 1e6, 2e5],
    }, index=idx)

    midday = datetime(2026, 12, 2, 11, 30, tzinfo=IST)
    after_close = datetime(2026, 12, 2, 15, 45, tzinfo=IST)
    assert len(_trim_forming_daily_bar(df, now_ist=midday, include_live_bar=False)) == 2
    assert len(_trim_forming_daily_bar(df, now_ist=midday, include_live_bar=True)) == 3
    assert len(_trim_forming_daily_bar(df, now_ist=after_close, include_live_bar=False)) == 3

    def _cand(sym, sec, rs, setup="DONCHIAN_20", approved=True):
        return DeliverySwingCandidate(
            symbol=sym, as_of_date="2026-12-01", setup=setup, sector=sec, is_financial=False,
            close=100.0, entry_ref=100.0, entry_max_open=101.5, stop_price=95.0, target_price=112.5,
            stop_pct=5.0, target_pct=12.5, max_hold_days=25, rs_pct=rs, approved=approved,
        )

    picked = select_portfolio_picks([
        _cand("FIN1", "Finance", 99.0),
        _cand("FIN2", "Finance", 95.0),
        _cand("FIN3", "Finance", 92.0),
        _cand("TECH1", "Technology Services", 88.0),
    ], max_slots=3, max_per_sector=2)
    sel = [c.symbol for c in picked if c.portfolio_selected]
    assert sel == ["FIN1", "FIN2", "TECH1"]


def _make_breakout_series(n: int = 180, slope: float = 0.002, final_spike: float = 0.0) -> pd.DataFrame:
    idx = pd.bdate_range("2026-03-01", periods=n, tz=IST)
    prices = 100.0 * np.exp(slope * np.arange(n))
    if final_spike:
        prices[-1] = prices[-2] * (1.0 + final_spike)
    return pd.DataFrame({
        "open": prices * 0.995,
        "high": prices * 1.005,
        "low": prices * 0.99,
        "close": prices,
        "volume": np.full(n, 2_500_000.0),  # ~25+ Cr turnover
    }, index=idx)


def test_scan_delivery_swing_enforces_rs_and_breadth_and_cli(tmp_path, monkeypatch):
    today = date(2026, 12, 2)
    wl_path = tmp_path / "weekly.json"
    symbols = [f"S{i}" for i in range(10)]
    wl_payload = {
        "as_of_date": today.isoformat(),
        "valid_until": (today + timedelta(days=7)).isoformat(),
        "total_symbols": 10,
        "passed_count": 10,
        "passed": [{"symbol": s, "sector": f"Sec{i % 4}", "is_financial": False, "mcap_cr": 10000.0, "roe_pct": 18.0, "days_to_earnings": 40} for i, s in enumerate(symbols)],
    }
    wl_path.write_text(json.dumps(wl_payload), encoding="utf-8")

    # Bull breadth: 9 uptrending names + S9 strongest leader breaking out on final bar
    bull_frames = {f"S{i}": _make_breakout_series(180, slope=0.001 + 0.0002 * i) for i in range(9)}
    bull_frames["S9"] = _make_breakout_series(180, slope=0.004, final_spike=0.05)

    class BullStore:
        def ohlcv(self, sym, tf, **kw):
            return bull_frames[sym.replace(".NS", "")]

    cfg = load_config("indian_equities", "position")
    cands_bull, meta_bull = scan_delivery_swing(
        cfg, store=BullStore(), watchlist_path=wl_path,
        scan_cfg=DeliveryScanConfig(min_turnover_cr=5.0),
        now_ist=datetime(2026, 12, 2, 16, 0, tzinfo=IST),
        max_workers=1,
    )
    assert meta_bull["breadth_ok"] is True
    s9 = [c for c in cands_bull if c.symbol == "S9" and c.setup == "DONCHIAN_20"]
    assert len(s9) == 1 and s9[0].approved is True and s9[0].portfolio_selected is True

    # Weak breadth: 8 downtrending names (<45% > EMA50), while S9 still breaks out -> vetoed by weak_breadth
    bear_frames = {f"S{i}": _make_breakout_series(180, slope=-0.002) for i in range(8)}
    bear_frames["S8"] = _make_breakout_series(180, slope=0.002)
    bear_frames["S9"] = _make_breakout_series(180, slope=0.004, final_spike=0.05)

    class BearStore:
        def ohlcv(self, sym, tf, **kw):
            return bear_frames[sym.replace(".NS", "")]

    cands_bear, meta_bear = scan_delivery_swing(
        cfg, store=BearStore(), watchlist_path=wl_path,
        scan_cfg=DeliveryScanConfig(min_turnover_cr=5.0),
        now_ist=datetime(2026, 12, 2, 16, 0, tzinfo=IST),
        max_workers=1,
    )
    assert meta_bear["breadth_ok"] is False
    s9_bear = [c for c in cands_bear if c.symbol == "S9" and c.setup == "DONCHIAN_20"]
    assert len(s9_bear) == 1 and s9_bear[0].approved is False
    assert any("weak_breadth" in v for v in s9_bear[0].vetoes)

    # Stale daily bar (ending 1 session behind latest_date) must be vetoed
    stale_frames = dict(bull_frames)
    stale_frames["S9"] = stale_frames["S9"].iloc[:-1]

    class StaleStore:
        def ohlcv(self, sym, tf, **kw):
            return stale_frames[sym.replace(".NS", "")]

    cands_stale, _ = scan_delivery_swing(
        cfg, store=StaleStore(), watchlist_path=wl_path,
        scan_cfg=DeliveryScanConfig(min_turnover_cr=5.0),
        now_ist=datetime(2026, 12, 2, 16, 0, tzinfo=IST),
        max_workers=1,
    )
    s9_stale = [c for c in cands_stale if c.symbol == "S9" and c.setup == "DONCHIAN_20"]
    if s9_stale:
        assert s9_stale[0].approved is False
        assert any("stale_daily_bar" in v for v in s9_stale[0].vetoes)

    # CLI smoke test (stubbed)
    monkeypatch.setattr(dsw, "refresh_weekly_watchlist", lambda **kw: wl_payload)
    monkeypatch.setattr(dsw, "scan_delivery_swing", lambda *a, **kw: (cands_bull, meta_bull))
    runner = CliRunner()
    res_w = runner.invoke(cli, ["delivery", "weekly", "--json"])
    res_s = runner.invoke(cli, ["delivery", "scan", "--cached", "--json"])
    res_s_app = runner.invoke(cli, ["delivery", "scan", "--cached", "--approved-only", "--json"])
    res_table = runner.invoke(cli, ["delivery", "scan", "--cached", "--approved-only"])
    assert res_w.exit_code == 0 and res_s.exit_code == 0 and res_s_app.exit_code == 0 and res_table.exit_code == 0, res_table.output
    assert json.loads(res_w.output)["passed_count"] == 10
    assert "approved" in json.loads(res_s.output) and "selected" in json.loads(res_s.output)
    app_payload = json.loads(res_s_app.output)
    assert "approved" in app_payload and "all" not in app_payload
    assert "Watchlist / Vetoed Breakouts" not in res_table.output
    assert "Delivery Execution Plan (Approved):" in res_table.output
    assert "ENTRY:" in res_table.output and "EXIT:" in res_table.output
