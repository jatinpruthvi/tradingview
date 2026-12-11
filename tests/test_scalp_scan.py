"""Tests for Phase-2/3 live scalp scan adapter, watch tier=scalp, and paper readiness."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from tvlab.config import load_config
from tvlab.execution.watch import PaperWatchSession, WatchConfig
from tvlab.screener.scalp_scan import (
    ScalpScanConfig,
    ScalpScanState,
    _closed_bars_slice,
    exit_policy_from_scalp_preset,
    scan_live_scalp,
    summarize_scalp_paper_readiness,
)

IST = ZoneInfo("Asia/Kolkata")


def _make_signal_bars(sym: str = "RELIANCE") -> pd.DataFrame:
    # Build bars ending with a clear VWAP pullback or BB squeeze breakout on closed bar
    days = pd.bdate_range("2026-12-08", periods=3, tz=IST)
    parts = [pd.date_range(f"{d.date()} 09:15", periods=75, freq="5min", tz=IST) for d in days[:-1]]
    today_bars = pd.date_range(f"{days[-1].date()} 09:15", periods=62, freq="5min", tz=IST)  # up to 14:20
    idx = parts[0].append(parts[1]).append(today_bars)
    n = len(idx)
    # Gentle uptrend + squeeze contraction followed by sharp breakout on final closed bar
    base = 1300.0 + np.linspace(0.0, 25.0, n)
    hi = base + 2.0
    lo = base - 2.0
    base[-1] = base[-2] + 12.0
    hi[-1] = base[-1] + 2.0
    lo[-1] = base[-1] - 6.0
    return pd.DataFrame(
        {
            "open": base - 1.0,
            "high": hi,
            "low": lo,
            "close": base,
            "volume": np.full(n, 25_000.0),
        },
        index=idx,
    )


def test_exit_policy_from_scalp_preset_enforces_30m_hard_cap():
    ep = exit_policy_from_scalp_preset(Path("config/presets/indian_stocks_scalp_30m.yaml"))
    assert ep.mode == "dynamic"
    assert ep.hard_time_stop is True
    assert ep.time_stop_min == 30.0
    assert ep.max_total_idea_age_min == 35.0
    assert ep.keep_hard_target_in_dynamic is True
    assert ep.entry_timeout_min == 5.0


def test_closed_bars_slice_drops_forming_bar():
    idx = pd.date_range("2026-12-11 14:10", periods=3, freq="5min", tz=IST)  # 14:10, 14:15, 14:20
    df = pd.DataFrame({"open": [1, 2, 3], "high": [1, 2, 3], "low": [1, 2, 3], "close": [1, 2, 3], "volume": [10, 10, 10]}, index=idx)
    now_forming = datetime(2026, 12, 11, 14, 23, tzinfo=IST)
    sliced = _closed_bars_slice(df, now_forming, 5)
    assert len(sliced) == 2
    assert sliced.index[-1].strftime("%H:%M") == "14:15"

    now_closed = datetime(2026, 12, 11, 14, 25, tzinfo=IST)
    assert len(_closed_bars_slice(df, now_closed, 5)) == 3


def test_scan_live_scalp_applies_ban_earnings_and_dedup(monkeypatch):
    cfg = load_config("indian_equities", "intraday")
    df_rel = _make_signal_bars("RELIANCE")
    df_tcs = _make_signal_bars("TCS")

    class _FakeStore:
        def ohlcv(self, yf_sym: str, tf: str, **kwargs):
            return df_rel if "RELIANCE" in yf_sym else df_tcs

    chain_rec = {
        "underlyingValue": float(df_rel["close"].iloc[-1]),
        "data": [
            {
                "strikePrice": round(float(df_rel["close"].iloc[-1]) / 20) * 20,
                "CE": {
                    "lastPrice": 35.0, "bidprice": 34.9, "askPrice": 35.1,
                    "openInterest": 5000, "totalTradedVolume": 12000,
                    "impliedVolatility": 20.0, "marketLot": 500, "changeinOpenInterest": -100,
                },
                "PE": {
                    "lastPrice": 32.0, "bidprice": 31.9, "askPrice": 32.1,
                    "openInterest": 9000, "totalTradedVolume": 15000,
                    "impliedVolatility": 20.0, "marketLot": 500, "changeinOpenInterest": 2500,
                },
            }
        ],
    }
    monkeypatch.setattr(
        "tvlab.screener.scalp_scan._fetch_chain_with_fallback",
        lambda sym, **kw: ("29-Dec-2026", 14, chain_rec),
    )

    state = ScalpScanState()
    now_ist = datetime(2026, 12, 11, 14, 26, tzinfo=IST)
    res1 = scan_live_scalp(
        cfg,
        symbols=["RELIANCE", "TCS"],
        scan_cfg=ScalpScanConfig(profile="stocks", deduplicate=True, closed_bars_only=True),
        store=_FakeStore(),  # type: ignore[arg-type]
        state=state,
        now_ist=now_ist,
        ban_fetcher=lambda: ({"RELIANCE"}, "ok"),
        earnings_fetcher=lambda syms, d: ({"TCS": 1}, "ok"),
    )
    by_sym = {c.symbol: c for c in res1.candidates}
    if "RELIANCE" in by_sym:
        assert not by_sym["RELIANCE"].approved
        assert "nse_fo_ban" in by_sym["RELIANCE"].vetoes
    if "TCS" in by_sym:
        assert not by_sym["TCS"].approved
        assert any("earnings_blackout" in v for v in by_sym["TCS"].vetoes)

    # Second identical poll must be deduplicated cleanly
    res2 = scan_live_scalp(
        cfg,
        symbols=["RELIANCE", "TCS"],
        scan_cfg=ScalpScanConfig(profile="stocks", deduplicate=True, closed_bars_only=True),
        store=_FakeStore(),  # type: ignore[arg-type]
        state=state,
        now_ist=now_ist,
    )
    assert len(res2.candidates) == 0


def test_watch_session_scalp_tier_wires_30m_policy_and_cutoffs():
    cfg = load_config("indian_equities", "intraday")
    sess = PaperWatchSession(
        cfg,
        WatchConfig(tier="scalp", top_fo=10, use_batch_prefilter=False),
        symbols=["NIFTY", "RELIANCE"],
        now_fn=lambda: datetime(2026, 12, 11, 14, 42, tzinfo=IST),
    )
    assert sess.exit_manager.cfg.hard_time_stop is True
    assert sess.exit_manager.cfg.time_stop_min == 30.0
    # 14:42 IST >= default scalp last_entry_hhmm 14:40 IST -> NO_NEW_ENTRIES
    cyc = sess.run_once()
    assert cyc.state == "NO_NEW_ENTRIES"


def test_summarize_scalp_paper_readiness_reads_scan_log(tmp_path):
    log_p = tmp_path / "scan_log.jsonl"
    rows = [
        {"session": "2026-12-10", "tier": "SCALP", "setup": "SCALP_BB_SQUEEZE", "approved": True, "coa_regime": "BULLISH", "vetoes": []},
        {"session": "2026-12-11", "tier": "SCALP", "setup": "SCALP_VWAP_PULLBACK", "approved": False, "coa_regime": "BEARISH", "vetoes": ["opposing_coa_regime(BEARISH)", "low_cost_hurdle(1.10<2.0)"]},
    ]
    log_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    rep = summarize_scalp_paper_readiness(
        scan_log_path=log_p,
        sandbox_db_path=tmp_path / "missing.db",
        live_trades_path=tmp_path / "missing.jsonl",
        min_sessions=10,
        min_trades=20,
    )
    assert rep["phase3_ready"] is False
    assert rep["sessions_observed"] == 2
    assert rep["logged_signals"] == 2
    assert rep["approved_signals"] == 1
    assert rep["top_vetoes"]["opposing_coa_regime"] == 1
    assert rep["top_vetoes"]["low_cost_hurdle"] == 1
