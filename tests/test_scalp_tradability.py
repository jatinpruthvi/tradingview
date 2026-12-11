"""Tests for Phase-0 30-min option scalp tradability & cost-hurdle screen."""
from __future__ import annotations

import numpy as np
import pandas as pd

from tvlab.screener.scalp_tradability import (
    ScalpTradabilityConfig,
    estimate_30m_cost_hurdle,
    screen_fo_tradability,
)


def _make_5m_bars(spot: float = 1000.0, bar_range: float = 4.0, volume: float = 10_000.0, n: int = 80) -> pd.DataFrame:
    idx = pd.date_range("2026-12-11 09:15", periods=n, freq="5min", tz="Asia/Kolkata")
    closes = np.linspace(spot - 10.0, spot, n)
    return pd.DataFrame(
        {
            "open": closes - 0.5,
            "high": closes + bar_range * 0.5,
            "low": closes - bar_range * 0.5,
            "close": closes,
            "volume": np.full(n, volume),
        },
        index=idx,
    )


def _mock_chain(spot: float = 1000.0, *, bid: float = 29.8, ask: float = 30.2, oi: int = 5000, vol: int = 12000, lot: int = 500) -> dict:
    ltp = 0.5 * (bid + ask)
    rows = []
    for k in (980, 1000, 1020):
        rows.append(
            {
                "strikePrice": k,
                "CE": {
                    "lastPrice": ltp,
                    "bidprice": bid,
                    "askPrice": ask,
                    "openInterest": oi,
                    "totalTradedVolume": vol,
                    "impliedVolatility": 24.0,
                    "marketLot": lot,
                },
                "PE": {
                    "lastPrice": ltp,
                    "bidprice": bid,
                    "askPrice": ask,
                    "openInterest": oi,
                    "totalTradedVolume": vol,
                    "impliedVolatility": 24.0,
                    "marketLot": lot,
                },
            }
        )
    return {"records": {"underlyingValue": spot, "data": rows}}


def test_cost_hurdle_passes_liquid_high_impulse_and_fails_wide_spread():
    good = estimate_30m_cost_hurdle(
        spot=1000.0,
        atr_5m=3.5,         # ~8.57 spot move in 30m -> ~5.14 prem move at 0.60 delta
        option_ltp=30.0,
        strike=990.0,
        dte=14.0,
        iv_frac=0.25,
        delta=0.60,
        spread_pct=0.60,    # 0.18 INR spread
        lot_size=500,
    )
    assert good["exp_prem_move"] > 4.5
    assert good["rt_cost_unit"] > 0.2
    assert good["hurdle_ratio"] >= 2.0

    bad = estimate_30m_cost_hurdle(
        spot=1000.0,
        atr_5m=0.8,         # tiny move
        option_ltp=30.0,
        strike=990.0,
        dte=14.0,
        iv_frac=0.25,
        delta=0.55,
        spread_pct=2.20,    # wide spread eats move
        lot_size=500,
    )
    assert bad["hurdle_ratio"] < 2.0


def test_screen_fo_tradability_filters_wide_spread_and_keeps_viable():
    bars_map = {
        "GOODSTK": _make_5m_bars(spot=1000.0, bar_range=5.0, volume=20_000.0),
        "WIDESTK": _make_5m_bars(spot=1000.0, bar_range=1.5, volume=20_000.0),
        "NOVOLSTK": _make_5m_bars(spot=1000.0, bar_range=5.0, volume=0.0),
    }
    chains_map = {
        "GOODSTK": ("29-Dec-2026", 18, _mock_chain(1000.0, bid=29.9, ask=30.1, oi=5000, vol=10000, lot=500)["records"]),
        "WIDESTK": ("29-Dec-2026", 18, _mock_chain(1000.0, bid=28.0, ask=30.0, oi=5000, vol=10000, lot=500)["records"]),
        "NOVOLSTK": ("29-Dec-2026", 18, _mock_chain(1000.0, bid=29.9, ask=30.1, oi=5000, vol=10000, lot=500)["records"]),
    }

    rows = screen_fo_tradability(
        symbols=["GOODSTK", "WIDESTK", "NOVOLSTK"],
        cfg=ScalpTradabilityConfig(min_edge_cost_mult=2.0),
        bars_loader=lambda sym: bars_map[sym],
        chain_loader=lambda sym, min_dte: chains_map[sym],
    )
    by_sym = {r.symbol: r for r in rows}
    assert by_sym["GOODSTK"].tradable is True
    assert by_sym["GOODSTK"].hurdle_ratio >= 2.0
    assert by_sym["WIDESTK"].tradable is False
    assert any("spread" in v or "hurdle" in v for v in by_sym["WIDESTK"].reasons)
    assert by_sym["NOVOLSTK"].tradable is False
    assert "no_vwap_volume" in by_sym["NOVOLSTK"].reasons
