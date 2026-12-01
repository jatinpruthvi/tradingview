"""Write the MCX bar fixture in ``tests/fixtures/mcx``.

WHAT THIS IS
------------
A deterministic random walk over the real MCX session grid (09:00-23:30 IST, 5m
bars) for six real MCX contract symbols. It exists so the MCX path can be run end
to end - session clock, contract naming, annualisation, roll stitching, the CLI
report - on bars that are shaped like an MCX export.

WHAT IT IS NOT
--------------
Market data. There is no price series here, no spread, no settlement and no
volume from the exchange. A backtest on these bars measures the code's plumbing
and nothing else: the returns are a random walk with costs, so any P&L printed
from them is noise by construction. ``tests/fixtures/mcx/README.md`` says the
same thing where a reader will find it.

Regenerate with::

    .venv/Scripts/python.exe scripts/make_mcx_fixture.py

The generator is seeded from each contract's name, so the output is byte-stable
and the fixture can be reviewed as a diff.
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

IST = "Asia/Kolkata"
BAR_MINUTES = 5
OPEN_TOD = 9 * 60            # 09:00 IST
LAST_BAR_TOD = 23 * 60 + 25  # 23:25 -> the bar that ends at the 23:30 close

#: symbol -> (level, per-bar sigma). Levels are plausible MCX quote ranges, not
#: quotes: GOLD per 10 g, SILVER per kg, CRUDEOIL per bbl, NATURALGAS per mmBtu,
#: COPPER per kg. The sigmas are ordinary intraday moves, not measurements.
CONTRACTS = {
    "GOLD27JAN": ("GOLD", 115_000.0, 0.00075),
    "GOLD27FEB": ("GOLD", 115_000.0, 0.00075),
    "SILVER27MAR": ("SILVER", 145_000.0, 0.00110),
    "CRUDEOIL27JAN": ("CRUDEOIL", 5_800.0, 0.00140),
    "NATURALGAS27JAN": ("NATURALGAS", 280.0, 0.00200),
    "COPPER27FEB": ("COPPER", 890.0, 0.00110),
}

#: Sessions: 30 weekdays from 2026-11-02. GOLD is split across two contracts with
#: two overlapping sessions and a documented Feb carry, so the roll path has a
#: real seam to find.
N_SESSIONS = 30
ROLL_FROM = 6          # GOLD27FEB starts at session 6 ...
ROLL_TO = 8            # ... and GOLD27JAN ends after session 7 (one overlap)
CARRY_PCT = 0.006      # +0.6% Feb carry added to GOLD27FEB


def _sessions(n: int) -> list[pd.Timestamp]:
    days, cur = [], pd.Timestamp("2026-11-02")
    while len(days) < n:
        if cur.dayofweek < 5:
            days.append(cur)
        cur += pd.Timedelta(days=1)
    return days


def _bar_stamps(day: pd.Timestamp) -> pd.DatetimeIndex:
    """09:00..23:25 IST in 5m steps - 174 bars, the whole MCX session."""
    start = day.tz_localize(IST) + pd.Timedelta(minutes=OPEN_TOD)
    end = day.tz_localize(IST) + pd.Timedelta(minutes=LAST_BAR_TOD)
    return pd.date_range(start, end, freq=f"{BAR_MINUTES}min")


def _session_path(level: float, sigma: float, rng: np.random.Generator) -> pd.DataFrame:
    """One session of 5m bars: an overnight gap, then a shaped random walk."""
    stamps = _bar_stamps(pd.Timestamp("2000-01-01"))
    n = len(stamps)
    tod = stamps.hour * 60 + stamps.minute

    # Volatility shape: elevated at the open, quiet midday, and wider again in
    # the evening. The evening widening is the one modelled MCX-specific effect -
    # spreads and turnover genuinely do shift after the European open, but the
    # size here is chosen, not measured.
    u = np.arange(n) / max(n - 1, 1)
    shape = 1.55 - 1.05 * np.sin(np.pi * u)
    shape = np.where(tod >= 19 * 60, shape * 1.35, shape)

    step = sigma * shape * rng.standard_normal(n) * np.sqrt(BAR_MINUTES / 5.0)
    # Overnight gap: MCX reopens after a full US session and an FX move.
    gap = sigma * 4.0 * rng.standard_normal()
    close = level * np.exp(gap + np.cumsum(step))

    open_ = np.empty(n)
    open_[0] = close[0] * np.exp(-step[0])
    open_[1:] = close[:-1]
    wick = np.abs(rng.standard_normal(n)) * sigma * 0.5 * shape
    high = np.maximum(open_, close) * np.exp(wick)
    low = np.minimum(open_, close) * np.exp(-wick)

    volume = (900.0 * (1.0 + 0.8 * (tod >= 19 * 60) + 0.6 * (u < 0.05))
              * (0.8 + 0.4 * rng.random(n)))
    return pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close, "volume": volume,
    })


def _symbol_frame(underlying: str, level: float, sigma: float, symbol: str,
                  sessions: list[pd.Timestamp]) -> pd.DataFrame:
    seed = zlib.crc32(underlying.encode()) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    frames = [_session_path(level, sigma, rng) for _ in sessions]
    idx = pd.DatetimeIndex(np.concatenate([_bar_stamps(day).values for day in sessions]))
    df = pd.concat(frames, ignore_index=True)
    df.index = idx
    df.index.name = "timestamp"
    return df


def build(out: Path) -> list[Path]:
    sessions = _sessions(N_SESSIONS)
    written: list[Path] = []
    out.mkdir(parents=True, exist_ok=True)

    for symbol, (underlying, level, sigma) in CONTRACTS.items():
        if underlying != "GOLD":
            df = _symbol_frame(underlying, level, sigma, symbol, sessions)
        elif symbol == "GOLD27JAN":
            df = _symbol_frame(underlying, level, sigma, symbol, sessions[:ROLL_TO])
        else:  # GOLD27FEB: carries the remaining sessions at the Feb carry
            df = _symbol_frame(underlying, level, sigma, symbol, sessions[ROLL_FROM:])
            px = ["open", "high", "low", "close"]
            df[px] = df[px] * (1.0 + CARRY_PCT)
        path = out / f"{symbol}.csv"
        df.to_csv(path, float_format="%.4f")
        written.append(path)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "mcx")
    args = ap.parse_args()
    for p in build(args.out):
        n = sum(1 for _ in open(p, encoding="utf-8")) - 1
        print(f"{p.name:<20} {n} bars")
    print("\nNot market data. See tests/fixtures/mcx/README.md.")


if __name__ == "__main__":
    main()
