"""Fetch and cache the NSE data needed by the option walk-forward validation.

Why this exists
---------------
``scripts/validate_option_improvements.py`` reads whatever is already cached. A
five-name, six-week sample is too thin to promote an option config on, so this
script widens the universe deliberately and reproducibly: the same 5m window for
every name (Yahoo serves at most ~60 days of 5m), plus enough daily history for
ORB's 50-EMA/ADX bias filter to be warm before the window starts.

The ``nse`` source delegates OHLCV history to Yahoo's chart endpoint; the bars
are real, but the vendor cap is why the intraday window cannot simply be made
longer. Fetching is cached through :class:`~tvlab.data.store.DataStore`, so a
rerun is cheap and a failed name does not poison the others.

Usage::

    .venv/Scripts/python.exe scripts/fetch_option_validation_data.py
    .venv/Scripts/python.exe scripts/fetch_option_validation_data.py --symbols TCS.NS,INFY.NS
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import time
from pathlib import Path
from typing import List, Optional

from tvlab.config import load_config
from tvlab.data.store import DataStore

ROOT = Path(__file__).resolve().parents[1]

#: Liquid NSE F&O underlyings, including the market preset's 12 names. The list
#: is fixed in code so two runs validate the same universe; pass ``--symbols`` to
#: override it for an ad-hoc check.
DEFAULT_SYMBOLS: tuple[str, ...] = (
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "SBIN.NS", "ITC.NS", "BHARTIARTL.NS", "KOTAKBANK.NS", "LT.NS",
    "TMPV.NS", "BAJFINANCE.NS", "AXISBANK.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "HCLTECH.NS", "WIPRO.NS", "ASIANPAINT.NS", "TATASTEEL.NS",
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS),
                    help="comma-separated Yahoo/NSE symbols (default: 20 liquid F&O names)")
    ap.add_argument("--start", default="2026-10-05",
                    help="first 5m session to request (Yahoo caps 5m at ~60 days)")
    ap.add_argument("--daily-start", default="2020-01-01",
                    help="first daily bar; the 50-EMA needs a long warmup")
    ap.add_argument("--pause", type=float, default=0.5,
                    help="seconds between symbols, to stay polite to the vendor")
    ap.add_argument("--retries", type=int, default=2,
                    help="retry a failed symbol with a one-day-shorter 5m window")
    args = ap.parse_args()

    symbols: List[str] = [s.strip() for s in args.symbols.split(",") if s.strip()]
    cfg = load_config("indian_equities", "intraday")
    store = DataStore(cfg)

    failures: List[str] = []
    for i, sym in enumerate(symbols, 1):
        last_exc: Optional[Exception] = None
        for attempt in range(max(args.retries, 0) + 1):
            # Yahoo rejects a 5m request that spans its full 60-day boundary with
            # an HTTP 422 for some symbols; stepping the start forward one day
            # keeps the request inside the cap without changing the end.
            start = (date.fromisoformat(args.start) + timedelta(days=attempt)).isoformat()
            try:
                df = store.ohlcv(sym, "5m", start=start, source="nse")
                daily = store.ohlcv(sym, "1d", start=args.daily_start, source="nse")
                note = "" if attempt == 0 else f" (retried start={start})"
                print(f"[{i:2d}/{len(symbols)}] {sym:16s} 5m={len(df):4d} "
                      f"({df.index.min():%Y-%m-%d}..{df.index.max():%Y-%m-%d}) "
                      f"1d={len(daily):4d}{note}", flush=True)
                last_exc = None
                break
            except Exception as exc:  # noqa: BLE001 - one bad symbol must not stop the pull
                last_exc = exc
                if attempt < args.retries:
                    print(f"[{i:2d}/{len(symbols)}] {sym:16s} retry "
                          f"{attempt + 1}/{args.retries} with start={start}", flush=True)
                    time.sleep(max(1.0, float(args.pause) * 2))
        if last_exc is not None:
            failures.append(sym)
            print(f"[{i:2d}/{len(symbols)}] {sym:16s} FAILED: "
                  f"{type(last_exc).__name__}: {last_exc}", flush=True)
        if i < len(symbols) and args.pause > 0:
            time.sleep(float(args.pause))

    print(f"\nfetched {len(symbols) - len(failures)}/{len(symbols)} symbols into "
          f"{ROOT / 'data' / 'cache'}")
    if failures:
        print("failed: " + ", ".join(failures))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
