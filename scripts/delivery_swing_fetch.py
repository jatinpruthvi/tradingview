"""Fetch daily bars for the delivery-swing survivor universe.

Yahoo's v8 chart endpoint serves ~10 years of daily bars, which is the only way
to get 2021 history here: the NSE cache in ``data/cache`` is capped at 1,200 bars
(2022-01 onward). Writes one parquet per symbol under
``data/cache/delivery_swing/`` so the study can be rerun without hammering the
endpoint.

    PYTHONPATH=src .venv/Scripts/python.exe scripts/delivery_swing_fetch.py

Then:

    PYTHONPATH=src .venv/Scripts/python.exe scripts/delivery_swing_study.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tvlab.data.nse import YahooChartSource  # noqa: E402

WATCHLIST = ROOT / "data" / "watchlists" / "nifty500_delivery_weekly.json"
OUT = ROOT / "data" / "cache" / "delivery_swing"
START, END = "2021-01-01", "2026-11-30"


def fetch_one(src: YahooChartSource, symbol: str) -> tuple[str, int, str]:
    dst = OUT / f"{symbol}.parquet"
    if dst.exists():
        try:
            df = pd.read_parquet(dst)
            if len(df) > 500:
                return symbol, len(df), "cached"
        except Exception:  # noqa: BLE001 - a corrupt file is refetched
            pass
    last = ""
    for attempt in range(3):
        try:
            df = src.fetch_ohlcv(symbol, "1d", start=START, end=END)
            if len(df) < 500:
                return symbol, len(df), "short"
            df.to_parquet(dst)
            return symbol, len(df), "ok"
        except Exception as exc:  # noqa: BLE001 - one bad ticker must not stop the pull
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (attempt + 1))
    return symbol, 0, last[:120]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    wl = json.loads(WATCHLIST.read_text())
    rows = wl["passed"]
    names = [r["symbol"] for r in rows]
    print(f"watchlist {wl['as_of_date']}: {len(names)} survivors, "
          f"{len({r['sector'] for r in rows})} sectors")
    src = YahooChartSource(market="indian_equities")
    results = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(fetch_one, src, n): n for n in names}
        for i, fut in enumerate(as_completed(futs), 1):
            sym, n, status = fut.result()
            results.append((sym, n, status))
            if status not in ("ok", "cached") or i % 25 == 0:
                print(f"  [{i}/{len(names)}] {sym}: {status} ({n} bars)")
    df = pd.DataFrame(results, columns=["symbol", "bars", "status"])
    df.to_csv(OUT / "fetch_status.csv", index=False)
    ok = df[df["bars"] >= 500]
    print(f"\nfetched {len(ok)}/{len(names)} with >=500 bars; "
          f"bar counts {ok['bars'].min()}..{ok['bars'].max()}")
    print(df["status"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
