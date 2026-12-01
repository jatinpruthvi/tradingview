"""A/B harness: run the NSE option sweep on one fixed set of bars and dump it.

Purpose
-------
Adding a market must not move the results of the market that already existed. The
only way to say that with evidence is to run the same option study on the same
bars through two source trees and compare the numbers.

The bars come from ``data/cache`` (real NSE 5m series pulled by earlier runs), are
exported once to plain CSV, and are then read with ``--data-source csv`` by both
trees - so the input cannot differ between them, no network is involved, and the
comparison isolates code.

Usage - identical arguments, different ``PYTHONPATH``::

    .venv/Scripts/python.exe scripts/ab_option_isolation.py --out output/ab/post.json
    PYTHONPATH=output/pre_mcx/src \\
        .venv/Scripts/python.exe scripts/ab_option_isolation.py --out output/ab/pre.json

``--out`` is written with full float precision so a diff is exact rather than
rounded-away.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def export_bars(cache: Path, bars: Path) -> list[str]:
    """Copy the cached NSE 5m series out as ``<SYMBOL>.csv``; return the symbols."""
    bars.mkdir(parents=True, exist_ok=True)
    best: dict[str, tuple[int, Path]] = {}
    for p in sorted(cache.glob("*_5m_nse_*.parquet")):
        stem = p.name.split("_5m_")[0]
        symbol = f"{stem[:-3]}.NS" if stem.endswith("_NS") else stem
        try:
            n = len(pd.read_parquet(p))
        except Exception:  # noqa: BLE001 - an unreadable cache file is just skipped
            continue
        if n < 1000:                      # too short to signal on
            continue
        if symbol not in best or n > best[symbol][0]:
            best[symbol] = (n, p)
    for symbol, (_n, p) in sorted(best.items()):
        df = pd.read_parquet(p)
        df.index.name = "timestamp"
        df.to_csv(bars / f"{symbol.replace('.', '_')}.csv", float_format="%.8f")
    return sorted(best)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bars", type=Path, default=ROOT / "output" / "ab" / "bars")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "ab" / "run.json")
    ap.add_argument("--limit", type=int, default=6, help="how many symbols to run")
    ap.add_argument("--allocation", default="equal",
                    help="allocation scheme for --mode study; inverse_vol is the "
                         "one path that reads periods_per_year")
    ap.add_argument("--mode", choices=("options", "study"), default="options",
                    help="options = the option-buying sweep; study = the ORB "
                         "backtest whose allocation reads cfg.periods_per_year()")
    args = ap.parse_args()

    from tvlab.config import load_config
    from tvlab.data.base import bars_per_year

    syms = export_bars(ROOT / "data" / "cache", args.bars)[: args.limit]
    cfg = load_config(market="indian_equities", style="intraday")
    eff = cfg.merge({"data.source": "csv", "data.csv_root": str(args.bars.resolve())})

    payload: dict = {
        "symbols": syms,
        "mode": args.mode,
        "bars_per_year_5m_india": bars_per_year("5m", "indian_equities"),
        "cfg_periods_per_year": eff.periods_per_year(),
    }

    if args.mode == "options":
        from tvlab.backtest.options_sim import default_option_sweep, run_option_study

        df = run_option_study(eff, symbols=syms, source="csv")
        payload["sweep"] = [c.name for c in default_option_sweep()]
        payload["rows"] = json.loads(df.to_json(orient="records"))
    else:
        from tvlab.pipeline import run_study

        st = run_study(eff, symbols=syms, source="csv", with_benchmark=False,
                       allocation_scheme=args.allocation)
        payload["rows"] = json.loads(st.per_symbol.to_json(orient="records"))
        payload["portfolio"] = {
            k: (st.portfolio_metrics or {}).get(k) for k in (
                "total_return_pct", "sharpe", "n_trades", "total_fees",
                "max_drawdown_pct", "win_rate", "profit_factor", "net_pnl")
        }
        payload["allocation"] = st.allocation
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {args.out} ({len(payload['rows'])} rows x {len(syms)} symbols, "
          f"mode={args.mode})")


if __name__ == "__main__":
    main()
