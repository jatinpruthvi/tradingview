"""Walk-forward validation of the implemented option-buying improvements.

Why this exists
---------------
The S1-S8 improvements in ``docs/OPTION_SUGGESTION_TRACKER.md`` were added as
default-off flags so every prior baseline stayed comparable. A flag existing is
not evidence that it helps. This harness runs each variant through
``run_option_walk_forward`` on cached REAL NSE 5m bars, one config per run, so the
reported curve is that fixed config's stitched out-of-sample performance (nothing
is fitted on the same data it is scored on). The full variant set is charged in
the pooled deflated-Sharpe trial count.

Data
----
The longest cached ``*_5m_nse_*.parquet`` per symbol is the execution frame; the
longest cached daily frame (``*_1d_nse_*`` or ``*_1d_yahoo_chart_*``) is the native
HTF bias for ORB's ``use_bias`` trend filter. No network is touched. The current
cache covers 2026-10-05 .. 2026-12-03 (~40 sessions), so the OOS tail is short and
the numbers are a screen, not proof.

Usage::

    .venv/Scripts/python.exe scripts/validate_option_improvements.py
    .venv/Scripts/python.exe scripts/validate_option_improvements.py --worst
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from tvlab.backtest.metrics import full_report
from tvlab.backtest.option_costs import resolve_lot_size
from tvlab.backtest.options_sim import OptionSimConfig, default_option_sweep
from tvlab.backtest.walkforward import run_option_walk_forward
from tvlab.config import load_config
from tvlab.data.base import bars_per_year
from tvlab.data.store import DataStore

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"

#: Keep in step with scripts/fetch_option_validation_data.py: the same 20 liquid
#: F&O names, so a fetch followed by this script is one controlled sample.
DEFAULT_SYMBOLS = (
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "SBIN.NS", "ITC.NS", "BHARTIARTL.NS", "KOTAKBANK.NS", "LT.NS",
    "TMPV.NS", "BAJFINANCE.NS", "AXISBANK.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "HCLTECH.NS", "WIPRO.NS", "ASIANPAINT.NS", "TATASTEEL.NS",
)
VARIANTS = (
    "itm65_7dte_60m",
    "itm65_7dte_eod",
    "itm65_dyn_dte_eod",
    "itm65_moneyness_stop_eod",
    "itm65_rv_pctile_eod",
    "itm65_vol_size_eod",
    "itm65_tod_cutoff_eod",
    "itm65_tod_1100_eod",
    "itm65_tod_1030_eod",
    "itm65_stop_worst_fill_eod",
    "itm65_stop_bounds_eod",
    "itm65_rv_dyn_dte_eod",
    "itm65_otm30_spread_eod",
    "itm65_otm30_rv_spread_eod",
)
SURVIVORS = (
    "itm65_7dte_eod",
    "itm65_dyn_dte_eod",
    "itm65_rv_pctile_eod",
    "itm65_vol_size_eod",
    "itm65_tod_1100_eod",
    "itm65_rv_dyn_dte_eod",
    "itm65_otm30_spread_eod",
    "itm65_otm30_rv_spread_eod",
)


def _best_exec_cache(symbol: str) -> Optional[Path]:
    """Most recent NSE 5m frame for ``symbol`` (Yahoo only as a fallback).

    Mixing vendors across symbols is not a controlled comparison: Yahoo and NSE
    disagree on bar construction and the cached windows differ by days. Prefer
    the official NSE pull; within it, take the frame that reaches furthest
    forward (the series is a rolling pull, so more bars usually means later end).
    """
    stem = symbol.replace(".NS", "")
    for pat in (f"{stem}_NS_5m_nse_*.parquet", f"{stem}_5m_nse_*.parquet",
                f"{stem}_NS_5m_yahoo_chart_*.parquet", f"{stem}_5m_yahoo_chart_*.parquet"):
        candidates: List[tuple[pd.Timestamp, int, Path]] = []
        for p in CACHE.glob(pat):
            try:
                df = pd.read_parquet(p)
            except Exception:  # noqa: BLE001 - an unreadable cache file is just skipped
                continue
            if len(df) >= 1000:
                candidates.append((df.index.max(), len(df), p))
        if candidates:
            return max(candidates, key=lambda c: (c[0], c[1]))[2]
    return None


def _best_daily_cache(symbol: str) -> Optional[Path]:
    """Longest daily history for ``symbol``: the 50-EMA needs the warmup."""
    stem = symbol.replace(".NS", "")
    best: Optional[tuple[int, Path]] = None
    for pat in (f"{stem}_NS_1d_nse_*.parquet", f"{stem}_1d_nse_*.parquet",
                f"{stem}_NS_1d_yahoo_chart_*.parquet", f"{stem}_1d_yahoo_chart_*.parquet"):
        for p in CACHE.glob(pat):
            try:
                n = len(pd.read_parquet(p))
            except Exception:  # noqa: BLE001 - an unreadable cache file is just skipped
                continue
            if best is None or n > best[0]:
                best = (n, p)
    return best[1] if best else None


def _frames(symbol: str) -> Optional[tuple[pd.DataFrame, pd.DataFrame]]:
    exec_p = _best_exec_cache(symbol)
    daily_p = _best_daily_cache(symbol)
    if exec_p is None or daily_p is None:
        return None
    df = pd.read_parquet(exec_p).sort_index()
    bias = pd.read_parquet(daily_p).sort_index()
    return df, bias


def _cfg():
    return load_config(
        "indian_equities", "intraday",
        config_path=ROOT / "config" / "presets" / "indian_orb_mis.yaml",
        overrides={
            "backtest.initial_capital": 500_000.0,
            "risk.risk_per_trade": 0.02,
            # A fixed config is not fitted, so more OOS is strictly better here;
            # 40% train still clears the 500-bar minimum on the cached sample.
            "walk_forward.n_splits": 5,
            "walk_forward.train_pct": 0.4,
            "walk_forward.min_train_bars": 500,
            "walk_forward.min_test_bars": 150,
        },
    )


def _pooled(members: Dict[str, tuple[pd.Series, pd.DataFrame]], cfg, n_trials: int) -> dict:
    """Equal-weight stitched portfolio across symbols, like ``run_option_study``."""
    init_cap = float(cfg.backtest.initial_capital)
    bpy = bars_per_year(cfg.timeframe.execution, cfg.universe.market)
    curves = [(eq / init_cap) * (init_cap / len(members)) for eq, _ in members.values()]
    idx = curves[0].index
    for c in curves[1:]:
        idx = idx.union(c.index)
    aligned = [c.reindex(idx).ffill().bfill() for c in curves]
    port = aligned[0]
    for c in aligned[1:]:
        port = port.add(c)
    trades = [tr for _, tr in members.values() if len(tr)]
    pt = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    m = full_report(port, pt, periods_per_year=bpy, n_trials=n_trials,
                    initial_capital=init_cap)
    return {
        "return_pct": round(float(m.get("total_return_pct") or 0.0), 2),
        "dsr": round(float((m.get("deflated_sharpe") or {}).get("dsr") or 0.0), 3),
        "profit_factor": round(float(m.get("profit_factor") or 0.0), 2),
        "avg_r": round(float(m.get("avg_r") or 0.0), 2),
        "max_dd_pct": round(float(m.get("max_drawdown_pct") or 0.0), 2),
        "n_trades": int(m.get("n_trades") or 0),
        "win_rate": round(float(m.get("win_rate") or 0.0), 1),
        "delta_pnl": round(float(pt["delta_pnl"].sum()), 0) if (not pt.empty and "delta_pnl" in pt) else 0.0,
        "gamma_pnl": round(float(pt["gamma_pnl"].sum()), 0) if (not pt.empty and "gamma_pnl" in pt) else 0.0,
        "theta_pnl": round(float(pt["theta_pnl"].sum()), 0) if (not pt.empty and "theta_pnl" in pt) else 0.0,
        "cost_drag": round(float(pt["cost_drag"].sum()), 0) if (not pt.empty and "cost_drag" in pt) else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    ap.add_argument("--worst", action="store_true",
                    help="also run the survivors under premium_stop_fill='worst'")
    ap.add_argument("--rupee", action="store_true",
                    help="apply Indian statutory rupee costs and NSE lot sizes to every variant")
    ap.add_argument("--source", default=None,
                    help="optional DataStore source (e.g. 'dhan' or 'csv') instead of local cache")
    ap.add_argument("--csv-root", default=None,
                    help="optional data.csv_root directory when --source csv")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "option_wf_validation.csv")
    args = ap.parse_args()

    cfg = _cfg()
    if args.csv_root:
        cfg = cfg.merge({"data.csv_root": str(args.csv_root)})
    store = DataStore(cfg) if args.source else None
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    lookup = {c.name: c for c in default_option_sweep()}
    configs: List[OptionSimConfig] = [lookup[n] for n in VARIANTS]
    if args.worst:
        configs += [replace(lookup[n], name=f"{n}__worst", premium_stop_fill="worst")
                    for n in SURVIVORS]
    if args.rupee:
        configs = [replace(c, use_rupee_costs=True) for c in configs]

    per_sym: Dict[str, Dict[str, dict]] = {}
    for sym in symbols:
        if store is not None:
            try:
                df = store.ohlcv(sym, cfg.timeframe.execution, source=args.source)
                bias = store.bias_frame(sym, source=args.source)
            except Exception as exc:  # noqa: BLE001
                print(f"[skip] {sym}: {type(exc).__name__}: {exc}", flush=True)
                continue
        else:
            frames = _frames(sym)
            if frames is None:
                print(f"[skip] {sym}: no cached 5m + 1d pair under {CACHE}", flush=True)
                continue
            df, bias = frames
        lot_map = {sym: resolve_lot_size(sym)} if args.rupee else None
        per_sym[sym] = {}
        for ocfg in configs:
            wf = run_option_walk_forward(cfg, sym, df, bias=bias, configs=[ocfg], lot_map=lot_map)
            per_sym[sym][ocfg.name] = {
                "equity": wf.oos_equity,
                "trades": wf.oos_trades,
                "windows": [x.test_metrics.get("total_return_pct", 0.0) for x in wf.windows],
            }
        print(f"{sym}: {len(df)} bars, {len(bias)} daily bias bars", flush=True)

    if not per_sym:
        raise SystemExit("no usable cached symbols; nothing to validate")

    rows = []
    for ocfg in configs:
        members = {sym: (per_sym[sym][ocfg.name]["equity"], per_sym[sym][ocfg.name]["trades"])
                   for sym in per_sym}
        rows.append({"config": ocfg.name, **_pooled(members, cfg, n_trials=len(configs))})
    table = pd.DataFrame(rows).sort_values("return_pct", ascending=False)
    print("\n=== Pooled out-of-sample option walk-forward (fixed config per run) ===")
    print(table.to_string(index=False))

    base_name = "itm65_7dte_eod"
    if base_name in per_sym[next(iter(per_sym))]:
        print(f"\n=== per-window OOS return vs {base_name} (better/same/worse) ===")
        for name in VARIANTS:
            if name == base_name:
                continue
            better = same = worse = 0
            for sym in per_sym:
                if name not in per_sym[sym]:
                    continue
                vw = per_sym[sym][name]["windows"]
                bw = per_sym[sym][base_name]["windows"]
                for v, b in zip(vw, bw):
                    # 0.05pp: smaller deltas are sizing rounding (e.g. the
                    # moneyness-aware stop changes the premium budget slightly
                    # even when the exit ticket is unchanged), not a regime win.
                    if v > b + 0.05:
                        better += 1
                    elif v < b - 0.05:
                        worse += 1
                    else:
                        same += 1
            total = better + same + worse
            if total:
                print(f"{name:28s} better={better:2d} same={same:2d} worse={worse:2d} of {total}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
