"""Reproduce the delivery-swing baseline that the preset and daily guide quote.

The claim being tested
----------------------
`config/presets/indian_delivery_swing.yaml` says, for 238 liquid NIFTY 500
fundamental survivors at ~40 bp round-trip cost:

    Design  2021-2024 : +26.2% CAGR, Sharpe 1.08, MTM DD 26.5% (537 trades)
    Hold-out 2025-2026: +20.7% CAGR, Sharpe 1.18, MTM DD 13.7% (216 trades)

The design line does not reproduce (+3.4% CAGR, DD -31.4%); the hold-out line
is within 5 pp net of 40 bp. See the reproduction result below.

No script in the repository produced those numbers. This one implements the
rules the preset describes, as a portfolio rather than 238 independent
single-name backtests:

* weekly fundamental survivors from `data/watchlists/nifty500_delivery_weekly.json`
  (today's snapshot - the survivorship bias is stated in the report);
* DONCHIAN_20 (20d high, 2x ATR stop, 2.5R target, 25d max hold, close > EMA50)
  gated by RS top 20% (125d-to-5d return, shifted one session) and breadth >= 45%
  (share of the universe above EMA50, shifted one session);
* SMC_SWEEP (liquidity sweep + BOS/CHoCH, 1.8x ATR stop, 2.5R target, 30d max
  hold), active in every breadth regime;
* next-open entry, no chase above +1.5% over the signal close;
* max 8 slots, max 2 per sector, equal 12.5% of current equity per slot;
* 20 bp per side (40 bp round trip), gap-aware stops, pessimistic intrabar order;
* design 2021-2024 and hold-out 2025-2026 reported separately, capital reset.

Where the claim is silent, the choice is written down here and in the report:
ranking by RS (then Donchian before SMC), compounding 12.5% slots (a fixed-slot
variant is reported as a sensitivity), and no same-bar re-entry after an exit.

    PYTHONPATH=src .venv/Scripts/python.exe scripts/delivery_swing_study.py

Bars are fetched once into `data/cache/delivery_swing/` by
`scripts/delivery_swing_fetch.py` (Yahoo daily, adjusted). The NSE cache is
capped at 1,200 bars, so 2021 is otherwise unavailable.

The reproduction result and its verdict are in
`config/presets/indian_delivery_swing.REPORT.md`. Short version: the hold-out
comes back within 5 pp of the claim net of the full 40 bp stack, the design window
does not (+3.4% vs +26.2% CAGR) even at zero cost, and the preset's own kill
criterion therefore fails.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tvlab.data.nse import YahooChartSource  # noqa: E402
from tvlab.indicators.technical import ema  # noqa: E402
from tvlab.strategy import get  # noqa: E402

WATCHLIST = ROOT / "data" / "watchlists" / "nifty500_delivery_weekly.json"
BARS = ROOT / "data" / "cache" / "delivery_swing"
OUT = ROOT / "config" / "presets"

DON_PARAMS = dict(donchian_period=20, exit_period=10, atr_period=14,
                  atr_stop_mult=2.0, r_multiple=2.5, trend_ema=50,
                  require_trend_filter=True, max_bars_in_trade=25)
SMC_PARAMS = dict(swing_length=12, atr_period=14, atr_stop_mult=1.8,
                  r_multiple=2.5, bias_ema=50, bias_mode="ema_slope",
                  bias_adx_min=22.0, entry_mode="sweep", max_bars_in_trade=30)

DESIGN = ("2021-01-01", "2024-12-31")
HOLDOUT = ("2025-01-01", "2026-11-30")


# --------------------------------------------------------------------- data
def load_universe(min_bars: int) -> tuple[Dict[str, dict], Dict[str, pd.DataFrame]]:
    wl = json.loads(WATCHLIST.read_text())
    meta = {r["symbol"]: r for r in wl["passed"]}
    bars: Dict[str, pd.DataFrame] = {}
    for sym in meta:
        p = BARS / f"{sym}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        if len(df) < min_bars:
            continue
        idx = df.index.tz_convert("Asia/Kolkata").normalize() if df.index.tz is not None \
            else df.index.normalize()
        df = df.copy()
        df.index = idx.tz_localize(None)
        df.index.name = "date"
        bars[sym] = df.sort_index()
    missing = [s for s in meta if s not in bars]
    if missing:
        print(f"  {len(missing)} survivor(s) excluded for <{min_bars} bars: "
              f"{', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}")
    return meta, bars


def build_panels(bars: Dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    closes = pd.DataFrame({s: df["close"] for s, df in bars.items()}).sort_index()
    mom = closes.shift(5) / closes.shift(125) - 1.0
    rs = (mom.rank(axis=1, pct=True) * 100.0).shift(1)
    breadth = ((closes > ema(closes, 50)).mean(axis=1) * 100.0).shift(1)
    return closes, rs, breadth


def build_signals(bars: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Per-symbol signal frame: Donchian takes precedence when both fire."""
    don = get("donchian_breakout")(DON_PARAMS)
    smc = get("smc_trend")(SMC_PARAMS)
    out: Dict[str, pd.DataFrame] = {}
    for sym, df in bars.items():
        d = don.signals(df)
        s = smc.signals(df)
        frame = pd.DataFrame(index=df.index)
        frame["signal"] = 0.0
        frame["stop"] = np.nan
        frame["target"] = np.nan
        frame["setup"] = ""
        dm = d["signal"].to_numpy() > 0
        sm = s["signal"].to_numpy() > 0
        frame.loc[dm, ["signal", "stop", "target"]] = np.column_stack(
            [np.ones(dm.sum()), d.loc[dm, "stop"].to_numpy(), d.loc[dm, "target"].to_numpy()])
        frame.loc[dm, "setup"] = "DONCHIAN_20"
        only_s = sm & ~dm
        if only_s.any():
            frame.loc[only_s, ["signal", "stop", "target"]] = np.column_stack(
                [np.ones(only_s.sum()), s.loc[only_s, "stop"].to_numpy(),
                 s.loc[only_s, "target"].to_numpy()])
            frame.loc[only_s, "setup"] = "SMC_SWEEP"
        out[sym] = frame
    return out


def candidate_map(signals: Dict[str, pd.DataFrame], rs: pd.DataFrame,
                  breadth: pd.Series) -> Dict[pd.Timestamp, List[dict]]:
    """date -> approved candidates, with the causal gates already applied."""
    out: Dict[pd.Timestamp, List[dict]] = {}
    for sym, frame in signals.items():
        for dt, row in frame[frame["signal"] > 0].iterrows():
            if not (np.isfinite(row["stop"]) and np.isfinite(row["target"])):
                continue
            setup = str(row["setup"])
            r = float(rs.at[dt, sym]) if sym in rs.columns and dt in rs.index else np.nan
            if setup == "DONCHIAN_20":
                if not np.isfinite(r) or r < 80.0:
                    continue
                b = float(breadth.get(dt, np.nan))
                if not np.isfinite(b) or b < 45.0:
                    continue
            out.setdefault(dt, []).append({
                "symbol": sym, "setup": setup, "stop": float(row["stop"]),
                "target": float(row["target"]), "rs": r,
                "setup_rank": 0 if setup == "DONCHIAN_20" else 1,
            })
    for lst in out.values():
        lst.sort(key=lambda c: (-(c["rs"] if np.isfinite(c["rs"]) else -1.0),
                                c["setup_rank"], c["symbol"]))
    return out


# ----------------------------------------------------------------- simulate
def simulate(bars: Dict[str, pd.DataFrame], cands: Dict[pd.Timestamp, List[dict]],
             meta: Dict[str, dict], start: str, end: str, *, capital: float = 100_000.0,
             slots: int = 8, sector_cap: int = 2, cost_bps: float = 40.0,
             max_gap_pct: float = 1.5, size_mode: str = "compound",
             position_pct: float = 0.125) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Portfolio simulation. Returns trades, daily equity, diagnostics."""
    fee = cost_bps / 2.0 / 1e4           # per side
    dates = sorted({d for df in bars.values() for d in df.index})
    dates = [d for d in dates if pd.Timestamp(start) <= d <= pd.Timestamp(end)]
    if not dates:
        raise ValueError(f"no bars between {start} and {end}")
    first = dates[0]
    # last close known at the previous session, for marking positions without a bar today
    last_close: Dict[str, float] = {}
    for sym, df in bars.items():
        pre = df.index[df.index < first]
        if len(pre):
            last_close[sym] = float(df.loc[pre[-1], "close"])

    cash = float(capital)
    positions: Dict[str, dict] = {}
    trades: List[dict] = []
    equity_rows = []
    diag = {"entry_skipped_cash": 0, "entry_skipped_slot": 0, "entry_skipped_gap": 0,
            "entry_skipped_sector": 0, "entry_skipped_price": 0, "signals_seen": 0,
            "entries": 0}

    def close_position(pos: dict, exit_px: float, exit_dt: pd.Timestamp, reason: str) -> None:
        nonlocal cash
        proceeds = pos["shares"] * exit_px
        exit_fee = proceeds * fee
        cash += proceeds - exit_fee
        gross = (exit_px - pos["entry"]) * pos["shares"]
        pnl = gross - exit_fee - pos["entry_fee"]
        risk = pos["entry"] - pos["stop"]
        trades.append({
            "symbol": pos["symbol"], "setup": pos["setup"], "sector": pos["sector"],
            "entry_date": pos["entry_date"], "entry_price": pos["entry"],
            "exit_date": exit_dt, "exit_price": exit_px, "shares": pos["shares"],
            "notional": pos["shares"] * pos["entry"], "pnl": pnl,
            "fees": exit_fee + pos["entry_fee"],
            "return_pct": pnl / (pos["shares"] * pos["entry"]) * 100.0,
            "r_multiple": (exit_px - pos["entry"]) / risk if risk > 0 else np.nan,
            "bars_held": pos["bars_held"], "exit_reason": reason,
            "equity_at_entry": pos["equity_at_entry"],
        })

    prev_equity = float(capital)
    for i, dt in enumerate(dates):
        prev_dt = dates[i - 1] if i > 0 else None
        date = pd.Timestamp(dt)
        cash_prev = cash

        # ---- 1. exits on today's bar -----------------------------------
        for sym in list(positions):
            pos = positions[sym]
            df = bars[sym]
            if date not in df.index:
                continue
            bar = df.loc[date]
            o, h, l, c = (float(bar[k]) for k in ("open", "high", "low", "close"))
            reason = None
            exit_px = np.nan
            if o <= pos["stop"]:
                reason, exit_px = "stop_gap", o
            elif l <= pos["stop"] and h >= pos["target"]:
                reason, exit_px = "stop_loss", pos["stop"]      # pessimistic
            elif l <= pos["stop"]:
                reason, exit_px = "stop_loss", pos["stop"]
            elif h >= pos["target"]:
                reason, exit_px = "take_profit", pos["target"]
            elif pos["bars_held"] + 1 >= pos["max_hold"]:
                reason, exit_px = "time_exit", c
            if reason:
                close_position(pos, exit_px, date, reason)
                del positions[sym]

        # ---- 2. entries at today's open, on yesterday's signals ---------
        held_at_open = set(positions)
        # Cash at the previous close funds the open. Today's exit proceeds are
        # added after entries: using them would be an intraday lookahead when the
        # exit came from a stop that filled later in the session.
        cash_for_entries = cash_prev
        new_today: List[str] = []
        if prev_dt is not None:
            for cand in cands.get(pd.Timestamp(prev_dt), []):
                diag["signals_seen"] += 1
                sym = cand["symbol"]
                if sym in held_at_open or sym in new_today:
                    continue
                if len(positions) + len(new_today) >= slots:
                    diag["entry_skipped_slot"] += 1
                    continue
                sector = str(meta.get(sym, {}).get("sector") or "Unknown")
                sec_n = sum(1 for p in positions.values() if p["sector"] == sector)
                sec_n += sum(1 for s in new_today
                             if str(meta.get(s, {}).get("sector") or "Unknown") == sector)
                if sector_cap and sec_n >= sector_cap:
                    diag["entry_skipped_sector"] += 1
                    continue
                df = bars[sym]
                if date not in df.index:
                    continue
                o = float(df.loc[date, "open"])
                if not np.isfinite(o) or o <= 0:
                    diag["entry_skipped_price"] += 1
                    continue
                ref = float(df.loc[pd.Timestamp(prev_dt), "close"]) if pd.Timestamp(prev_dt) in df.index else np.nan
                if np.isfinite(ref) and o > ref * (1.0 + max_gap_pct / 100.0):
                    diag["entry_skipped_gap"] += 1
                    continue
                stop, target = cand["stop"], cand["target"]
                if o <= stop or o >= target:
                    diag["entry_skipped_price"] += 1
                    continue
                if size_mode == "compound":
                    notional = prev_equity * position_pct
                else:
                    notional = capital * position_pct
                shares = int(notional // o)
                if shares <= 0:
                    diag["entry_skipped_price"] += 1
                    continue
                if shares * o * (1.0 + fee) > cash_for_entries:
                    shares = int(cash_for_entries // (o * (1.0 + fee)))
                if shares <= 0:
                    diag["entry_skipped_cash"] += 1
                    continue
                entry_fee = shares * o * fee
                cash_for_entries -= shares * o + entry_fee
                pos = {
                    "symbol": sym, "setup": cand["setup"], "sector": sector,
                    "entry_date": date, "entry": o, "shares": shares,
                    "stop": stop, "target": target,
                    "max_hold": 25 if cand["setup"] == "DONCHIAN_20" else 30,
                    "bars_held": 0, "entry_fee": entry_fee,
                    "equity_at_entry": prev_equity,
                }
                positions[sym] = pos
                new_today.append(sym)
                diag["entries"] += 1

                # same-bar stop/target after the open
                h, l = float(df.loc[date, "high"]), float(df.loc[date, "low"])
                reason = exit_px = None
                if l <= stop and h >= target:
                    reason, exit_px = "stop_loss", stop
                elif l <= stop:
                    reason, exit_px = "stop_loss", stop
                elif h >= target:
                    reason, exit_px = "take_profit", target
                if reason:
                    close_position(pos, exit_px, date, reason)
                    del positions[sym]
                    new_today.remove(sym)

        # Keep the exit proceeds that `close_position` already added, and apply
        # only the entry spend from the open-cash budget.
        cash += cash_for_entries - cash_prev

        # ---- 3. mark to market and age the book -------------------------
        mtm = 0.0
        for sym, pos in positions.items():
            df = bars[sym]
            if date in df.index:
                last_close[sym] = float(df.loc[date, "close"])
            mtm += pos["shares"] * last_close.get(sym, pos["entry"])
            if date in df.index and pos["entry_date"] != date:
                pos["bars_held"] += 1
        equity = cash + mtm
        equity_rows.append({"date": date, "equity": equity, "cash": cash,
                            "positions": len(positions)})
        prev_equity = equity

    # ---- force-close at the last close ----------------------------------
    last_dt = pd.Timestamp(dates[-1])
    for sym in list(positions):
        pos = positions[sym]
        px = last_close.get(sym, pos["entry"])
        close_position(pos, px, last_dt, "end_of_data")
        del positions[sym]
    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_rows).set_index("date")
    # The forced closes happen after the last mark-to-market row, so without
    # this the curve and the trade table disagree by the final open positions.
    if not equity_df.empty:
        equity_df.at[last_dt, "equity"] = cash
        equity_df.at[last_dt, "cash"] = cash
        equity_df.at[last_dt, "positions"] = 0
    return trades_df, equity_df, diag


# ------------------------------------------------------------------ metrics
def metrics(trades: pd.DataFrame, equity: pd.Series, capital: float) -> dict:
    if equity.empty:
        return {}
    total = equity.iloc[-1] / capital - 1.0
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    cagr = (equity.iloc[-1] / capital) ** (1.0 / years) - 1.0 if equity.iloc[-1] > 0 else np.nan
    dd = float((equity / equity.cummax() - 1.0).min())
    r = equity.pct_change().dropna()
    sharpe = float(r.mean() / r.std() * math.sqrt(252)) if len(r) > 2 and r.std() > 0 else np.nan
    pnl = trades["pnl"].to_numpy() if len(trades) else np.array([])
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    return {
        "total_return_pct": round(total * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "max_dd_pct": round(dd * 100, 2),
        "sharpe": round(sharpe, 2) if np.isfinite(sharpe) else None,
        "trades": int(len(trades)),
        "win_rate": round(float((pnl > 0).mean()) * 100, 1) if len(pnl) else None,
        "profit_factor": round(float(wins.sum() / -losses.sum()), 2)
        if len(losses) and losses.sum() < 0 else None,
        "avg_r": round(float(trades["r_multiple"].mean()), 2) if len(trades) else None,
        "avg_bars_held": round(float(trades["bars_held"].mean()), 1) if len(trades) else None,
    }


def exposure(equity: pd.DataFrame) -> float:
    return round(float((equity["positions"] > 0).mean()) * 100, 1)


def run_window(label: str, bars, cands, meta, window, args) -> dict:
    start, end = window
    trades, eq_df, diag = simulate(
        bars, cands, meta, start, end, capital=args.capital, slots=args.slots,
        sector_cap=args.sector_cap, cost_bps=args.cost_bps, max_gap_pct=args.max_gap,
        size_mode=args.size_mode, position_pct=1.0 / args.slots,
    )
    m = metrics(trades, eq_df["equity"], args.capital)
    # The curve and the trade table must agree: capital + realised P&L is the
    # final equity. If they do not, one of the two is lying to the report.
    final = float(eq_df["equity"].iloc[-1])
    realised = float(trades["pnl"].sum()) if len(trades) else 0.0
    if abs(realised + args.capital - final) > 1.0:
        raise AssertionError(
            f"{label}: capital + pnl ({realised + args.capital:,.2f}) != "
            f"final equity ({final:,.2f})")
    m["window"] = label
    m["exposure_pct"] = exposure(eq_df)
    m["start"] = str(eq_df.index.min().date())
    m["end"] = str(eq_df.index.max().date())
    print(f"\n{label} {m['start']}..{m['end']}: "
          f"total {m['total_return_pct']:+.1f}%  CAGR {m['cagr_pct']:+.1f}%  "
          f"DD {m['max_dd_pct']:.1f}%  Sharpe {m['sharpe']}  "
          f"trades {m['trades']}  win {m['win_rate']}%  PF {m['profit_factor']}  "
          f"avgR {m['avg_r']}  exposure {m['exposure_pct']}%")
    print(f"  entries {diag['entries']} | skipped: slot {diag['entry_skipped_slot']}, "
          f"sector {diag['entry_skipped_sector']}, gap {diag['entry_skipped_gap']}, "
          f"cash {diag['entry_skipped_cash']}, price {diag['entry_skipped_price']}")
    if len(trades):
        print("  by setup: " + ", ".join(
            f"{k}: n={len(g)} avgR {g['r_multiple'].mean():+.2f}"
            for k, g in trades.groupby("setup")))
        print("  by exit: " + ", ".join(
            f"{k}: n={len(g)} pnl {g['pnl'].sum():+,.0f}"
            for k, g in trades.groupby("exit_reason")))
    trades = trades.copy()
    trades["window"] = label
    eq_out = eq_df.copy()
    eq_out["window"] = label
    return {"metrics": m, "trades": trades, "equity": eq_out, "diag": diag}


def benchmark(window) -> dict:
    try:
        src = YahooChartSource(market="indian_equities")
        df = src.fetch_ohlcv("^NSEI", "1d", start=window[0], end=window[1])
        idx = df.index.tz_convert("Asia/Kolkata").normalize().tz_localize(None) \
            if df.index.tz is not None else df.index.normalize()
        eq = pd.Series(df["close"].to_numpy(), index=idx).sort_index()
        total = eq.iloc[-1] / eq.iloc[0] - 1.0
        years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
        return {"name": "^NSEI", "total_return_pct": round(total * 100, 2),
                "cagr_pct": round(((1 + total) ** (1 / years) - 1) * 100, 2),
                "max_dd_pct": round(float((eq / eq.cummax() - 1).min()) * 100, 2),
                "start": str(eq.index.min().date()), "end": str(eq.index.max().date())}
    except Exception as exc:  # noqa: BLE001 - the benchmark is context, not the test
        return {"error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--min-bars", type=int, default=1400)
    ap.add_argument("--capital", type=float, default=100_000.0)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--sector-cap", type=int, default=2)
    ap.add_argument("--cost-bps", type=float, default=40.0)
    ap.add_argument("--max-gap", type=float, default=1.5)
    ap.add_argument("--size-mode", choices=("compound", "fixed"), default="compound")
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    if not BARS.exists() or not any(BARS.glob("*.parquet")):
        print(f"no bars in {BARS}. Run output/delivery_swing/fetch_bars.py first.")
        return 2
    meta, bars = load_universe(args.min_bars)
    if len(bars) < 50:
        print(f"only {len(bars)} symbols with enough bars")
        return 2
    print(f"universe: {len(bars)} survivors with >= {args.min_bars} bars "
          f"({len({m.get('sector') for m in meta.values()})} sectors)")
    closes, rs, breadth = build_panels(bars)
    signals = build_signals(bars)
    cands = candidate_map(signals, rs, breadth)
    print(f"candidate signals on {len(cands)} sessions; "
          f"{sum(len(v) for v in cands.values())} approved")

    design = run_window("design", bars, cands, meta, DESIGN, args)
    hold = run_window("holdout", bars, cands, meta, HOLDOUT, args)
    bench = {"design": benchmark(DESIGN), "holdout": benchmark(HOLDOUT)}
    print(f"\nbenchmark: design {bench['design']} | holdout {bench['holdout']}")

    trades = pd.concat([design["trades"], hold["trades"]], ignore_index=True)
    equity = pd.concat([design["equity"], hold["equity"]])
    summary = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "source": "Yahoo daily adjusted (data/cache/delivery_swing)",
        "universe": {"watchlist": str(WATCHLIST.relative_to(ROOT)),
                     "as_of": json.loads(WATCHLIST.read_text())["as_of_date"],
                     "symbols": len(bars), "min_bars": args.min_bars},
        "parameters": {"slots": args.slots, "sector_cap": args.sector_cap,
                       "cost_bps_rt": args.cost_bps, "max_gap_pct": args.max_gap,
                       "size_mode": args.size_mode, "capital": args.capital},
        "design": design["metrics"], "holdout": hold["metrics"],
        "benchmark": bench,
    }
    print("\n" + json.dumps(summary, indent=2))
    if args.no_write:
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    trades.to_csv(args.out_dir / "indian_delivery_swing.trades.csv", index=False)
    equity.to_csv(args.out_dir / "indian_delivery_swing.equity.csv")
    (args.out_dir / "indian_delivery_swing.summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(f"wrote trades, equity and summary to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
