"""BTST screen: buy the closing print, sell the next open, on NSE cash bars.

One rule, 16 liquid names, the NSE 5m cache's 33 complete sessions, run twice:
once at the cash-delivery cost stack (~26 bp) and once at the stock-futures
stack (~3 bp). The second run is the interesting one - it answers whether the
signal is worth anything before the STT bill decides the answer.

Each name is its own account at 100% notional per trade, so the rows are
comparable and the allocator's weight does not hide a second position cap. The
risk governor is deliberately neutral here (no daily-loss gate, no drawdown
throttle): this run measures the signal, not a book-management policy. The
presets keep the governor on for live use.

Writes output/btst_screen/{btst_screen.csv,aggregates.json,conditional.json}.

    PYTHONPATH=src .venv/Scripts/python.exe scripts/btst_screen.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import orb_screen as S  # noqa: E402  (shares the cache loader and session filter)

OUT = ROOT / "output" / "btst_screen"
#: A cached or fixture series is never a committed artifact in this repo, so this
#: CSV is not tracked. docs/BTST.md carries the numbers; both JSONs stay in output.
CSV_OUT = OUT / "btst_screen.csv"
IST = "Asia/Kolkata"

#: The two ways to hold a stock overnight. Values are per side, in bps, and are
#: decomposed in the preset headers. `fee_bps` is everything statutory plus
#: brokerage; slippage is separate because it is not a schedule.
REGIMES = {
    "cash delivery": dict(preset="indian_btst_delivery.yaml", fee_bps=13.0, slip_bps=2.5),
    "stock futures": dict(preset="indian_btst_futures.yaml", fee_bps=1.6, slip_bps=2.5),
}


# ------------------------------------------------------------------- plumbing
def build_cfg(preset: str, bars_dir: Path, *, fee_bps: float, slip_bps: float):
    """Load a preset and point it at the exported CSVs, with a neutral governor."""
    from tvlab.config import load_config

    cfg = load_config(market="indian_equities", style="intraday",
                      config_path=ROOT / "config" / "presets" / preset)
    if cfg.strategy.name != "buy_today_sell_tomorrow":
        raise SystemExit(f"{preset} loaded as {cfg.strategy.name!r}, not the BTST strategy")
    cfg = cfg.merge({"data.source": "csv", "data.csv_root": str(bars_dir)})
    cfg = replace(cfg, costs=replace(cfg.costs, fee_bps=fee_bps,
                                     slippage_bps=slip_bps))
    cfg = replace(cfg, backtest=replace(cfg.backtest, max_bars_in_trade=None))
    # isolate the signal: constant notional, no daily gate, no DD throttle
    cfg = replace(cfg, risk=replace(
        cfg.risk, max_position_pct=1.0, max_leverage=1.0,
        daily_loss_limit_pct=1.0, max_drawdown_pct=1.0, dd_throttle_start=1.0,
        max_open_positions=64, max_correlated_positions=64,
    ))
    return cfg


def run_one(cfg, symbol: str) -> pd.DataFrame:
    from tvlab.pipeline import run_study

    study = run_study(cfg, symbols=[symbol], source="csv", with_benchmark=False)
    return (study.portfolio_trades if study.portfolio_trades is not None
            else pd.DataFrame())


def stats(trades: pd.DataFrame, cfg, init: float) -> dict:
    """Aggregate the trades whose exit is the rule's next-open exit."""
    if trades.empty:
        return dict(trades=0, forced=0, win_pct=None, net_pct=0.0,
                    gross_pct=0.0, fees_pct=0.0, cost_pct=0.0,
                    net_bp=None, gross_bp=None, dd_pct=None, pf=None)
    forced = int((trades["exit_reason"] != "next_open").sum())
    t = trades[trades["exit_reason"] == "next_open"]
    if t.empty:
        return dict(trades=0, forced=forced, win_pct=None, net_pct=0.0,
                    gross_pct=0.0, fees_pct=0.0, cost_pct=0.0,
                    net_bp=None, gross_bp=None, dd_pct=None, pf=None)
    slip = float(cfg.costs.slippage_bps) / 1e4
    slip_bill = slip * (t["notional"].abs()
                        + (t["units"].abs() * t["exit_price"]))
    pnl = t["pnl"]
    net = float(pnl.sum())
    fees = float(t["fees"].sum())
    gross = net + fees + float(slip_bill.sum())
    notional = t["notional"].abs()
    curve = np.r_[init, init + pnl.cumsum().to_numpy()]
    dd = float((curve / np.maximum.accumulate(curve) - 1.0).min())
    gains = float(pnl[pnl > 0].sum())
    losses = float(-pnl[pnl < 0].sum())
    return dict(
        trades=int(len(t)), forced=forced,
        win_pct=round(100.0 * float((pnl > 0).mean()), 1),
        net_pct=round(100.0 * net / init, 3),
        gross_pct=round(100.0 * gross / init, 3),
        fees_pct=round(100.0 * fees / init, 3),
        cost_pct=round(100.0 * (gross - net) / init, 3),
        net_bp=round(1e4 * float((pnl / notional).mean()), 2),
        gross_bp=round(1e4 * float(((pnl + t["fees"] + slip_bill) / notional).mean()), 2),
        dd_pct=round(100.0 * dd, 2),
        pf=round(gains / losses, 2) if losses > 0 else None,
    )


# --------------------------------------------------------------- conditional
def gaps(frames: Dict[str, pd.DataFrame], sessions) -> pd.DataFrame:
    """The raw close-to-open moves and the two causal gates, per name-day.

    ``day_ret`` is the move from the previous official close to the 15:15 close;
    ``close_pos`` is where that close sits in the day's range so far. The gap is
    the next session's 09:15 open over the closing print.
    """
    rows = []
    for sym, df in frames.items():
        local = df.index.tz_convert(IST)
        tod = local.hour * 60 + local.minute
        day = local.date
        prev_close = None
        for d in sorted(sessions):
            mask = day == d
            s = df[mask]
            t = tod[mask]
            if len(s) < 2:
                continue
            marker = s.iloc[-1]
            rec = dict(sym=sym, day=str(d), actionable=False, day_ret=np.nan,
                       close_pos=np.nan, buy=float(marker["open"]),
                       first_open=float(s["open"].iloc[0]))
            # The strategy acts only on a 15:15 bar; a session whose last real
            # bar is 15:10 offers no decision point. It is still a session for
            # the exit link - an overnight trade entered before it sells into
            # THIS open, not into the next actionable day's open.
            at = np.flatnonzero(t == 15 * 60 + 15)
            if len(at) and int(at[0]) + 1 < len(s):
                j = int(at[0])
                pre = s.iloc[: j + 1]
                hi, lo = float(pre["high"].max()), float(pre["low"].min())
                rec.update(actionable=True,
                           day_ret=(float(pre["close"].iloc[-1]) / prev_close - 1.0
                                    if prev_close else np.nan),
                           close_pos=((float(pre["close"].iloc[-1]) - lo) / (hi - lo)
                                      if hi > lo else np.nan))
            prev_close = float(marker["close"])
            rows.append(rec)
    out = pd.DataFrame(rows).sort_values(["sym", "day"])
    out["sell"] = out.groupby("sym")["first_open"].shift(-1)
    out["gap"] = out["sell"] / out["buy"] - 1.0
    out = out[out["actionable"]].dropna(subset=["day_ret", "sell", "close_pos", "gap"])
    return out


def pooled(raw: Dict[tuple, pd.DataFrame], regime: str, cfg) -> dict:
    """Trade-weighted stats across the names - the per-trade number the doc quotes.

    The per-name percentages are account returns and are averaged over names;
    a per-trade basis-point figure must be weighted by trade, or a name with two
    trades carries the same weight as one with twelve.
    """
    frames = [t[t["exit_reason"] == "next_open"]
              for (r, _s), t in raw.items() if r == regime and not t.empty]
    t = pd.concat([f for f in frames if len(f)], ignore_index=True)
    slip = float(cfg.costs.slippage_bps) / 1e4
    slip_bill = slip * (t["notional"].abs() + t["units"].abs() * t["exit_price"])
    pnl, notional = t["pnl"], t["notional"].abs()
    return dict(
        trades=int(len(t)),
        gross_bp=round(1e4 * float(((pnl + t["fees"] + slip_bill) / notional).mean()), 2),
        net_bp=round(1e4 * float((pnl / notional).mean()), 2),
        win_pct=round(100.0 * float((pnl > 0).mean()), 1),
    )


def conditional(o: pd.DataFrame) -> List[dict]:
    # The day cuts carry the strategy's own blow-off cap, so the ``day >= +1%``
    # row is exactly the trades the backtest took and the two can be reconciled.
    band = lambda lo: (o.day_ret >= lo) & (o.day_ret <= 0.08)  # noqa: E731
    cuts = {
        "all (overnight beta)": np.ones(len(o), bool),
        "day >= +1%": band(0.01),
        "day >= +1.5%": band(0.015),
        "day >= +2%": band(0.02),
        "close in top quartile": o.close_pos >= 0.75,
        "close in bottom quartile": o.close_pos <= 0.25,
        "day >= +1% and close >= mid": band(0.01) & (o.close_pos >= 0.5),
        "day <= -1%": o.day_ret <= -0.01,
    }
    out = []
    for label, mask in cuts.items():
        s = o[mask]
        if len(s) < 10:
            continue
        by_day = s.groupby("day")["gap"].mean()
        t_day = (float(by_day.mean() / (by_day.std() / np.sqrt(len(by_day))))
                 if len(by_day) > 1 and by_day.std() > 0 else 0.0)
        out.append(dict(
            cut=label, n=int(len(s)), days=int(len(by_day)),
            mean_bp=round(1e4 * float(s.gap.mean()), 2),
            median_bp=round(1e4 * float(s.gap.median()), 2),
            win_pct=round(100.0 * float((s.gap > 0).mean()), 1),
            t_day=round(t_day, 2),
            net_cash_bp=round(1e4 * float(s.gap.mean()) - 26.0 - 5.0, 2),
            net_futures_bp=round(1e4 * float(s.gap.mean()) - 3.0 - 5.0, 2),
        ))
    return out


# ---------------------------------------------------------------------- main
def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = S.nse_frames()
    sessions = S._common_sessions(frames, IST, min_bars=70, require_tod=(15, 25))
    frames = {s: S._slice_sessions(df, IST, sessions) for s, df in frames.items()}
    bars_dir = OUT / "bars_nse"
    S._export(frames, bars_dir)
    print(f"names={len(frames)} sessions={len(sessions)} "
          f"{min(sessions)} -> {max(sessions)}", flush=True)

    cond = conditional(gaps(frames, sessions))
    rows: List[dict] = []
    raw: Dict[tuple, pd.DataFrame] = {}
    cfgs = {}
    for regime, meta in REGIMES.items():
        cfg = build_cfg(meta["preset"], bars_dir, fee_bps=meta["fee_bps"],
                        slip_bps=meta["slip_bps"])
        cfgs[regime] = cfg
        init = float(cfg.backtest.initial_capital)
        for sym, df in frames.items():
            trades = run_one(cfg, sym)
            raw[(regime, sym)] = trades
            st = stats(trades, cfg, init)
            rows.append(dict(
                regime=regime, instrument=sym, sessions=len(sessions),
                trades=st["trades"], forced_exits=st["forced"],
                win_pct=st["win_pct"], gross_pct=st["gross_pct"],
                fees_pct=st["fees_pct"], cost_pct=st["cost_pct"],
                net_pct=st["net_pct"], gross_bp=st["gross_bp"],
                net_bp=st["net_bp"], dd_pct=st["dd_pct"], pf=st["pf"],
                bh_pct=round(S._bh(df, 1.0), 3),
            ))
        sub = [r for r in rows if r["regime"] == regime]
        print(f"{regime:14s} names={len(sub)} trades={sum(r['trades'] for r in sub)} "
              f"mean gross={np.mean([r['gross_pct'] for r in sub]):+.2f}% "
              f"mean net={np.mean([r['net_pct'] for r in sub]):+.2f}% "
              f"net+={sum(1 for r in sub if r['net_pct'] > 0)}/{len(sub)}",
              flush=True)

    table = pd.DataFrame(rows)

    # ---- the shape claims, checked rather than asserted in prose -----------
    problems: List[str] = []
    for (regime, sym), tr in raw.items():
        if tr.empty:
            continue
        entry = tr["entry_time"].dt.tz_convert(IST)
        if not (((entry.dt.hour * 60 + entry.dt.minute) == 15 * 60 + 25).all()):
            problems.append(f"{regime}/{sym}: entry not on the 15:25 close print")
        nxt = tr[tr["exit_reason"] == "next_open"]
        if len(nxt):
            ex = nxt["exit_time"].dt.tz_convert(IST)
            if not (((ex.dt.hour * 60 + ex.dt.minute) == 9 * 60 + 15).all()):
                problems.append(f"{regime}/{sym}: next_open exit not at 09:15")
            if not (nxt["exit_time"].dt.normalize()
                    > nxt["entry_time"].dt.normalize()).all():
                problems.append(f"{regime}/{sym}: a trade did not cross a session")
    for r in rows:
        if abs(r["gross_pct"] - r["cost_pct"] - r["net_pct"]) > 0.01:
            problems.append(f"{r['regime']}/{r['instrument']}: gross-cost != net")
    # The independent gap table and the engine must agree on the same trades:
    # the strategy is exactly the ``day >= +1%`` cut, so its gross per trade has
    # to equal that cut's mean filled gap.
    cut = next(c for c in cond if c["cut"] == "day >= +1%")
    engine = pooled(raw, "cash delivery", cfgs["cash delivery"])
    if abs(cut["mean_bp"] - engine["gross_bp"]) > 0.1:
        problems.append(f"gap table {cut['mean_bp']}bp != engine gross {engine['gross_bp']}bp")
    if cut["n"] != engine["trades"]:
        problems.append(f"gap table n {cut['n']} != engine trades {engine['trades']}")
    if problems:
        print("VERIFY FAILED:")
        for p in problems[:20]:
            print("  -" + p)
        return 1
    print(f"\nverified: every entry on the close print, every exit at 09:15 the "
          f"next session, gross-cost=net on {len(rows)} rows")

    table.to_csv(CSV_OUT, index=False)
    agg = {}
    for regime, sub in table.groupby("regime"):
        pool = pooled(raw, regime, cfgs[regime])
        agg[regime] = dict(
            names=int(len(sub)), sessions=int(sub["sessions"].iloc[0]),
            trades=int(sub["trades"].sum()),
            mean_gross_pct=round(float(sub["gross_pct"].mean()), 3),
            mean_cost_pct=round(float(sub["cost_pct"].mean()), 3),
            mean_net_pct=round(float(sub["net_pct"].mean()), 3),
            net_positive=int((sub["net_pct"] > 0).sum()),
            mean_gross_bp=pool["gross_bp"],
            mean_net_bp=pool["net_bp"],
            win_pct=pool["win_pct"],
            mean_bh_pct=round(float(sub["bh_pct"].mean()), 3),
        )
    (OUT / "aggregates.json").write_text(json.dumps(agg, indent=2) + "\n")
    (OUT / "conditional.json").write_text(json.dumps(cond, indent=2) + "\n")

    print("\nconditional close-to-open gaps (bp per trade):")
    for c in cond:
        print(f"  {c['cut']:28s} n={c['n']:4d} days={c['days']:3d} "
              f"mean={c['mean_bp']:+7.2f} med={c['median_bp']:+7.2f} "
              f"win={c['win_pct']:5.1f}% t_day={c['t_day']:+5.2f} "
              f"cash_net={c['net_cash_bp']:+7.2f} fut_net={c['net_futures_bp']:+7.2f}")
    print(f"\nwrote {OUT.relative_to(ROOT)}/{', '.join(sorted(p.name for p in OUT.glob('*.json')))}"
          f" and btst_screen.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
