"""Does an order block add anything as an entry trigger, or does it subtract?

The claim being tested
----------------------
The SMC doctrine the setup encodes (`smc_trend`) treats an unmitigated order
block as a location worth buying or selling: `ob_in_zone` can *trigger* an entry
(`entry_mode: sweep_or_zone`) and can *substitute* for a fresh BOS/CHoCH in the
confirmation gate. The same claim is the core of several third-party NSE tools,
and one of them (tredye-noti) published a 40k-trade retest study concluding the
block alone does not clear costs.

Two questions, kept separate:

1. **Attribution.** Among `smc_trend`'s own entries, do the ones taken inside
   `ob_in_zone` beat the ones taken outside it, under identical exits, costs and
   sample? This is a within-strategy contrast, so market drift and the trend
   filter cancel.
2. **Absolute.** Does the OB subset beat the same sides and the same stop/target
   distances entered at random bars, net of costs?

Method
------
* BTC/ETH/SOL 4h, 20,000 bars each (~9 years), real stored bars.
* `entry_mode=sweep_or_zone`, so the zone acts as a trigger and the OB sample is
  large enough to test. This is a **research arm**, not the shipped default -
  the shipped `sweep` mode is reported separately and is too sparse to conclude
  from.
* Every entry is evaluated **independently** (no position blocking), because the
  question is whether the *location* carries information, not whether the
  portfolio compounds. R is scale-free, so this does not depend on sizing.
* The evaluator mirrors `Backtester._check_exit` exactly: next-open entry,
  adverse slippage both ways, gap-through-stop fills at the open, pessimistic
  intrabar, the 90-bar time exit, and the sizer's min/max stop-distance rejects.
  It **validates itself against the live engine before running** and exits
  non-zero if any engine trade fails to reproduce.
* Costs come from the crypto profile: 10 bp fee + 5 bp slippage per side (30 bp
  round trip, ~0.11R at the median risk).
* The random-location control is run twice: once matching absolute price
  distance, once matching ATR (scaled by the random bar's ATR, clamped 0.25-4x).
  The ATR-matched version is the fair one; the price-matched one flatters the
  strategy because a fixed absolute stop is often too tight for a random bar.

Verdict (measured 2026-12-11)
-----------------------------
Order blocks **subtract**. Entries inside `ob_in_zone` average -0.342R net
(95% CI [-0.381, -0.301], n=3,982) against -0.210R ([-0.236, -0.181], n=8,695)
outside it; the CIs do not overlap and the ordering holds on longs and shorts
separately. 8,682 of the 8,695 out-of-OB entries are FVG-tagged, so the better
location is the fair-value gap, not the order block. Costs are only 0.107R of
the OB arm's loss, so this is not a cost problem - the entries themselves are
worse. Under the ATR-matched control neither arm beats random location
(OB: -0.081R edge, p=1.00; non-OB: +0.001R, p=0.43): the whole zone-trigger
family has no demonstrated edge here.

No strategy code was changed on the strength of this. The measurement is a
negative result on a non-shipped mode, so it belongs in the backlog as evidence
against the hypothesis, not as a commit that tunes a losing component.

Run
---
    .venv/Scripts/python.exe scripts/ob_zone_study.py
    .venv/Scripts/python.exe scripts/ob_zone_study.py --sims 50 --bars 12000

Writes per-trade and geometry CSVs plus a JSON summary to
`output/ob_zone_study/`. The interpretation lives in
`docs/PROFITABILITY_BACKLOG.md`.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:  # installed editable in .venv; the fallback keeps a bare checkout working
    import tvlab  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tvlab.backtest.engine import Backtester  # noqa: E402
from tvlab.config import load_config  # noqa: E402
from tvlab.data.store import DataStore  # noqa: E402
from tvlab.indicators.smc import smc_features  # noqa: E402
from tvlab.indicators.technical import atr, vwap  # noqa: E402
from tvlab.pipeline import build_strategy  # noqa: E402

OUT_DIR = Path("output") / "ob_zone_study"
RESEARCH_PARAMS = {"entry_mode": "sweep_or_zone"}


def make_config():
    """Crypto swing config with the risk governor neutralised.

    The governor halts on 10% drawdown / 2% daily loss. In a study that compares
    two arms on the same sample, a halt would truncate whichever arm happens to
    do worse and turn a location question into a capital question.
    """
    cfg = load_config(market="crypto", style="swing")
    return cfg.merge({
        "risk.max_drawdown_pct": 0.99, "risk.dd_throttle_start": 0.99,
        "risk.daily_loss_limit_pct": 0.99, "risk.max_open_positions": 1,
    })


class Evaluator:
    """Per-signal trade evaluation that mirrors the engine's exit rules."""

    def __init__(self, cfg):
        self.fee = cfg.costs.fee_bps / 1e4
        self.slip = cfg.costs.slippage_bps / 1e4
        self.max_bars = cfg.backtest.max_bars_in_trade
        self.min_dist = cfg.risk.min_stop_distance_pct
        self.max_dist = cfg.risk.max_stop_distance_pct

    def resolve(self, arrs, sig_idx: int, side: int, stop: float, tgt: float):
        """One hypothetical trade, decided the way `Backtester._check_exit` does.

        ``stop``/``tgt`` are ABSOLUTE levels, exactly as the strategy emits them.
        The engine does not re-anchor them to the fill, and neither may this.
        """
        o, h, l, c = arrs
        n = len(c)
        ei = sig_idx + 1                      # backtest.entry_on_next_open
        if ei >= n - 1:
            return None
        entry = o[ei] * (1.0 + self.slip * side)
        risk = abs(entry - stop)
        if not np.isfinite(risk) or risk <= 0:
            return None
        # the sizer refuses these, so the study must too: a near-zero denominator
        # makes R explode and poisons every average
        if risk < entry * self.min_dist or risk > entry * self.max_dist:
            return None
        j1 = min(ei + self.max_bars, n - 1)
        sl = slice(ei + 1, j1 + 1)
        oo, hh, ll = o[sl], h[sl], l[sl]
        gap = (oo <= stop) if side > 0 else (oo >= stop)
        if side > 0:
            hit_s, hit_t = ll <= stop, hh >= tgt
        else:
            hit_s, hit_t = hh >= stop, ll <= tgt
        ex_s = gap | hit_s
        ex_t = hit_t & ~ex_s          # stop wins a bar that touches both
        ex = ex_s | ex_t
        if ex.any():
            k = int(np.argmax(ex))
            fill = (oo[k] if gap[k] else stop) if ex_s[k] else tgt
            reason = "stop_loss" if ex_s[k] else "take_profit"
            j = ei + 1 + k
        else:
            j = j1
            fill = c[j]
            reason = "time_exit" if (j - ei) >= self.max_bars else "end_of_data"
        exit_px = fill * (1.0 - self.slip * side)
        pnl = (exit_px - entry) * side - self.fee * (exit_px + entry)
        return {
            "entry_i": ei, "exit_i": int(j), "bars": int(j - ei), "risk": risk,
            "risk_pct": risk / entry, "exit_px": exit_px, "reason": reason,
            "r_gross": (exit_px - entry) * side / risk,
            "r_net": pnl / risk, "ret_pct": pnl / entry,
            "cost_r": (self.fee * (exit_px + entry)) / risk,
        }

    def validate(self, df, signals, cfg, timeframe: str, label: str) -> None:
        """Every engine trade must reproduce here, or the whole study is void."""
        bt = Backtester(cfg).run(df, signals, symbol=str(df.attrs.get("symbol", "?")),
                                 timeframe=timeframe)
        side_a = signals["signal"].to_numpy()
        stop_a = signals["stop"].to_numpy()
        tgt_a = signals["target"].to_numpy()
        arrs = (df["open"].to_numpy(), df["high"].to_numpy(),
                df["low"].to_numpy(), df["close"].to_numpy())
        idx_of = {t: i for i, t in enumerate(df.index)}
        ok = bad = skipped = 0
        for t in bt.trades.itertuples():
            si = idx_of.get(t.entry_time)
            if si is None or si == 0:
                skipped += 1
                continue
            si -= 1
            mine = self.resolve(arrs, si, int(np.sign(side_a[si])),
                                stop_a[si], tgt_a[si])
            if mine is None:
                skipped += 1
                continue
            same = (abs(mine["exit_px"] - t.exit_price) / t.exit_price < 2e-4
                    and mine["reason"] == t.exit_reason)
            if same:
                ok += 1
            else:
                bad += 1
                if bad <= 3:
                    print(f"   MISMATCH {t.entry_time}: engine {t.exit_price:.4f} "
                          f"{t.exit_reason} | evaluator {mine['exit_px']:.4f} "
                          f"{mine['reason']}")
        print(f"  evaluator vs engine [{label}]: engine={len(bt.trades)} "
              f"agree={ok} differ={bad} not-comparable={skipped}")
        if bad:
            raise SystemExit(f"{label}: the evaluator disagrees with the engine, "
                             "so no number below can be trusted")


def collect(ev, cfg, sym, df, arrs, atr_a, params, tag):
    """Every entry the strategy emits, evaluated in isolation."""
    strat = build_strategy(cfg, params=params)
    p = strat.params
    feats = smc_features(df, swing_length=int(p["swing_length"]),
                         ob_lookback=int(p["liquidity_sweep_lookback"]))
    sig = strat.signals(df)

    side_a = sig["signal"].to_numpy()
    stop_a = sig["stop"].to_numpy()
    tgt_a = sig["target"].to_numpy()
    ob_a = feats["ob_in_zone"].to_numpy()
    fvg_a = feats["fvg_in_zone"].to_numpy()
    tag_a = sig["tag"].to_numpy()
    above_vwap = (df["close"] > vwap(df)).to_numpy()
    close = df["close"].to_numpy()

    rows, geom = [], []
    for i in np.flatnonzero(side_a != 0):
        i = int(i)
        side = int(np.sign(side_a[i]))
        sd, td = abs(close[i] - stop_a[i]), abs(tgt_a[i] - close[i])
        if not (sd > 0 and td > 0):
            continue
        r = ev.resolve(arrs, i, side, stop_a[i], tgt_a[i])
        if r is None:
            continue
        rows.append({
            "arm": tag, "symbol": sym, "i": i, "side": side,
            "side_name": "long" if side > 0 else "short",
            "ob": bool(ob_a[i]), "fvg": bool(fvg_a[i]), "tag": tag_a[i],
            "sweep": "sweep" in tag_a[i],
            "above_vwap": bool(above_vwap[i]), **r,
        })
        geom.append({"arm": tag, "symbol": sym, "i": i, "side": side,
                     "stop_dist": sd, "tgt_dist": td,
                     "atr_i": float(atr_a[i]), "ob": bool(ob_a[i]),
                     "fvg": bool(fvg_a[i])})
    return rows, geom


def describe(g, label):
    if not len(g):
        return {"arm": label, "n": 0}
    return {
        "arm": label, "n": int(len(g)),
        "long%": round(100 * (g.side > 0).mean(), 1),
        "win%": round(100 * (g.r_net > 0).mean(), 1),
        "mean_r_net": round(float(g.r_net.mean()), 3),
        "med_r_net": round(float(g.r_net.median()), 3),
        "mean_r_gross": round(float(g.r_gross.mean()), 3),
        "expect%": round(float(g.ret_pct.mean()) * 100, 4),
        "risk%_med": round(float(g.risk_pct.median()) * 100, 3),
        "cost_r": round(float(g.cost_r.mean()), 3),
        "tp%": round(100 * (g.reason == "take_profit").mean(), 1),
        "sl%": round(100 * (g.reason == "stop_loss").mean(), 1),
        "time%": round(100 * (g.reason == "time_exit").mean(), 1),
        "r_sd": round(float(g.r_net.std(ddof=1)), 2),
    }


def boot_ci(x, n=2000, seed=11):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), float(np.mean(m > 0))


def random_null(ev, data, geom_arm, n_sims, seed, match_atr):
    """Random-bar entries carrying the arm's side mix and risk geometry."""
    rng = np.random.default_rng(seed)
    means, grosses = [], []
    for _ in range(n_sims):
        rs, gs = [], []
        for sym, (df, arrs, atr_a) in data.items():
            sub = geom_arm[geom_arm.symbol == sym]
            if not len(sub):
                continue
            n = len(df)
            picks = rng.integers(120, n - 2, size=len(sub))
            sides = rng.permutation(sub.side.to_numpy())
            for j, side, sd, td, ai in zip(
                    picks, sides, sub.stop_dist.to_numpy(),
                    sub.tgt_dist.to_numpy(), sub.atr_i.to_numpy()):
                j = int(j)
                if match_atr and ai > 0 and atr_a[j] > 0:
                    scale = float(np.clip(atr_a[j] / ai, 0.25, 4.0))
                    sd, td = float(sd) * scale, float(td) * scale
                close = float(df["close"].iloc[j])
                r = ev.resolve(arrs, j, int(side),
                               close - int(side) * float(sd),
                               close + int(side) * float(td))
                if r is not None:
                    rs.append(r["r_net"])
                    gs.append(r["r_gross"])
        if rs:
            means.append(float(np.mean(rs)))
            grosses.append(float(np.mean(gs)))
    return np.array(means), np.array(grosses)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--symbols", default="BTC/USDT,ETH/USDT,SOL/USDT")
    ap.add_argument("--timeframe", default="4h")
    ap.add_argument("--bars", type=int, default=20000)
    ap.add_argument("--sims", type=int, default=150,
                    help="random-location simulations per control")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    cfg = make_config()
    ev = Evaluator(cfg)
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    print(f"costs: {cfg.costs.fee_bps:.0f}bp fee + {cfg.costs.slippage_bps:.0f}bp "
          f"slip per side = {(ev.fee + ev.slip) * 2 * 1e4:.1f}bp round trip | "
          f"max_bars={ev.max_bars} | {args.timeframe} x {args.bars} bars x "
          f"{len(symbols)} symbols")

    store = DataStore(cfg)
    data, per_rows, geom_rows, shipped_rows = {}, [], [], []

    for sym in symbols:
        df = store.ohlcv(sym, args.timeframe, limit=args.bars)
        df.attrs["symbol"] = sym
        arrs = (df["open"].to_numpy(), df["high"].to_numpy(),
                df["low"].to_numpy(), df["close"].to_numpy())
        atr_a = atr(df, 14).to_numpy()
        data[sym] = (df, arrs, atr_a)

        if sym == symbols[0]:
            default = build_strategy(cfg)          # shipped entry_mode="sweep"
            ev.validate(df, default.signals(df), cfg, args.timeframe,
                        "shipped sweep mode")

        rows, geom = collect(ev, cfg, sym, df, arrs, atr_a, RESEARCH_PARAMS, "zone")
        per_rows += rows
        geom_rows += geom

        s_rows, _ = collect(ev, cfg, sym, df, arrs, atr_a, {}, "shipped")
        shipped_rows += s_rows

    per = pd.DataFrame(per_rows)
    geom = pd.DataFrame(geom_rows)
    shipped = pd.DataFrame(shipped_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per.to_csv(OUT_DIR / "trades.csv", index=False)
    geom.to_csv(OUT_DIR / "geometry.csv", index=False)
    shipped.to_csv(OUT_DIR / "shipped_mode.csv", index=False)

    print(f"\nresearch arm entries: {len(per)} "
          f"(OB={int(per.ob.sum())}, non-OB={int((~per.ob).sum())})")

    print("\n=== 1. attribution: OB zone in vs out (same strategy, same exits) ===")
    tbl = pd.DataFrame([
        describe(per, "all"),
        describe(per[per.ob], "in OB"),
        describe(per[~per.ob], "not in OB"),
        describe(per[per.ob & (per.side > 0)], "in OB, long"),
        describe(per[~per.ob & (per.side > 0)], "not OB, long"),
        describe(per[per.ob & (per.side < 0)], "in OB, short"),
        describe(per[~per.ob & (per.side < 0)], "not OB, short"),
        describe(per[per.ob & per.above_vwap], "in OB, above VWAP"),
        describe(per[per.ob & ~per.above_vwap], "in OB, below VWAP"),
        describe(per[per.fvg & ~per.ob], "FVG, not OB"),
    ])
    print(tbl.to_string(index=False))

    print("\n=== 2. does the subset beat random location? ===")
    null = {}
    for match_atr in (False, True):
        tag = "atr_matched" if match_atr else "price_matched"
        for label, mask, sub in (("in OB", geom.ob.to_numpy().astype(bool), per[per.ob]),
                                 ("not in OB", ~geom.ob.to_numpy().astype(bool),
                                  per[~per.ob])):
            actual = float(sub.r_net.mean())
            means, grosses = random_null(ev, data, geom[mask], args.sims,
                                         args.seed, match_atr)
            null[f"{label} [{tag}]"] = {
                "n": int(len(sub)),
                "actual_mean_r_net": round(actual, 3),
                "random_mean_r_net": round(float(means.mean()), 3),
                "random_sd": round(float(means.std(ddof=1)), 4),
                "edge_vs_random_R": round(actual - float(means.mean()), 3),
                "p_value": round(float(np.mean(means >= actual)), 4),
                "better_than_random_%": round(100 * float(np.mean(means < actual)), 1),
                "random_mean_r_gross": round(float(grosses.mean()), 3),
            }
    print(pd.DataFrame(null).T.to_string())

    print("\n=== 3. shipped trigger (entry_mode=sweep, what the config runs) ===")
    ship = pd.DataFrame([describe(shipped, "shipped sweep mode")])
    print(ship.to_string(index=False))

    print("\n=== 4. is each mean R distinguishable from zero? (bootstrap 95% CI) ===")
    zero = {}
    for label, g in (("all zone entries", per), ("in OB", per[per.ob]),
                     ("not in OB", per[~per.ob]),
                     ("FVG, not OB", per[per.fvg & ~per.ob]),
                     ("shipped sweep mode", shipped)):
        if not len(g):
            continue
        lo, hi, pgt = boot_ci(g.r_net)
        zero[label] = {"n": int(len(g)), "mean_r_net": round(float(g.r_net.mean()), 3),
                       "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                       "p_mean_gt_0": round(pgt, 3)}
        print(f"{label:20s} n={len(g):5d} mean={g.r_net.mean():+.3f} "
              f"95%CI=[{lo:+.3f}, {hi:+.3f}] P(mean>0)={pgt:.3f}")

    risk_med = float(per.risk_pct.median())
    rt = (ev.fee + ev.slip) * 2
    print(f"\nmedian risk/trade: {risk_med * 100:.2f}% of price | round-trip cost "
          f"{rt * 100:.3f}% = {rt / risk_med:.3f}R at that risk | actually paid "
          f"{per.cost_r.mean():.3f}R")

    summary = {
        "as_of": pd.Timestamp.utcnow().strftime("%Y-%m-%d"),
        "symbols": symbols, "timeframe": args.timeframe, "bars": args.bars,
        "sims": args.sims, "seed": args.seed,
        "costs_round_trip_bp": round(rt * 1e4, 1),
        "median_risk_pct": round(risk_med * 100, 3),
        "attribution": tbl.to_dict(orient="records"),
        "random_location": null,
        "shipped_mode": ship.to_dict(orient="records"),
        "zero_test": zero,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {OUT_DIR}/ (trades.csv, geometry.csv, shipped_mode.csv, "
          "summary.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
