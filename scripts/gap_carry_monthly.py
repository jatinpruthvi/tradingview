"""What the gap-carry rule pays per month, at the sizing the risk mandate allows.

`docs/BTST.md` prices the *signal* (+15.5 bp gross, -15.5 bp net in cash
delivery). `scripts/gap_carry_scan.py` produces the nightly list from a bhavcopy
or live Fyers quotes. Neither answers the question a person actually asks before
committing capital: what does a month look like, and how does the answer change
with position sizing?

This script does, on every NSE bhavcopy in `output/bhav_long` (2020-2026):

* per-trade edge, by year and split-half, so decay is visible rather than averaged;
* three portfolio constructions: fully invested equal weight, 25% per name (the
  repo's `max_position_pct`), and 50% per name - the last still needs no leverage
  because fewer than four names qualify on most nights;
* a causal regime filter (trade only when the mean of the last 60 *completed*
  trades was positive);
* the monthly return grid and the fraction of positive months for each;
* a timing check on the delivery filter: session D's delivery % is published
  AFTER the 15:30 close, so it cannot inform a 15:25 entry. The script prints the
  same-session split next to the lagged one, because the difference between them
  is the whole trap.

Nothing here is fitted to the result: thresholds are the ones the 7-year study
settled on (>=15%, close in the top decile of the range, >=Rs20cr turnover, not
band-locked), and the regime filter only reads completed trades.

    PYTHONPATH=src .venv/Scripts/python.exe scripts/gap_carry_monthly.py
    PYTHONPATH=src .venv/Scripts/python.exe scripts/gap_carry_monthly.py --cost 0.30 --out output/gap_carry
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

MIN_CHG, LOCK_CHG = 15.0, 19.8
MIN_TURN_CR, MIN_CLOSE_POS = 20.0, 90.0
COST_PCT = 0.30          # cash-delivery round trip: STT both legs, stamp, DP


def load(bhav_dir: pathlib.Path) -> pd.DataFrame:
    """Every bhavcopy, one row per symbol-session, with the next session's open."""
    frames, seen = [], set()
    for p in sorted(bhav_dir.glob("*.csv")):
        try:
            df = pd.read_csv(p, skipinitialspace=True)
        except Exception:  # noqa: BLE001 - one bad file must not kill the panel
            continue
        if len(df) < 500:
            continue
        df.columns = [c.strip().upper().replace(" ", "_") for c in df.columns]
        key = str(df["DATE1"].iloc[0]).strip()
        if key in seen:      # duplicate downloads of the same session
            continue
        seen.add(key)
        frames.append(df)
    if not frames:
        sys.exit(f"no bhavcopy in {bhav_dir}; see scripts/gap_carry_scan.py")

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["DATE1"], format="%d-%b-%Y")
    for c in ("PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE",
              "TTL_TRD_QNTY", "TURNOVER_LACS", "DELIV_PER"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df["SERIES"] == "EQ") & (df["PREV_CLOSE"] > 0) & (df["TTL_TRD_QNTY"] > 0)].copy()
    df["chg"] = (df["CLOSE_PRICE"] / df["PREV_CLOSE"] - 1) * 100
    df["turn"] = df["TURNOVER_LACS"] / 100
    rng = (df["HIGH_PRICE"] - df["LOW_PRICE"]).replace(0, np.nan)
    df["close_pos"] = (df["CLOSE_PRICE"] - df["LOW_PRICE"]) / rng * 100
    df["locked"] = (df["chg"] >= LOCK_CHG) & (df["CLOSE_PRICE"] >= df["HIGH_PRICE"] * 0.999)

    df = df.sort_values(["SYMBOL", "date"]).reset_index(drop=True)
    g = df.groupby("SYMBOL")
    df["n_open"] = g["OPEN_PRICE"].shift(-1)
    df["n_date"] = g["date"].shift(-1)
    df["deliv_prev"] = g["DELIV_PER"].shift(1)
    # The next observed session for this symbol, not calendar +1: a Friday entry's
    # next open is Monday, and requiring exactly +1 day drops every weekend trade.
    dates = df["date"].drop_duplicates().sort_values().reset_index(drop=True)
    cal = dict(zip(dates, dates.shift(-1)))
    df["n_open"] = df["n_open"].where(df["n_date"] == df["date"].map(cal))
    df.loc[(df["n_date"] - df["date"]).dt.days > 7, "n_open"] = np.nan
    return df


def signals(panel: pd.DataFrame, min_chg: float, min_turn: float,
            min_pos: float, cost: float) -> pd.DataFrame:
    ev = panel[(panel["chg"] >= min_chg) & (~panel["locked"]) & (panel["turn"] >= min_turn)
               & (panel["close_pos"] >= min_pos) & panel["n_open"].notna()].copy()
    ev["gross"] = (ev["n_open"] / ev["CLOSE_PRICE"] - 1) * 100
    ev["net"] = ev["gross"] - cost
    return ev.sort_values("date")


# ---- portfolio constructions ------------------------------------------------
def daily(cap_per_name: float, ev: pd.DataFrame) -> pd.DataFrame:
    """One row per session the rule traded, `ret` as a fraction of the account.

    ``cap_per_name`` is the per-name notional cap (0.25 = the repo's mandate).
    With n names, each gets min(cap, 1/n), so the book never exceeds 100% and
    needs no leverage; on a one-name night only that one cap is deployed.
    """
    rows = []
    for dt, grp in ev.groupby("date"):
        n = len(grp)
        w = min(cap_per_name, 1.0 / n)
        rows.append({"date": dt, "ret": float(grp["net"].mean()) / 100 * (w * n),
                     "names": n, "deployed": w * n})
    return pd.DataFrame(rows)


def regime(d: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """Flat unless the last `window` completed trades had a positive mean."""
    out = d.sort_values("date").reset_index(drop=True).copy()
    trail = out["ret"].shift(1).rolling(window, min_periods=20).mean()
    out["ret"] = np.where(trail > 0, out["ret"], 0.0)
    return out


def summarise(label: str, d: pd.DataFrame) -> dict:
    s = d["ret"]
    curve = (1 + s).cumprod()
    years = (d["date"].iloc[-1] - d["date"].iloc[0]).days / 365.25
    monthly = s.groupby(d["date"].dt.to_period("M")).apply(lambda x: (1 + x).prod() - 1)
    return {
        "book": label,
        "nights": int(len(d)),
        "trades": int(d["names"].sum()),
        "cagr_pct": round((curve.iloc[-1] ** (1 / years) - 1) * 100, 2),
        "max_dd_pct": round((curve / curve.cummax() - 1).min() * 100, 2),
        "sharpe": round(s.mean() / s.std() * np.sqrt(252), 2) if s.std() > 0 else None,
        "mean_month_pct": round(monthly.mean() * 100, 2),
        "median_month_pct": round(monthly.median() * 100, 2),
        "worst_month_pct": round(monthly.min() * 100, 2),
        "positive_months": f"{int((monthly > 0).sum())}/{len(monthly)}",
        "worst_day_pct": round(s.min() * 100, 2),
        "mean_deployed_pct": round(float(d["deployed"].mean()) * 100, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bhav-dir", type=pathlib.Path, default=pathlib.Path("output/bhav_long"))
    ap.add_argument("--cost", type=float, default=COST_PCT, help="round-trip cost, percent")
    ap.add_argument("--min-chg", type=float, default=MIN_CHG)
    ap.add_argument("--min-turnover", type=float, default=MIN_TURN_CR)
    ap.add_argument("--min-close-pos", type=float, default=MIN_CLOSE_POS)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("output/gap_carry"))
    args = ap.parse_args()

    panel = load(args.bhav_dir)
    ev = signals(panel, args.min_chg, args.min_turnover, args.min_close_pos, args.cost)
    if len(ev) < 100:
        sys.exit(f"only {len(ev)} signals; the bhavcopy panel looks incomplete")
    print(f"panel   {len(panel):,} symbol-sessions | {panel['date'].nunique()} sessions | "
          f"{panel['date'].min():%b-%Y} -> {panel['date'].max():%b-%Y} | "
          f"{panel['SYMBOL'].nunique():,} names")
    print(f"signals {len(ev):,} trades on {ev['date'].nunique()} sessions "
          f"({len(ev)/ev['date'].nunique():.2f}/session, max {ev.groupby('date').size().max()})")
    print(f"per trade: gross {ev['gross'].mean():+.2f}%  net {ev['net'].mean():+.2f}%  "
          f"median {ev['net'].median():+.2f}%  win {ev['net'].gt(0).mean():.0%}  "
          f"worst {ev['net'].min():+.2f}%")

    print("\nby year (net per trade):")
    for yr, grp in ev.groupby(ev["date"].dt.year):
        s = grp["net"]
        print(f"  {yr}  n={len(s):4d}  mean {s.mean():+6.2f}%  median {s.median():+5.2f}%  "
              f"win {s.gt(0).mean():3.0%}")
    mid = ev["date"].quantile(0.5)
    print(f"split-half at {mid:%Y-%m-%d}: H1 {ev[ev['date'] <= mid]['net'].mean():+.2f}%  "
          f"H2 {ev[ev['date'] > mid]['net'].mean():+.2f}%")

    books = {
        "fully invested": daily(1.0, ev),
        "25% per name": daily(0.25, ev),
        "50% per name": daily(0.50, ev),
        "25% + regime>0": regime(daily(0.25, ev)),
        "fully invested + regime>0": regime(daily(1.0, ev)),
    }
    rows = [summarise(k, v) for k, v in books.items()]
    tbl = pd.DataFrame(rows)
    print("\nportfolio constructions (no leverage; unallocated capital is cash):")
    print(tbl.to_string(index=False))

    print("\nmonthly net return %, 25% per name:")
    m = books["25% per name"].set_index("date")["ret"].resample("1ME").apply(
        lambda s: ((1 + s).prod() - 1) * 100)
    grid = pd.DataFrame({"y": m.index.year, "m": m.index.month, "ret": m.to_numpy()})
    wide = grid.pivot_table(index="y", columns="m", values="ret", aggfunc="last")
    wide.columns = [pd.Timestamp(2000, int(c), 1).strftime("%b") for c in wide.columns]
    print(wide.round(2).to_string())

    # ---- the delivery filter: same session vs lagged ----------------------
    ev["deliv_q"] = pd.qcut(ev["DELIV_PER"], 5, labels=False, duplicates="drop") + 1
    ev["prev_q"] = pd.qcut(ev["deliv_prev"], 5, labels=False, duplicates="drop") + 1
    print("\ndelivery quintiles (mean net %; Q5-Q1 with a two-sample t):")
    for col, label in (("deliv_q", "same session D (published after the 15:30 close)"),
                       ("prev_q", "previous session D-1 (knowable at 15:25)")):
        sub = ev[ev[col].notna()]
        stats = sub.groupby(col)["net"].agg(["count", "mean", "median"])
        print(f"  {label}")
        for q, r in stats.iterrows():
            print(f"    Q{int(q)} n={int(r['count']):4d}  mean {r['mean']:+6.2f}%  "
                  f"median {r['median']:+5.2f}%")
        q5 = sub[sub[col] == 5]["net"]
        q1 = sub[sub[col] == 1]["net"]
        if len(q5) > 2 and len(q1) > 2:
            se = np.sqrt(q5.var(ddof=1) / len(q5) + q1.var(ddof=1) / len(q1))
            print(f"    Q5-Q1 {q5.mean() - q1.mean():+.2f}%  t={(q5.mean() - q1.mean()) / se:+.2f}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    wide.to_csv(args.out / "monthly_25pct.csv")
    print(f"\nwrote {args.out / 'summary.json'} and {args.out / 'monthly_25pct.csv'}")

    # The documented baseline is 1,108 trades / +0.93% / +0.70% median. A large
    # drift means the panel changed (new sessions appended, a corrupt file), not
    # that the edge did, so say so instead of silently printing a new truth.
    if not (1_050 <= len(ev) <= 1_160) or abs(ev["net"].mean() - 0.93) > 0.08:
        print("NOTE: baseline drifted from the documented 1,108 trades / +0.93%; "
              "check the bhavcopy panel before quoting these numbers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
