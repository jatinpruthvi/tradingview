"""Nightly scanner: tomorrow's overnight gap-carry candidates.

Built from the Sep-Nov 2026 event study (output/event_study.py, output/chase_sim.py)
on 60 sessions of official NSE bhavcopy. The measured facts it encodes:

  * A +15% day is NOT predictable: base rate 0.239% of stock-days, and after a
    +12..15% day the chance of another +15% day is still only 3.1%.
  * The whole edge is OVERNIGHT. After a >=15% day, the next day's open->close is
    a median -1.43% (unlocked names) - buying the gap loses.
  * Buying the event-day close and selling the next open, restricted to names that
    did not lock at the band, are liquid and closed in the top decile of their
    range, measured a median +2.11% with a 72% win rate (n=53 over 60 sessions).

Re-validated afterwards on 1,804 sessions (Jan 2020 - Nov 2026), thresholds
unchanged, giving 1,700 trades: median +0.82%, mean +1.07%, 64% win rate, and
positive in every calendar year (2020 +1.25%, 2021 +1.76%, 2022 +0.83%,
2023 +1.28%, 2024 +0.50%, 2025 +0.48%, 2026 +1.15%).

What that run forced to change is the liquidity floor. All four >=30% overnight
losses in seven years (worst -44.4%, a limit-down open with no buyers) happened in
names doing Rs5-20cr, and requiring Rs20cr removes them entirely: 1,108 trades,
mean +0.96%, median +0.70%, 63% win, worst -8.76%. Near-band closes (>=+19% but
not locked) were the strongest subset: median +1.31%, 72% win, n=519.
The default floor below is therefore Rs20cr, not Rs5cr.

Regime note, measured 2020-2026: the median NSE stock's own overnight gap fell
from +0.44% (2020) to +0.07% (2026) in every liquidity bucket and in a fixed
universe of 1,380 symbols listed in both years, so the 2024-25 halving is mostly a
market-wide structural change, not this rule breaking. The event premium on top of
that drift fell from +0.87% median (2020-23) to +0.32% (2024-26) and has since
stabilised (+0.71% in 2026). Budget the near-band median at +1.2-1.3%, not the
+2.0% of 2020-23.

Run it after ~18:00 IST, when NSE publishes the day's bhavcopy, to get tomorrow's
list. This is a research prototype: no live quote feed, no order routing, and the
filters are the ones the study justified rather than ones fitted to it.

    python scripts/gap_carry_scan.py                 # newest bhavcopy it can find
    python scripts/gap_carry_scan.py --file output/bhav/01122026.csv

``--live`` applies the same rule to Fyers quotes instead, at 15:15-15:25, which is
the window the measured edge is actually entered in - the bhavcopy run can only
confirm a candidate hours after the entry price is gone.

    python scripts/fyers_login.py --refresh          # only if the 15-day refresh token died
    python scripts/gap_carry_scan.py --live          # universe from newest bhavcopy
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

MIN_CHG = 15.0          # event-day change (%)
LOCK_CHG = 19.8         # at/above this with a close at the high = band-locked
MIN_TURN_CR = 20.0      # rupees crore traded; >=20cr removed every >=10% tail loss
MIN_CLOSE_POS = 90.0    # close in the top decile of the day's range
COST_PCT = 0.30         # delivery round trip: STT both legs + stamp + DP (~16bp is intraday)

IST = timezone(timedelta(hours=5, minutes=30))


def newest_bhavcopy() -> pathlib.Path:
    cands = sorted(list(pathlib.Path("output/bhav").glob("*.csv"))
                   + list(pathlib.Path("output/bhav_hist").glob("*.csv")))
    if not cands:
        sys.exit("no bhavcopy found; pass --file, or download "
                 "sec_bhavdata_full_DDMMYYYY.csv from nsearchives.nseindia.com")
    # filenames are DDMMYYYY, so sort on the parsed date, not the name
    def when(p: pathlib.Path) -> str:
        head = pd.read_csv(p, nrows=1, skipinitialspace=True)
        return pd.Timestamp(head["DATE1"].iloc[0].strip()).strftime("%Y%m%d")
    return max(cands, key=when)


def score(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [c.strip().upper().replace(" ", "_") for c in df.columns]
    for c in ("SYMBOL", "SERIES", "DATE1"):
        df[c] = df[c].astype(str).str.strip()
    for c in ("PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE",
              "TTL_TRD_QNTY", "TURNOVER_LACS", "NO_OF_TRADES", "DELIV_PER"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df["SERIES"] == "EQ") & (df["PREV_CLOSE"] > 0) & (df["TTL_TRD_QNTY"] > 0)].copy()
    df["session"] = pd.Timestamp(df["DATE1"].iloc[0])
    df["chg_pct"] = (df["CLOSE_PRICE"] / df["PREV_CLOSE"] - 1) * 100
    df["turnover_cr"] = df["TURNOVER_LACS"] / 100
    rng = (df["HIGH_PRICE"] - df["LOW_PRICE"]).replace(0, pd.NA)
    df["close_pos"] = (df["CLOSE_PRICE"] - df["LOW_PRICE"]) / rng * 100
    df["locked"] = (df["chg_pct"] >= LOCK_CHG) & (df["CLOSE_PRICE"] >= df["HIGH_PRICE"] * 0.999)
    return df


def universe(path: pathlib.Path) -> list[str]:
    """EQ symbols from the newest bhavcopy - the names the study was measured on."""
    df = pd.read_csv(path, skipinitialspace=True, usecols=lambda c: c.strip().upper() == "SYMBOL")
    return sorted({str(s).strip().upper() for s in df[df.columns[0]] if str(s).strip()})


def score_quotes(rows: list[dict]) -> pd.DataFrame:
    """Live quotes -> the same canonical columns :func:`score` produces."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["SYMBOL"] = df["symbol"]
    df["PREV_CLOSE"] = pd.to_numeric(df["prev_close"], errors="coerce")
    df["CLOSE_PRICE"] = pd.to_numeric(df["ltp"], errors="coerce")
    df["chg_pct"] = pd.to_numeric(df["chg_pct"], errors="coerce")
    df["close_pos"] = pd.to_numeric(df["close_pos"], errors="coerce")
    df["turnover_cr"] = pd.to_numeric(df["turnover_cr"], errors="coerce")
    df["HIGH_PRICE"] = pd.to_numeric(df["high"], errors="coerce")
    df["DELIV_PER"] = pd.NA          # only the bhavcopy has delivery data
    df["locked"] = (df["chg_pct"] >= LOCK_CHG) & (df["CLOSE_PRICE"] >= df["HIGH_PRICE"] * 0.999)
    return df[(df["PREV_CLOSE"] > 0) & (df["CLOSE_PRICE"] > 0)].copy()


def report(df: pd.DataFrame, header: str, min_chg: float, min_turnover: float,
           min_close_pos: float, live: bool = False) -> None:
    big = df[df["chg_pct"] >= min_chg]
    print(header)
    print(f"{len(df):,} traded EQ names, {len(big)} up >= {min_chg:.0f}%")

    carry = big[(~big["locked"]) & (big["turnover_cr"] >= min_turnover)
                & (big["close_pos"].astype(float) >= min_close_pos)].copy()
    carry = carry.sort_values("turnover_cr", ascending=False)

    print(f"\nCARRY LIST for tomorrow's open  ({len(carry)} names)")
    print("rule: closed strong, not band-locked, liquid enough to fill")
    if carry.empty:
        print("  nothing qualifies today")
    else:
        carry["near_band"] = carry["chg_pct"].ge(19.0).map({True: "yes", False: ""})
        cols = ["SYMBOL", "PREV_CLOSE", "CLOSE_PRICE", "chg_pct", "close_pos",
                "turnover_cr", "near_band", "DELIV_PER"]
        out = carry[cols].copy()
        out["close_pos"] = out["close_pos"].map("{:.0f}%".format)
        out["chg_pct"] = out["chg_pct"].map("{:+.2f}%".format)
        out["turnover_cr"] = out["turnover_cr"].map("Rs{:.1f}cr".format)
        out["DELIV_PER"] = out["DELIV_PER"].map(
            lambda v: "-" if pd.isna(v) else f"{float(v):.0f}%")
        print(out.to_string(index=False))
        if live:
            print("\n  buy now (15:15-15:25 is the measured entry window), sell next open.")
        else:
            print("\n  buy 15:15-15:25, sell next open.")
        print("  7-year measured (1,108 trades):")
        print(f"    median +0.70%  mean +0.96%  win 63%  10th pct -2.08%  worst -8.76%")
        print(f"    near-band subset (n=519): median +1.31%  win 72%   before {COST_PCT:.2f}% delivery cost")
        print("    1 in 10 of the last 50-trade stretches had a negative mean (worst -1.47%)")

    blocked = big[big["locked"]].sort_values("turnover_cr", ascending=False)
    print(f"\nLOCKED - cannot be bought at the close ({len(blocked)} names, shown for context)")
    if blocked.empty:
        print("  none")
    else:
        print(blocked[["SYMBOL", "CLOSE_PRICE", "chg_pct", "turnover_cr"]]
              .assign(chg_pct=lambda d: d["chg_pct"].map("{:+.2f}%".format))
              .to_string(index=False))
        print("  these gap a median +5.65% next open but then go nowhere (open->close median 0.00%)")

    mid = big[(big["chg_pct"] < LOCK_CHG) & (~big["locked"])].copy()
    weak = mid[(mid["close_pos"].astype(float) < min_close_pos)
               | (mid["turnover_cr"] < min_turnover)]
    if not weak.empty:
        print(f"\nSKIPPED - up a lot but closed weak or too thin ({len(weak)} names)")
        print(weak[["SYMBOL", "chg_pct", "close_pos", "turnover_cr"]]
              .assign(chg_pct=lambda d: d["chg_pct"].map("{:+.2f}%".format),
                      close_pos=lambda d: d["close_pos"].map("{:.0f}%".format))
              .to_string(index=False))

    print("\nTomorrow 09:08 - do NOT buy the gap. If you did not carry overnight, "
          "the measured open->close on this bucket is negative.")


def run_live(args: argparse.Namespace) -> None:
    from tvlab.data.fyers import FyersAPIError, quote_rows, load_quote_feed

    source = args.file or newest_bhavcopy()
    feed = load_quote_feed(creds_file=args.creds_file, token_path=args.token_path)
    if feed.credentials is None:
        sys.exit("no Fyers credentials: set FYERS_APP_ID/FYERS_SECRET_ID/FYERS_PIN, "
                 f"or write them to {args.creds_file}")
    # Renews an access token that died at 06:30 IST; only a 15-day refresh token
    # that has itself run out still needs the browser login.
    if not feed.ensure_session():
        sys.exit("no Fyers session: run `python scripts/fyers_login.py --refresh` "
                 "(or without --refresh for the first login of a 15-day cycle)")

    names = universe(source)
    now = datetime.now(IST)
    print(f"live scan {now:%d-%b-%Y %H:%M:%S} IST   universe: {len(names):,} symbols "
          f"from {source.name}")
    try:
        quotes = feed.quotes(names)
    except FyersAPIError as exc:
        sys.exit(f"Fyers quotes failed: {exc}")

    missing = len(names) - len(quotes)
    df = score_quotes(quote_rows(quotes))
    report(df, header=f"quotes as of {now:%H:%M:%S} IST  ({len(quotes):,} priced, "
                      f"{missing:,} unpriced)",
           min_chg=args.min_chg, min_turnover=args.min_turnover,
           min_close_pos=args.min_close_pos, live=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", type=pathlib.Path, help="bhavcopy CSV; default newest found")
    ap.add_argument("--live", action="store_true",
                    help="score live Fyers quotes instead of a bhavcopy (run 15:15-15:25)")
    ap.add_argument("--creds-file", type=pathlib.Path,
                    default=pathlib.Path("data/cache/creds.env"),
                    help="Fyers FYERS_APP_ID / FYERS_SECRET_ID / FYERS_PIN file")
    ap.add_argument("--token-path", type=pathlib.Path,
                    default=pathlib.Path("data/cache/fyers_tokens.json"))
    ap.add_argument("--min-chg", type=float, default=MIN_CHG)
    ap.add_argument("--min-turnover", type=float, default=MIN_TURN_CR)
    ap.add_argument("--min-close-pos", type=float, default=MIN_CLOSE_POS)
    args = ap.parse_args()

    if args.live:
        run_live(args)
        return

    path = args.file or newest_bhavcopy()
    df = score(path)
    report(df, header=f"bhavcopy: {path}   session: {df['session'].iloc[0]:%d-%b-%Y}",
           min_chg=args.min_chg, min_turnover=args.min_turnover,
           min_close_pos=args.min_close_pos)


if __name__ == "__main__":
    main()
