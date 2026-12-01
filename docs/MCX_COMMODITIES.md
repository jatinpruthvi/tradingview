# MCX commodities

Status: **runs end to end on MCX-shaped bars; nothing about edge is measured.**
An ORB study and the 15-trial variant suite both complete on MCX bars through the
CLI, with the MCX session, MCX annualisation and contract symbols. Those bars are
a checked-in fixture, not market data, so the P&L printed from them is noise and
`docs/MCX_COMMODITIES.md` says so in the run output too.

## Why MCX is not "the NSE config with different symbols"

Three things break if an equity setup is pointed at an MCX contract unchanged.

| | NSE cash | MCX futures |
|:--|:--|:--|
| Session (IST) | 09:15–15:30 | 09:00–23:30 (agri 09:00–17:00) |
| Trading hours / year | 1,575 | 3,654 |
| Shorting | needs F&O approval | free on the future |
| Costs | STT, exchange, brokerage | CTT (sell side), exchange, brokerage, GST |
| Expiry | none | monthly; a stitched series has roll gaps |
| Fundamentals | earnings, book, market cap | none |

The first two are silent failures, not loud ones. A 15:25 exit on MCX closes the
trade with eight hours of session left and still prints a Sharpe; annualising
3,654 hours of bars with the 1,575-hour NSE factor understates volatility by
√2.3 ≈ 1.5×, which overstates every risk-adjusted number by the same factor.

Where the market class carries its own answers:

- `src/tvlab/data/base.py` — `MARKET_HOURS_PER_YEAR["mcx"] = 14.5 × 252`,
  `MARKET_DAYS_PER_YEAR["mcx"] = 252`, `MARKET_SESSIONS`/`market_session()`
  returning `("Asia/Kolkata", "23:25")`, and `MARKET_OPENS`/`market_clock()` for
  the opening bell the guard below needs.
- `src/tvlab/data/store.py` — IST session dating for the intraday cache key, and
  `_apply_session_guard`: bars outside 09:00–23:25 are dropped **for MCX only**
  (an export that carries 23:30–23:55 US-overlap bars, or a stray overnight row,
  is not part of the session), and a final session that stops before 23:25 is
  reported rather than silently having its trade exit at the end of the data.
  The NSE frames are deliberately not touched: dropping a 15:30-labelled bar
  there would move every existing Indian result.
- `src/tvlab/data/mcx.py` — contract symbols: `parse_contract`, `underlying_of`
  (mini contracts stay separate), `group_by_underlying`, and
  `stitch_continuous`, which concatenates per-contract frames in expiry order and
  **returns the carry at every seam** instead of hiding it.
- `src/tvlab/variants.py` — the variant suite takes the market's close instead of
  defaulting every row to 15:25.
- `config/markets/mcx_commodities.yaml` — six real MCX contracts across bullion,
  energy and base metals, MCX costs, `data.source: csv`.
- `config/presets/mcx_orb.yaml` — the baseline rule with the right clock.
- `src/tvlab/cli.py` — `study` prints the market clock, the annualisation and the
  decoded contracts before the report.

## Contract naming

The universe lists contracts (`GOLD27FEB`), not underlyings (`GOLD`), because a
futures series is not a continuous series. `data/mcx.py` decodes both spellings a
feed may use:

```
GOLD27FEB       underlying + 2-digit year + month code
GOLD27FEBFUT    same, with the FUT suffix
GOLD28FEB27     underlying + day + month code + year (MCX-native style)
```

Two GOLD months are one underlying. A prefix match would file `GOLDM` (mini) and
`SILVERMIC` (micro) under `GOLD`/`SILVER`; `UNDERLYINGS` is longest-first so that
cannot happen. Expiry day is not decoded, because it is not in the symbol.

Monthly roll carry is ~0.6% on bullion — larger than the +13.4 bp/day gross edge
the ORB measured on NSE, so a stitched series will trade the seam unless the seam
is known. Keep one file per contract, or stitch with `stitch_continuous` and say
which roll rule you used.

## The run

```
tvlab study --market mcx_commodities --style intraday \
  --config config/presets/mcx_orb.yaml --data-source csv \
  --set data.csv_root=tests/fixtures/mcx
```

prints, before the report:

```
Market mcx_commodities (MCX, INR) - session 09:00-23:30 Asia/Kolkata, flat by 23:25
       annualisation 43,848 5m bars/yr (14.5h x 252 sessions)
       contracts GOLD27JAN -> GOLD Jan 2027, GOLD27FEB -> GOLD Feb 2027, ...
```

and on that fixture: 55 trades across 5 contracts, every exit at or before 23:25,
none at the 15:25 NSE close, 974-test suite green. `tvlab variants --preset orb`
runs all 15 trials on the same clock.

1. Range = high/low of 09:00–09:15 (three 5m bars).
2. First break of that range, one trade per session.
3. Stop at the opposite side of the range (or its midpoint on a wide range).
4. Flat at 23:25 — no overnight risk, no roll exposure inside a trade.

Why it is the first thing to test rather than a pattern with a nicer story: the
09:00 MCX open lands after a full US session on COMEX/CME and after the rupee has
moved. The opening range is therefore price discovery over fresh information, and
the day's inventory has to be established somewhere. That is a mechanism, not a
backtest result — which is exactly why it has to be measured before it is
believed.

What the preset deliberately does **not** set: entry cutoffs, minimum range,
chase caps, stop mode, confirm-on-close. The NSE preset carries those because
they were tested there. Importing them here would smuggle an untested assumption
in as a default. They are variants, and on the fixture (a random walk) the
variant table is a plumbing check, not a ranking.

## Data: what is real here, and what is not

| | |
|:--|:--|
| **Real** | the session clock, annualisation constants, cost stack, contract naming/roll logic, the CLI path |
| **Fixture** | every price in `tests/fixtures/mcx` — seeded random walk, documented in its README |
| **Not attempted** | live MCX bars. No free endpoint; network access was unavailable and no Dhan credentials exist here |

The Dhan `MCX_COMM` route is still parked: its request body hard-codes the NSE
09:15–15:30 window and its parser has never seen a live response.

## Isolation: the NSE option path did not move

`scripts/ab_option_isolation.py` exports the cached NSE 5m series to plain CSV
once and runs the same study through two source trees — `8aa90cd` (before the MCX
work) and `HEAD` — so the only variable is code.

```
.venv/Scripts/python.exe scripts/ab_option_isolation.py --out output/ab/post.json
PYTHONPATH=output/pre_mcx/src .venv/Scripts/python.exe \
    scripts/ab_option_isolation.py --out output/ab/pre.json
diff output/ab/pre.json output/ab/post.json        # -> identical
```

Measured on 15 option configs × 6 real NSE names (2,800 bars each), the two JSON
dumps are **byte-identical**: same returns, Sharpe, DSR, profit factor, drawdown,
trade counts and fees.

The same comparison for `--mode study` is identical for equal-weight allocation
and for `--allocation inverse_vol`, with one expected exception and one finding:

- **Expected:** `cfg.periods_per_year()` for 5m NSE changed from 105,120 (the old
  24/7 table) to 18,900 (09:15–15:30 × 252). That is the intended fix.
- **Finding:** no reported number moved, because that factor is consumed only by
  `portfolio.allocate`. Equal weight never reads it, and inverse-vol weights are
  ratios of `1/vol` where `vol ∝ sqrt(bars_per_year)`, so the factor cancels.
  The fix is therefore correct-by-construction for any future consumer and inert
  in today's results — not masked, just unmultiplied. `tests/test_mcx_run.py`
  pins the new value so it cannot silently drift back.

## Costs, and why the number matters more here

Per side, basis points of notional: brokerage ≈0.3, CTT (sell) ≈0.5, exchange
≈0.13, GST/stamp ≈0.1 — about 1.0–1.3 bp statutory — plus half a tick of spread,
1–2 bp depending on contract. The profile uses `fee_bps: 3.0`,
`slippage_bps: 2.0`, i.e. 10 bp round trip. That is deliberately not the cheapest
case: MCX spreads widen after ~19:00 IST and in the 23:00 hour, right where a
session trade is being closed. Run `cost_sensitivity` before believing anything.

## What would make this real

- [ ] 60+ sessions of 5m bars for at least one liquid contract (GOLD or CRUDEOIL)
- [ ] `tvlab variants --preset orb` on those bars: does any filter beat baseline
      out of sample, after the 15-trial DSR penalty?
- [ ] `cost_sensitivity` at 1×, 2×, 4× — an edge that dies at 2× was a fee subsidy
- [ ] the same rule on a second contract (energy vs bullion), to see whether it
      is a session effect or one symbol's story
- [ ] roll handling stated explicitly in whatever is reported

Until those exist the honest reading is: **the plumbing is verified, the strategy
is not.**
