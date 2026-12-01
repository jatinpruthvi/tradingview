# MCX commodities

Status: **structure added, nothing measured.** No MCX bar has been through this
repo. The rule below is a hypothesis with a scoreable shape, not a recommendation.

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

So the market class carries its own clock and its own annualisation, in the same
places the Indian market does:

- `src/tvlab/data/base.py` — `MARKET_HOURS_PER_YEAR["mcx"] = 14.5 × 252`,
  `MARKET_DAYS_PER_YEAR["mcx"] = 252`, and `market_session()` returning
  `("Asia/Kolkata", "23:25")`.
- `src/tvlab/data/store.py` — IST session dating for the intraday cache key, so
  a 15:00 snapshot is not served as the next session's bars.
- `src/tvlab/variants.py` — the variant suite takes the market's close instead of
  defaulting every row to 15:25.
- `config/markets/mcx_commodities.yaml` — bullion, energy and base metals, MCX
  costs, and `data.source: csv` because no free MCX endpoint exists here.
- `config/presets/mcx_orb.yaml` — the baseline rule with the right clock.

## The strategy under test

`tvlab study --market mcx_commodities --style intraday \
  --config config/presets/mcx_orb.yaml --data-source csv`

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
in as a default. They are variants:

```
tvlab variants --market mcx_commodities --style intraday \
  --config config/presets/mcx_orb.yaml --data-source csv
```

## Data

1. **Broker export → CSV** (the working route). `<SYMBOL>.csv`/`.parquet` in
   `data/live`, one file per contract or an explicitly rolled continuous series.
   `--data-source csv` reads it; `data.csv_root` points elsewhere if needed.
2. **Dhan `MCX_COMM`** — the parked history source. It hard-codes the NSE
   09:15–15:30 window and an NSE instrument master, so enabling MCX there is a
   separate, unverified change. Do not switch it on blind.

Rolls are the thing to get right. A monthly contract stitched without adjustment
puts a gap in the series every expiry, and a breakout rule trades that gap as if
it were a move. Either keep per-contract files and accept the gaps knowingly, or
build the continuous series with an explicit roll rule and write down which one.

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

Until those exist the honest reading is the one in the README: **not validated.**
