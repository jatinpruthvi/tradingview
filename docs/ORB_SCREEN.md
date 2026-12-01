# Opening-range breakout: one screen across asset classes

Status: **a screen, not a validation.** One plain rule, every asset class that has
bars, each instrument run as its own account so the rows are comparable. No
walk-forward, no hold-out, and the sample sizes are small (33 NSE sessions, 36 US,
one crypto year). Read every positive row as "worth a walk-forward", never as an
edge. Machine-readable rows: [`docs/orb_screen.csv`](orb_screen.csv); regenerate
with `scripts/orb_screen.py`.

## The rule

The first three bars of the session (one bar on 4h crypto) set the range; the
first break of that range is the entry; the stop is the opposite side; the
position is flat at the session close. `allow_short` is on wherever the venue
allows it. No NSE gates are imported into MCX or US - filters measured on one
market are an untested assumption on another (the argument in
`docs/MCX_COMMODITIES.md`).

Each instrument is one account: 0.5% of equity at risk per trade,
`max_position_pct: 1.0` so the allocation weight is 100% and the risk sizer is the
only thing setting size. This matters: at the default 0.25 the engine caps the
position at 25% and the allocator *also* weights the symbol curve at 25%, so a
single-symbol run reports a quarter of its own result - the same double-scaling
documented for the MCX book.

Costs are the market's own stack, per side: NSE 3.0 + 5.0 bp, US 0.5 + 1.0,
crypto 10 + 5, MCX 3.0 + 2.0. `gross_pct` is the **same trades** with commission
and slippage added back, computed from the traded notionals. It is deliberately
not a second run at zero cost: a frictionless rerun also removes the losses that
drive the drawdown throttle, so it sizes later trades several times larger and
compares two different strategies. On BTC that mistake reported +15.9% gross
against the true same-trades +2.6%. `fees_pct` in the CSV is the commission
component on its own; `cost_pct` is commission plus slippage.

## Results

| class | basis | names | sessions | window | trades | mean gross | mean cost | mean net | net+ | buy & hold |
|:--|:--|--:|--:|:--|--:|--:|--:|--:|--:|--:|
| NSE cash | measurement | 16 | 33 | 2026-10-12 → 11-30 | 280 | +2.48% | 1.39% | **+1.09%** | 13/16 | +15.32% |
| MCX futures | fixture | 6 | 8-30 | 2026-11-02 → 12-11 | 140 | −1.98% | 1.79% | **−3.77%** | 0/6 | −0.61% |
| US equities | measurement | 12 | 36 | 2026-10-07 → 11-30 | 417 | −0.57% | 0.49% | **−1.06%** | 3/12 | −9.29% |
| Crypto 4h | proxy | 3 | 365 | 2025-12-01 → 11-30 | 961 | +5.58% | 11.55% | **−5.97%** | 0/3 | −38.29% |
| Forex | untestable | - | - | - | - | - | - | - | - | - |

`mean` is per instrument, not a portfolio sum: each row is a separate
one-instrument account, and summing sixteen of them would be a 16x book nobody
runs. `buy & hold` is the same capital held long for the whole window, which is
an opportunity-cost benchmark, not a risk-matched one.

Per-instrument results are in [`docs/orb_screen.csv`](orb_screen.csv). The spread
matters more than the mean:

- **NSE** - best ICICIBANK +5.43%, HINDALCO +3.85%; worst TCS −3.87%,
  SUNPHARMA −3.74%, INFY −1.16% (13 positive of 16).
- **US** - AAPL +3.48%, XOM +2.36%, JPM +0.20%; QQQ −7.00%, AMD −3.105%,
  META −2.45% (3 positive of 12).
- **Crypto** - gross +2.6% / +6.9% / +7.2% on BTC / ETH / SOL, all net negative.
- **MCX** - SILVER −1.60% to NATURALGAS −7.73%; GOLD27JAN has only 6 trades in its
  8-session fixture span.

## What it says, class by class

**NSE looks positive and is not alpha.** 13 of 16 names net positive, mean +1.09%.
But the window was a +15.3% melt-up, and the rule beat simply holding the same
capital long in **2 of 16** names - HINDALCO and TATASTEEL, the two that fell.
Every name that rose, the rule captured a small fraction of the move (ICICIBANK
+5.4% against +24.7%). A long-only intraday breakout in a bull market is a levered
way to own a slice of beta, and 33 sessions cannot separate that from edge. This
does not overturn the longer 60-name x 60-session prior in the `OpeningRangeBreakout`
docstring, where gross was +13.4 bp/day and net was −2.6 bp at 16 bp costs.

**The NSE preset's gates subtract value on this window.** Same 16 names, same
16 bp costs, risk-sized the same way: `indian_orb_mis` trades 148 times (9.2/name)
for mean gross +1.21% and net +0.33%, against the plain rule's 280 trades and
+2.48% / +1.09%. That is the mirror of the MCX variant sweep's trap: when the book
earns per trade, a filter that deletes half the trades deletes half the P&L. The
preset's gates were measured on a different period and do not generalise from this
one - which is exactly why a screen must not import them.

**US is defensive, not profitable.** Mean net −1.06%, 3/12 positive. It beat
buy-and-hold in 9 of 12 names, but only because the window fell 9.3%: a rule that
is flat overnight and stops out catches less of a decline. That is risk control,
and risk control is not a return.

**Crypto is the only class with positive gross, and costs still eat it.** The
day-anchored proxy grossed +5.6% per pair over the year while the market fell
38% - a symmetric breakout rule harvesting a trend. The 30 bp round trip cost
11.5%, i.e. **2.07x the gross**; breakeven is about **14.5 bp all-in**. That is
below Binance spot taker alone (20 bp) before slippage, so this rule needs maker
fills or a much lower turnover variant to be viable. Note the proxy caveat: crypto has no
opening auction, so 00:00 UTC is a bookkeeping boundary, not an event. A positive
gross here says the rule can follow a trend, not that the "open" means anything.

**MCX is a plumbing row.** The bars are `tests/fixtures/mcx`, a seeded random
walk - the correct result for a random walk is gross ~0 and net negative, which is
what the table shows. All six contracts negative, mean −3.77%, is a check that the
session clock, contracts and costs wire together, not a commodity verdict. The
fixture's contracts also have unequal spans (GOLD27JAN 8 sessions, GOLD27FEB 24,
the rest 30), so their trade counts are not comparable either.

**Forex is untestable, not merely untested.** The bars are pullable (Yahoo FX
5m exists), but the rule needs an opening auction. FX has none, and the repo models
no London/NY session anchor; a day-anchored FX run would measure an invented
boundary. Stated rather than guessed.

## Three things this screen found in the data/method that change numbers

1. **The 38-session NSE cache has truncated sessions.** Five of them end at
   15:10-15:15 instead of 15:25. An open ORB position on one of those days has no
   exit bar, so the engine carries it overnight - an exposure the rule never takes.
   Those sessions are excluded, leaving 33 complete ones. The first draft of this
   screen scored 38 and had one overnight hold per 21 trades.
2. **The single-symbol cap double-counts.** `max_position_pct` clips the
   allocation weight *and* caps the engine's notional, so a run at 0.25 reports
   6.25% exposure while printing it as if it were the whole account. At 1.0 the
   weight is 100% and the risk sizer is the only sizing.
3. **The handoff's NSE "ORB" table was not ORB.** The scratch script loaded
   `load_config(style="intraday")` and never selected a strategy, so it inherited
   `smc_trend`; its HINDALCO row (5 trades, net 123.5) reproduces exactly under
   `smc_trend` and not under ORB. The ORB numbers above replace that table.
   Likewise the "74 cached BTC/USDT 4h files" are 74 identical copies of one
   200-bar series priced near 100 - a test fixture, not market data - so the
   crypto section pulls real 4h bars from Binance instead.

## Limits

- NSE 33 sessions and US 36 sessions are screens. 13-35 trades per name is noise
  territory; the repo's own scoring floor is 8 and its warnings start well above
  that.
- One crypto year is one regime. A symmetric breakout rule in a -38% year is
  mostly short beta.
- No walk-forward, no deflated Sharpe (`n_trials=1`), no transaction-cost
  sensitivity. All three exist in the repo and are the next step for any row worth
  pursuing.
- The buy-and-hold column is opportunity cost at 100% notional; it is not
  risk-matched to an intraday rule that is flat most of the day.
- The NSE preset reference uses the market's 16 bp stack rather than its own 9 bp
  MIS stack, so the comparison isolates the gates. At its own costs it is better
  by ~7 bp per trade, still far short of the plain rule on this window.

## Reproduce

```
PYTHONPATH=src .venv/Scripts/python.exe scripts/orb_screen.py
```

Writes `docs/orb_screen.csv`, and `output/orb_screen/aggregates.json` plus the
exported bars (`bars_nse/`, `bars_us/`, `bars_crypto/`) for inspection.
