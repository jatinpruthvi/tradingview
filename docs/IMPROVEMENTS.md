# Making this book net-positive, and what a month actually pays

Audited 2026-12-03 against the tree at `main` (post-BTST commit). Every number
below is either already in `docs/` or was measured for this note; the command that
produced each new number is given so it can be re-run rather than believed.

**The short answer.** Only one hypothesis in this repository still has a positive
net-of-cost result after its own test: the **overnight gap carry** (buy the event
close, sell the next open). The **NSE delivery swing** (1W-1M,
`indian_delivery_swing` preset) was reproduced end-to-end for this note (item 2):
its hold-out is +15.5% CAGR net, but its design window makes +3.4% CAGR with a
-31.4% drawdown and therefore **fails the preset's own kill criterion**. That
claimed +26.2% design number exists nowhere in the tree and cannot be produced
by these rules at any cost, sizing or panel choice tried. Everything else -
`smc_trend`, ORB, cash BTST, MCX, VWAP ranking, next-day reversal, the pre-jump
hunt - is measured negative or indistinguishable from noise. So the improvement
that matters is not another indicator. It is:

1. put capital behind the measured edge, and stop ranking the unvalidated ones;
2. size them deliberately - the gap edge's monthly return is almost entirely a
   function of how much you deploy, because its Sharpe is ~5.6 at every size;
3. stop paying a 30 bp delivery round trip on edges that cannot clear it.

At the repo's own `max_position_pct: 0.25`, the gap sleeve pays **+3.16% per
month mean, +2.24% median, 69 of 83 months positive, worst month -5.05%, max
drawdown -12.4%** over 2020-2026. At 50% per name (still no leverage, because
fewer than four names qualify on most nights) it is **+5.77% mean, +4.22%
median, worst month -9.91%, drawdown -22.3%**. Those are the numbers this repo's
own data supports. They come with 1,107 trades, one signal, one market and a
halved edge since 2024 - see the caveats.

---

## 1. Scoreboard, every hypothesis in the repo

| hypothesis | best measured result (net of cost) | verdict | source |
|:--|:--|:--|:--|
| NSE delivery swing (Donchian 20 + RS top 20% + breadth >= 45% + SMC sweep) | Reproduced 2026-12-03 on 241 survivors at 40 bp RT: design 2021-24 **+3.4% CAGR** DD **-31.4%** (463 trades); hold-out 2025-26 **+15.5% CAGR** DD -9.0% (221 trades); at 0 bp +9.8% / +21.2% | **fails its kill criterion in design**; the claim is +26.2% / +20.7% CAGR and is not reproducible (item 2) | `config/presets/indian_delivery_swing.REPORT.md`, `.trades.csv` |
| Overnight gap carry (+15% day, close in top decile, >=Rs20cr, not locked) | **+0.93%/trade** net at 30 bp, median +0.70%, win 63%, n=1,107; 25%/name book **+3.16%/month**, 69/83 positive | **positive, 7 years, monthly** | this note, `scripts/gap_carry_monthly.py` |
| ORB, first 15m range break, flat at close | +13.4 bp/day gross, **-2.6 bp net** at 16 bp; walk-forward DSR 0.26 (fail), 2/5 OOS windows green | negative | `docs/PROFITABILITY_BACKLOG.md`, `docs/ORB_SCREEN.md` |
| BTST +1%..+8% close, sell next open | +15.5 bp gross, **-15.5 bp/trade** in cash delivery; futures +7.3 bp = the +8.6 bp unconditional drift | negative (or beta) | `docs/BTST.md` |
| `smc_trend` (style default, what `tvlab daily` ranks) | 2/6 Indian checks, crypto 3/8, **loses at zero cost** | not validated | `docs/HANDOFF.md`, `docs/SIGNAL_QUALITY_PLAN.md` |
| MCX ORB | -3.08% on fixture, friction 0.175 R/trade (17.5% of the risk budget) | parked | `docs/MCX_COMMODITIES.md` |
| VWAP as a same-day stock picker | IC +0.010 (t=0.6); next-day -0.143 but 43 bp < cost | noise | `docs/PROFITABILITY_BACKLOG.md` |
| Next-session reversal | gross +12 bp, **-20 bp net**; the move is the gap | veto only | `docs/PROFITABILITY_BACKLOG.md` |
| Pre-jump hunt (+5..15% close) | median -1.09% at h1, negative every year and horizon | closed | `docs/HANDOFF.md` §8 |
| Delivery % as a direction signal | IC +0.045 (t=3.8), Q5-Q1 +5.8 bp gross = **-26.2 bp net** | not tradeable | `output/delivery/report.json` |

One verified positive, one claimed but unverified, eight negative. That is the
honest base rate, and it is why the change list below is short and mostly about
allocation rather than new signals.

---

## 2. What a month pays: the gap carry, 2020-2026

Rule (unchanged from the 7-year study): session D closes **>= +15%**, closes in
the **top 10% of its own high-low range**, trades **>= Rs20cr**, and is **not
band-locked** (>= +19.8% with the close at the high). Buy D's closing print, sell
the next session's open. Cost 30 bp round trip (STT both legs, stamp, DP).

Panel: 3,198,603 symbol-sessions, 1,710 sessions, 3,486 names, Jan-2020 to
Nov-2026. Re-run with:

```
PYTHONPATH=src .venv/Scripts/python.exe scripts/gap_carry_monthly.py
```

Per trade: gross **+1.23%**, net **+0.93%**, median +0.70%, win 63%, worst
-8.76%. Unconditional overnight drift on the same panel is +0.15%, so about
+1.08% is the event premium, not beta.

By year (net per trade): 2020 +1.52%, 2021 +1.30%, 2022 +0.90%, 2023 +1.23%,
2024 +0.56%, 2025 +0.42%, 2026 +0.75%. The edge halved after 2023; split-half is
+1.23% then +0.63%. **Budget forward at 0.6-0.7%, not 0.93%.**

Portfolio constructions, no leverage, unallocated capital sits in cash:

| book | CAGR | max DD | mean month | median month | worst month | positive months | avg deployed |
|:--|--:|--:|--:|--:|--:|--:|--:|
| fully invested, equal weight | +152.2% | -31.6% | +8.59% | +6.45% | -12.83% | 65/83 | 100% |
| **25% per name, total <= 100%** | **+43.6%** | **-12.4%** | **+3.16%** | **+2.24%** | **-5.05%** | **69/83** | 36.7% |
| 50% per name (max 2 names = 100%) | +90.0% | -22.3% | +5.77% | +4.22% | -9.91% | 69/83 | 66.5% |
| 25% per name + regime filter | +40.9% | -8.5% | +2.98% | +2.09% | -4.14% | 63/83 | 36.7% |

Read the deployment column: the signal fires on **745 of 1,710 sessions (44%)**,
and on those nights only **36.7%** of capital is deployed on average (1.49 names
per night, 499 of 745 nights have exactly one). The Sharpe is ~5.6 in every row.
That means the monthly percentage is a **sizing decision**, not a signal
decision: 25% -> 3.2%/month and 12% DD; 50% -> 5.8%/month and 22% DD. There is no
configuration that pays 5%/month at 12% drawdown without leverage.

The month grid at 25% per name is in `output/gap_carry/monthly_25pct.csv`. 2024
had four losing months (including -4.14% in July); 2025 lost -3.27% in January
and -5.05% in February, then the regime filter stood aside for six months. This
is not a smooth line.

---

## 3. Improvements, ranked by measured effect

### Tier 0 - do these before adding any signal

**1. Trade the gap-carry event, not the +1%..+8% BTST watch.**
The live watch in `global_scan.py` selects the +1..+8% bucket. `docs/BTST.md`
measured that bucket as anti-predictive at the closing print (top-quartile close
-2.8 bp, 43% win) and -15.5 bp net in cash delivery. The +15% event bucket is the
one with seven years and a positive monthly distribution. Expected effect:
**0 -> +3.16%/month at 25% per name**. Where: promote the rule in
`scripts/gap_carry_scan.py` into the package (a `tvlab gap` command, or
`global --with-gap`), run at 15:15-15:25, and write every list to the existing
`output/daily/journal.jsonl` so it can be scored. Caveat: the 7-year panel enters
on the official bhavcopy close; the live window is 15:15-15:25. The BTST study
suggests the closing print is where the pressure is, so this is close but not
identical.

**2. Reproduce and commit the delivery-swing study. DONE - and it fails.**
The `indian_delivery_swing` preset is the strategy the daily guide tells you to
trade, and its +20.7% hold-out number existed only in a docstring, the preset
header and the guide. Reproduced 2026-12-03 on 241 liquid survivors (Yahoo
adjusted daily, long only, 8 slots x 12.5%, 2 per sector, next-open entries with
a 1.5% no-chase, gap-aware stops, 40 bp RT):

| window | total | CAGR | max DD | Sharpe | trades | win | PF |
|:--|--:|--:|--:|--:|--:|--:|--:|
| design 2021-2024, 40 bp | +14.4% | +3.4% | -31.4% | 0.28 | 463 | 41.0% | 1.06 |
| design 2021-2024, 0 bp | +45.2% | +9.8% | -29.4% | 0.60 | 466 | 43.1% | 1.17 |
| hold-out 2025-2026, 40 bp | +31.6% | +15.5% | -9.0% | 1.06 | 221 | 41.6% | 1.29 |
| hold-out 2025-2026, 0 bp | +44.2% | +21.2% | -8.5% | 1.40 | 219 | 43.8% | 1.41 |

The design window **fails the kill criterion below even at zero cost**, and fixed
12.5%-of-initial sizing is no better (+7.5% at 40 bp, +9.4% at 0 bp), so this is
not a cost-or-sizing artifact: the rules as written do not produce the design
claim. The hold-out does match under fixed sizing - 216 trades (claim 216),
Sharpe 1.19 at 40 bp (claim 1.18), +20.3% at 0 bp (claim +20.7%) - which suggests the
original used fixed notional and charged less than the full 40 bp. A hypothesis,
not a validation: the design half still fails. The same panel reproduces the claim's `^NSEI +8.3%` hold-out
benchmark (+7.85%), so the market data and window are right. Trades, equity,
summary and the write-up are committed as
`config/presets/indian_delivery_swing.{trades.csv,equity.csv,summary.json,REPORT.md}`;
the header and `docs/DAILY_TRADING_GUIDE.md` section C now carry the reproduced
figures. The preset is marked **do not trade**; if it stays in the tree, it stays
unvalidated. Survivorship remains: the panel is today's watchlist, and an equal
weight of those survivors made +45.1% CAGR in design (also survivorship-
inflated), so neither side of the comparison is investable.

**3. Scale the portfolio trade table by its allocation weights.**
`pipeline.py:422` concatenates each symbol's trades at **full** initial capital
while the equity curve is scaled to the symbol's weight. Net P&L and return come
from the curve and are correct; `expectancy`, `total_fees` and
`avg_fee_per_trade` come from the trade table and are overstated by roughly the
number of funded symbols (12-16x on the NSE basket). This is the known quirk in
`docs/HANDOFF.md` §7, and it is why a portfolio report can show "fees ate the
edge" when the account actually paid 1/12 of that. Fix it behind an explicit
flag or a new field (`fees_portfolio`, `expectancy_portfolio`) so published
studies do not silently move, and test the identity
`sum(weight_i * pnl_i) == equity_end - equity_start` (modulo mark-to-market).

### Tier 1 - sizing and risk, measured on the same panel

**4. Add the causal regime filter to the gap sleeve.**
Flat unless the mean of the last 60 **completed** trades was positive. Measured:
drawdown -12.4% -> **-8.5%**, worst month -5.05% -> -4.14%, worst day -5.00% ->
-2.65%, for 0.18 pp of monthly return and six fewer active months. That is the
largest drawdown cut available for a small average cost, but it is **not free**
and not always right: in 2025 it stood aside from March to August and missed the
+13.1% Jun-Aug recovery (unfiltered), after taking -3.27% and -1.83% in Jan-Feb.
It buys survival, not return. Caveat: 60 is one choice; the failure mode is
fewer trades, and the filter has no lookahead by construction.

**5. Diversify the night's signals instead of taking the biggest name.**
The single-name tail is the real risk: KARDA gapped -44.4% on 2020-05-26. Taking
only the highest-turnover name turns that into a -44% account day; holding every
qualifier that night makes the worst book day -7.0% (100% invested) and -5.0%
(25% per name). Expected effect: **worst-day tail -44% -> -5%**, at a small CAGR
cost (152.2% vs 143.4% for top-1; DD actually improves for top-1, so the trade is
tail shape, not return).

**6. Choose the threshold deliberately: +15% pays more, +19% is calmer.**
Near-band (>= +19%, not locked) has 519 trades, Sharpe **7.96**, DD -19.7%,
monthly +7.90% at full size and +2.33% at 25%/name. The 15-19% middle band is
where the drawdown lives: 588 trades, Sharpe 3.02, DD -36.8%, +2.49%/month at
full size. Widening the rule from +15% to +19% cuts drawdown by about a third and
loses about a quarter of the return. Treat this as a separate trial (one more
look at the same data), not a free upgrade.

**7. Align live order size with the backtest's sizer.**
`delivery_swing.py:494,537` sizes every pick as `capital / max_slots // price`,
i.e. **equal notional regardless of stop distance**. The backtester sizes from
`risk_per_trade` (0.5%) and caps at `max_position_pct`, so a 3%-stop name gets
more notional than an 8%-stop name. The live orders therefore do not match the
validated backtest on exactly the dimension (risk per trade) that the caps exist
to control. Use `risk.sizing.Sizer` in the scan, report `risk_inr` per pick, and
re-run the study with risk-based sizing before adopting it - a sizing change
invalidates the headline, so it must be measured, not assumed.

### Tier 2 - research with the highest expected value

**8. Test the top-1% close, not just the top decile.**
The threshold surface in the 7-year study shows `close_pos >= 95` at +15% gives
**+1.76% mean / +1.42% median / 72% win on 836 trades**, against +1.07% / +0.82%
/ 64% at the current top decile. That is a real candidate, but it is a new trial
on the same data; run it as its own walk-forward and let the DSR charge for it.

**9. Add one uncorrelated sleeve only if it earns its slot.**
The gap book is in cash 56% of sessions and only 37% deployed on the rest. That
idle capital is the largest unused asset in the repo. The swing book is the
natural partner (different horizon, different signal), but it is 1W-1M and would
compete for the same overnight risk budget. If the two are combined, cap the sum
of overnight notional, not each sleeve separately. Do **not** fill the idle cash
with ORB, cash BTST, or a new indicator: each has already been measured negative.

---

## 4. Traps: measured negatives that will look like improvements

**Same-session delivery % is lookahead for a 15:25 entry.** Split the gap-carry
sample by delivery quintile and the result is spectacular and monotone: Q1
+0.07%, Q2 +0.57%, Q3 +0.95%, Q4 +1.12%, Q5 +1.95%, Q5-Q1 **+1.88% (t=6.84)**.
But NSE publishes session D's delivery in the evening bhavcopy, **after** the
15:30 close. The entry is the 15:15-15:25 print. Lag delivery one session and the
same split collapses to +0.68 / +0.77 / +1.10 / +1.04 / +1.00, Q5-Q1 **+0.31%
(t=1.20)**, non-monotone. The same-session version is exactly the relative-volume
trap already documented for ORB; do not build it. (Both halves of this test are
in `scripts/gap_carry_monthly.py`.)

**The futures cost cut is not available for this signal.** Only **61 of 1,107**
gap-carry trades (6%) are in names on the current NSE F&O list. Restricting to
F&O cuts the book to 57 sessions and **+0.11%/month** at 25% per name on the
30 bp stack (+0.15% at 8 bp). The delivery bill is unavoidable for the edge that
exists. (Current F&O list, so the 6% is if anything generous: names added
recently were not tradeable earlier.)

**The 16 bp `indian_equities` cost stack is an intraday stack.** Cash delivery is
~26-31 bp round trip. Any daily/delivery study that runs on the market default
without the preset's 40 bp override is 10-15 bp per trade optimistic - which is
the entire edge of several strategies in this repo. `indian_delivery_swing`
overrides it correctly; ad-hoc `tvlab study --market indian_equities` runs do not.

**Trailing stops and breakeven are negative here.** 2.0-ATR trail -1,642 vs
-1,251 baseline; breakeven at 1R -1,534, and it cuts the win rate from 29.0% to
21.9%. Already measured, do not re-derive (`docs/PROFITABILITY_BACKLOG.md`).

**"Green every day" does not exist in this data.** Even the hindsight ceiling is
56.7% of name-days up open-to-close. ORB's best case is 40% green days with an
8-loss run. A +3%/month book with 69/83 positive months is the realistic shape.

---

## 5. Code-level defects worth fixing

| file:line | defect | effect | fix |
|:--|:--|:--|:--|
| `src/tvlab/pipeline.py:422` | portfolio trade table is not scaled by allocation weights | `expectancy`, `total_fees`, `avg_fee_per_trade` overstated ~Nx on a multi-symbol book | scale `pnl`/`fees` by the symbol weight (or add portfolio-level fields) and pin the identity in a test |
| `src/tvlab/backtest/metrics.py:240` | `monthly_returns` uses `pct_change()` on month-end equity, dropping the first month | a 3-month run reports 2 months; the first month is invisible in every monthly table | compute the first month from the first bar to its month end |
| `src/tvlab/screener/delivery_swing.py:494,537` | `slot_cap // price` ignores the stop distance | live order size differs from the backtest's risk-based size | use `Sizer.size()` and report `risk_inr` |
| `src/tvlab/screener/global_scan.py:245,297` | overnight watch is the +1..+8% bucket | it is the bucket measured anti-predictive in cash delivery | add the +15% gap rule as the delivery/cash watch; keep +1..8% labelled futures-only |
| `config/markets/indian_equities.yaml` | `fee_bps 3 + slippage 5` | 16 bp, intraday-calibrated; daily delivery work at this cost is optimistic | document the delivery stack per run, or add a `costs.delivery` profile |
| `config/presets/indian_delivery_swing.yaml` | headline validation was unartifactied and does not reproduce | design +3.4% CAGR / -31.4% DD fails the preset's kill criterion | preset marked do-not-trade; artifacts in `config/presets/indian_delivery_swing.*` |

---

## 6. Plan with kill criteria

**Week 1**

- Delivery-swing study reproduced (item 2) and the design window fails its own
  kill criterion: stop trading the preset and keep the guide/header honest.
- Run the gap-carry monthly measurement on the current panel (item 1); paper
  trade the live 15:15 list for 20 sessions.
- Fix the two reporting defects (items 3 and the monthly first month).

**Weeks 2-4**

- Add the causal regime filter to the gap sleeve and record the live list in the
  daily journal (item 4).
- Ship the gap watch in the package, sized at 25% per name, with the 30 bp cost
  shown per trade (item 1).
- Align the delivery scan's order size with the backtest sizer, and re-run the
  delivery study with that sizing before adopting it (item 7).

**Month 2**

- One threshold trial at a time: +19% near-band, then close_pos >= 95 (items 6,
  8). Each gets its own walk-forward and its DSR trial count; keep only what
  survives the out-of-sample half.
- Kill the gap sleeve if 100 live/paper trades net <= 0, or if its median month
  is negative for three consecutive months. The swing preset is already killed
  by the design window (item 2); the secondary criterion (hold-out CAGR < 10% or
  DD > 20%) passes at +15.5% / -9.0%, but it cannot overrule a failed design.

**What not to do**

- Do not add ORB, cash BTST, MCX, VWAP ranking or a reversal filter to the daily
  list. Each has been measured negative here, and adding them multiplies the
  trial count without adding an edge.
- Do not size the gap sleeve above 50% per name without accepting a >20%
  drawdown; the tail is a limit-down open, not a stop.
- Do not use same-session delivery % as a filter for a 15:25 entry.

---

## 7. Reproduce

```
# the new monthly measurement (read-only, writes output/gap_carry/)
PYTHONPATH=src .venv/Scripts/python.exe scripts/gap_carry_monthly.py

# the nightly list, from the newest bhavcopy
PYTHONPATH=src .venv/Scripts/python.exe scripts/gap_carry_scan.py

# the live 15:15-15:25 list (needs Fyers credentials)
PYTHONPATH=src .venv/Scripts/python.exe scripts/gap_carry_scan.py --live

# the full test suite
PYTHONPATH=src .venv/Scripts/python.exe -m pytest -p no:cacheprovider
```

The measurement script self-checks against the documented baseline (1,107
trades, +0.93% net) and prints a NOTE if the panel has drifted; it does not
silently redefine the number.
