# Delivery swing: what the preset's numbers actually reproduce to

Reproduction of the claim in `indian_delivery_swing.yaml`, the weekly
fundamental + daily COMBO rules in `src/tvlab/screener/delivery_swing.py`, and the
`docs/DAILY_TRADING_GUIDE.md` section C. Written 2026-12-03 against `main`.

**Verdict: the design window fails the preset's own kill criterion
(`>= +20% CAGR` and `<= 27% DD`), so the preset should not be traded.** The
hold-out does reproduce, within about 5 pp, net of the full 40 bp stack - but the
hold-out is the half the claim was tuned on (`+20.7%` is quoted in the preset
header, i.e. it was not a locked hold-out in practice). The rules as written
also lose to simply holding the same survivor panel in the design window, at zero
cost. Numbers below are net of 40 bp round trip unless labelled gross, and the
artifacts are next to this file as `indian_delivery_swing.trades.csv`,
`indian_delivery_swing.equity.csv` and `indian_delivery_swing.summary.json`.

---

## How to reproduce

```
# 1. fetch daily adjusted bars (cached, one parquet per symbol)
PYTHONPATH=src .venv/Scripts/python.exe scripts/delivery_swing_fetch.py

# 2. run both windows and write the trades/equity/summary next to the preset
PYTHONPATH=src .venv/Scripts/python.exe scripts/delivery_swing_study.py

# 3. friction decomposition (same run, no writes)
PYTHONPATH=src .venv/Scripts/python.exe scripts/delivery_swing_study.py --cost-bps 0 --no-write
```

Panel: 241 of the 238-ish claimed weekly `NIFTY 500` fundamental survivors that
also have `>= 1400` daily bars (20 sectors), Yahoo **adjusted** daily bars,
2021-01-01 to 2026-11-27, long only. `^NSEI` in this panel returns **+7.85%**
over 2025-01-01..2026-11-27, which matches the claim's `+8.3%` for the same
window to 0.5 pp - so the panel and the window are right, and the divergence
below is in the rules, not in the market data.

## Results

| window | book | total | CAGR | max DD | Sharpe | trades | win | PF | avg R |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Design 2021-2024 | **claim** | +148.4% | **+26.2%** | -26.5% | 1.08 | 537 | - | - | - |
| Design | **reproduced, 40 bp** | +14.4% | **+3.4%** | **-31.4%** | 0.28 | 463 | 41.0% | 1.06 | +0.11 |
| Design | reproduced, 0 bp | +45.2% | +9.8% | -29.4% | 0.60 | 466 | 43.1% | 1.17 | +0.12 |
| Design | equal-weight survivors, 0 bp | +342.9% | +45.1% | -17.0% | - | - | - | - | - |
| Design | `^NSEI` price | +37.5% | +10.9% | -16.5% | - | - | - | - | - |
| Hold-out 2025-2026 | **claim** | +42.6% | **+20.7%** | -13.7% | 1.18 | 216 | 48.6% | - | - |
| Hold-out | **reproduced, 40 bp** | +31.6% | **+15.5%** | **-9.0%** | 1.06 | 221 | 41.6% | 1.29 | +0.17 |
| Hold-out | reproduced, 0 bp | +44.2% | +21.2% | -8.5% | 1.40 | 219 | 43.8% | 1.41 | +0.19 |
| Hold-out | equal-weight survivors, 0 bp | +22.0% | +11.0% | -16.8% | - | - | - | - | - |
| Hold-out | `^NSEI` price | +7.9% | +4.1% | -15.6% | - | - | - | - | - |

Exposure is 89.8% (design) and 90.0% (hold-out); average hold is 10.3 and 10.5
bars. `max_position_pct: 0.125` x 8 slots = 100% notional, so the book is fully
deployed, no leverage. The two internal checks pass in both windows: every CSV
trade is counted in the summary, and `capital + realised P&L == final equity`
(the study raises rather than reporting a curve that disagrees with its trades).

### Sensitivity: sizing x cost, because the claim is silent on both

| sizing | cost | design CAGR | design DD | hold-out CAGR | hold-out DD | hold-out trades |
|:--|--:|--:|--:|--:|--:|--:|
| compound 12.5% of equity | 40 bp | +3.4% | -31.4% | +15.5% | -9.0% | 221 |
| compound 12.5% of equity | 0 bp | +9.8% | -29.4% | +21.2% | -8.5% | 219 |
| fixed 12.5% of initial | 40 bp | +7.5% | -33.2% | +16.0% | -8.9% | 216 |
| fixed 12.5% of initial | 0 bp | +9.4% | -31.1% | +20.3% | -8.4% | 216 |
| **claim** | 40 bp | **+26.2%** | -26.5% | **+20.7%** | -13.7% | 216 |

The best design CAGR across the four variants is +9.8%, 16.4 pp below the claim,
and all four are well through the 27% DD bar. The hold-out is different: fixed-notional sizing produces
exactly the claim's 216 trades, Sharpe 1.19 at 40 bp (claimed 1.18) and +20.3%
CAGR at 0 bp (claimed +20.7%). That is strong evidence the original used
fixed-notional sizing and charged less than the full 40 bp round trip - but it is
a diagnosis, not a validation: the design half fails under every variant.

## What the design number is not

The design gap is not the 40 bp stack and not idle cash:

* at **0 bp** the same rules still make +9.8% CAGR (DD -29.4%) - 16.4 pp of CAGR
  short of the claim and still through the 27% DD bar; fixed-notional sizing is
  no better on this test (+9.4% at 0 bp, DD -31.1%);
* there is no cash to deploy: 89.8% of sessions are in the market at 100%
  notional, and entries are skipped mostly for slots (1,737) rather than cash
  (19);
* the panel is the claimed one (241 vs 238 survivors) and the same window
  reproduces the claimed `^NSEI` benchmark.

So the claimed `+26.2% CAGR / -26.5% DD` cannot be produced by these rules on
this panel by changing costs or sizing. It needs different entries/exits (or a
different panel); with no artifact committed there is nothing to check that
against. This is the `docs/IMPROVEMENTS.md` item 2 problem: the preset's design
number exists only in the preset header and the guide.

The hold-out is a different story. Net of the full 40 bp stack it makes
**+15.5% CAGR** vs `+20.7%` claimed, and at 0 bp it makes **+21.2%** - i.e. the
claim is almost exactly this reconstruction's **gross** return. With
fixed-notional sizing the match is closer still: 216 trades (claimed 216),
Sharpe 1.19 (claimed 1.18), +20.3% CAGR at 0 bp. The original was most likely
fixed-notional and did not charge the full 40 bp round trip. That still leaves a
win-rate gap: 41.6% here vs the claimed 48.6%, so the original exits probably
took profit more often - a difference that cannot be checked without its trades.

## Year by year, net of 40 bp

| year | design | hold-out |
|:--|--:|--:|
| 2021 | -3.5% | - |
| 2022 | -10.6% | - |
| 2023 | +16.3% | - |
| 2024 | +14.1% | - |
| 2025 | - | +22.5% |
| 2026 to 27 Nov | - | +7.4% |

Design months: 25 of 47 positive, mean +0.39%, median +0.14%, worst -9.58%,
best +14.42%. Hold-out months: 12 of 22 positive, mean +1.24%, median +0.50%,
worst -5.52%, best +9.41%. The 2025 hold-out carries the result; 2026 is
already down to +7.4%.

## Attribution (all windows)

| setup | trades | P&L | avg R |
|:--|--:|--:|--:|
| `DONCHIAN_20` | 580 | +21,190 | +0.11 |
| `SMC_SWEEP` | 104 | +24,841 | +0.24 |

The sweep sleeve earns more per trade but fires rarely (104 of 684, 15%); the
preset's daily engine is effectively the Donchian book. Design exits: 230 stops
(-217,398), 137 targets (+222,441), 74 time exits (+25,284), 14 stop gaps
(-16,207); fees are 20,192 on 100,000 of capital. Two mechanics decide the
result. First, **a target pays +1.90R, not +2.5R**: the stop and target are fixed
from the signal close, the entry is the next open, and the gap you pay takes
about a quarter of the designed reward. Second, at a 41% win rate the book earns
**+0.12R per trade before costs and +0.07R after 40 bp** (risk is ~936 per
position, fee ~46). That is not enough to compound at 26% a year over 116 trades
a year of 12.5% notional. That is the mechanism, not a bad month.

## Caveats

* **Survivorship.** The panel is today's weekly `nifty500_delivery_weekly.json`
  (`as_of_date` in the summary). It deletes every name that failed the
  fundamental filter after 2021 and every delisting, which inflates all returns,
  the equal-weight row included (+45.1% design CAGR is not investable). The
  claimed study is quoted on "fundamental survivors", so if anything the claim
  has the same bias and still fails. The fix is dated fundamental snapshots,
  which the repo does not have.
* **Prices.** Yahoo adjusted daily bars are total-return-ish and not the official
  NSE bhavcopy closes; the claim's engine enters on the bhavcopy print. Delivery
  percentages and fundamentals are not in the panel, so the weekly filter is
  taken from the committed watchlist rather than recomputed for each date.
* **One path, one configuration.** 8 slots, 2 per sector, 12.5% compound sizing,
  gap-aware stops, pessimistic same-bar fills. The ranking and tie-break choices
  are written in the study docstring; they were not tuned on the hold-out.
* **The claim's own kill criterion** (`docs/IMPROVEMENTS.md` item 2) is
  `>= +20% CAGR with <= 27% DD` in the design window. Reproduced: +3.4% CAGR,
  -31.4% DD. **Fail.** Do not trade the preset; if it stays in the tree, its
  header and the daily guide must not present the numbers as validated.
