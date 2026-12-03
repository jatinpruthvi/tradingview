# Handoff — resuming this project with a different model

Written 2026-12-01. This is a distilled handoff, **not** a verbatim transcript: it
carries the decisions, the measured numbers with their provenance, and the exact
state of the tree. Read this file first, then the two docs it points at
(`docs/MCX_COMMODITIES.md`, `docs/SIGNAL_QUALITY_PLAN.md`).

## Paste this to the next model

> Repo: `tvlab` (Python quant backtester, Windows, Git Bash). Read
> `docs/HANDOFF.md` first, then `docs/MCX_COMMODITIES.md`. Do not weaken the NSE
> options strategy or its presets/tests; MCX work must stay additive. Run tests
> with `PYTHONPATH=src .venv/Scripts/python.exe -m pytest -p no:cacheprovider`.
> Scratch work goes in the gitignored `output/`. Do not push.

---

## 1. What this project is

`tvlab` backtests intraday strategies across markets (Indian equities/options,
US equities, forex, crypto, and now MCX commodities). It is a *measurement*
project: the culture is that no strategy is called a winner without numbers, and
that synthetic or fixture data can never support a claim about real edge.

Layout that matters:

| path | role |
|:--|:--|
| `src/tvlab/strategy/setups.py` | `OpeningRangeBreakout` (ORB) — the strategy under test |
| `src/tvlab/pipeline.py` | `run_study()` / `run_symbol()` — the backtest entry point |
| `src/tvlab/portfolio/allocate.py` | weighting + caps (`apply_caps`) |
| `src/tvlab/backtest/options_sim.py` | NSE option-buying sweep (`run_option_study`) |
| `src/tvlab/screener/options_scan.py` | live option scanner |
| `src/tvlab/data/base.py` | `bars_per_year`, `market_session`, `market_clock`, `normalise_market` |
| `src/tvlab/data/mcx.py` | MCX contract layer (expiry, lots, rolls) |
| `src/tvlab/data/store.py` | data dispatch + parquet cache in `data/cache/` |
| `config/markets/*.yaml`, `config/presets/*.yaml` | per-market and strategy presets |
| `tests/fixtures/mcx/` | 6 seeded random-walk MCX CSVs (30 sessions from 2026-11-02) |
| `docs/MCX_COMMODITIES.md` | the MCX work log: caps bug, ROI, variants, power test, export format |
| `docs/SIGNAL_QUALITY_PLAN.md` | the NSE option-scan improvement plan |

## 2. Where the tree stands

- Branch `main`, **clean**, nothing pushed.
- 5 commits of MCX work on top of `8aa90cd` (pre-MCX baseline):

| commit | what |
|:--|:--|
| `94d3ce6` | MCX market profile/preset/session clock; also scan-candidate persistence for NSE veto scoring |
| `97e2df7` | MCX contract layer `data/mcx.py`, session guard, fixture + generator, A/B isolation harness, 13 tests |
| `c24d687` | MCX preset trades all 5 contracts; `test_every_contract_in_the_preset_can_trade`; ROI doc |
| `3f5f6b9` | variant sweep on the corrected MCX book (15 trials, none selectable) |
| `affa016` | `tests/test_mcx_power.py` (5 tests) + doc sections "A power test" / "Pulling real bars" |

- **Full suite: 980 passed, 32 skipped, exit 0** (~69 s). Verified after the last commit.
- Option strategy isolation verified by A/B (`scripts/ab_option_isolation.py`): same
  bars through the pre-MCX tree and HEAD, 15 option configs × 6 symbols — every row
  byte-identical; ORB equity study identical for `equal` and `inverse_vol`
  allocation. The **only** differing field is a diagnostic,
  `cfg_periods_per_year` (105,120 → 18,900, the correct value for 5m NSE). It
  cannot reach option numbers because `options_sim.py` calls `bars_per_year()`
  directly (lines 334, 688), never `cfg.periods_per_year()`.

### Known-different things to be aware of (not MCX-caused, but in these commits)

1. Live option scanner defaults changed: `max_chase_ratio` 0.50 → 0.75,
   `stop_mode` `midpoint` → `midpoint_on_wide` (justified in
   `docs/SIGNAL_QUALITY_PLAN.md` item 1, measured by variants). Affects the **live
   scan**, not the option backtest.
2. ORB variant suite grew 12 → 14 (`midpoint_stop`, `breadth_aligned`), so the
   deflated-Sharpe hurdle on NSE variant runs is slightly higher; the reference
   row is now pinned to `baseline`.
3. `--market commodities` now resolves to MCX, not forex. Spot metals stay
   `forex` / `metals`.

## 3. Cost structure (the decisive number)

Round trip = 2 × (fee_bps + slippage_bps), from the market YAMLs:

| market | round trip | friction as % of a ~0.57% stop |
|:--|--:|--:|
| forex (incl. XAUUSD spot gold) | **5 bp** | ~9 % |
| MCX commodities | **10 bp** | ~17.5 % |
| indian_equities | 16 bp | ~28 % |
| crypto | 30 bp | — |

MCX also carries CTT (0.01 % on the sell side of non-agri futures ≈ 1 bp),
exchange/GST/stamp, rolls, and spreads that widen after 19:00 IST — so 2 bp
slippage there is optimistic.

## 4. MCX: what was built, what was measured, why it is parked

Built: an MCX market profile (09:00–23:30 IST, 43,848 5m bars/yr, free shorting,
monthly rolls), a contract layer, a session guard, an `mcx_orb` preset, a fixture,
and a power test. Portfolio-construction fixes were made **only** in MCX config:
`max_open_positions: 5`, `max_correlated_positions: 3` (bullion complex is 3 wide),
`max_position_pct: 1.0` (the engine sizes from full equity *then* multiplies by
weight, so 25 % of a 20 % slot was 5 % of equity).

Measured on the corrected book (fixture, **seeded random walk**):
112 trades, return −3.08 %, net P&L −₹4,454, max DD 3.16 %, Sharpe −9.14,
PF 0.42, win 26.8 %, mean exposure 4.77 %, peak 86.9 %, friction 0.175 R/trade
(1.69 % of equity per 30 sessions). This number says **nothing** about whether MCX
ORB has edge — a random walk must show ~0 gross and negative net. Do not present
it as a forecast.

Power test (`tests/test_mcx_power.py`): plants 0/1/2 bp-per-bar drift into
MCX-shaped bars and checks the backtest recovers it. Control loses
(−0.55/−0.22/−0.05 R), planted runs are monotone in drift (+0.63/+0.46/+0.74 R,
PF 1.97/1.89/2.69), and recovery is 56 % (35–68 %) of the planted `d*bars/stop`.
So the pipeline is not broken — it can find an edge that exists.

**Why parked:** MCX costs are 2× forex and ~17.5 % of the risk budget per trade.
User's decision rule: if MCX costs more than forex commodities, stop. It does, so
MCX is stopped unless a real-bars run shows gross expectancy > 0.175 R/trade or a
broker stack under ~6 bp round trip.

**Blocker for any real MCX verdict:** ~60 sessions of real 5m GOLD/CRUDEOIL bars.
The export format is documented in `docs/MCX_COMMODITIES.md` ("Pulling real bars"):
one file per contract named as in `universe.symbols` (`GOLD27JAN.csv`),
header `timestamp,open,high,low,close,volume`, **offset-bearing timestamps
mandatory** (`+05:30` or `Z`), bars stamped at bar open 09:00…23:25; parquet is
`<SYMBOL>_5m.parquet` with a UTC index named `timestamp`. Trap, measured: a
1,392-bar export read as naive UTC lands on 14:30–23:25 IST and the session guard
silently drops 528 bars (38 %).

## 5. ORB across asset classes — measured so far

> **Correction (2026-12-01).** The NSE table below is **not ORB**. The scratch
> script loaded `load_config(style="intraday")` without selecting a strategy, so
> it ran the style default, `smc_trend`; its HINDALCO row (5 trades, net 123.5)
> reproduces exactly under `smc_trend`. The consolidated cross-asset ORB screen
> (plain rule, complete sessions only, risk-sized single-name accounts) is in
> `docs/ORB_SCREEN.md` and `docs/orb_screen.csv`. The numbers below still describe
> `smc_trend` on this cache, which is a different hypothesis.

### NSE, real 5m bars (measurement-backed)

16 symbols, ~2,800 bars each (~41 sessions, 2026-10-05 → 2026-12-01), 87 trades:

| symbol | trades | gross ₹ | fees ₹ | net ₹ |
|:--|--:|--:|--:|--:|
| HINDALCO | 5 | +198.7 | 75.2 | +123.5 |
| BHARTIARTL | 5 | +197.0 | 75.3 | +121.7 |
| M&M | 5 | +142.6 | 75.2 | +67.4 |
| TCS | 5 | +112.6 | 75.0 | +37.6 |
| AXISBANK | 7 | +138.2 | 105.2 | +33.0 |
| SUNPHARMA | 3 | +30.3 | 44.0 | −13.7 |
| INFY | 5 | −4.6 | 74.9 | −79.5 |
| ITC | 3 | −20.7 | 44.9 | −65.6 |
| RELIANCE | 3 | −32.3 | 44.9 | −77.2 |
| HDFCBANK | 4 | −34.4 | 59.9 | −94.3 |
| KOTAKBANK | 8 | −65.4 | 119.4 | −184.8 |

Basket: gross **+₹830**, fees **₹1,303**, net **−₹473**. Gross per trade ₹9.5 vs
cost per trade ₹15.0 — the rule earns ~64 % of its own bill. 10/19 rows
gross-positive, 5/16 distinct names net-positive. **5 trades per symbol is noise**;
do not promote a leader off this table.

Longer prior sample (ORB docstring): 60 NSE names × 60 sessions, 3,510 breakouts,
gross **+13.4 bp/day, t = 3.23**, net −2.6 bp at the 16 bp NSE round trip. That is
the only non-noise gross edge found in the project, and it does not survive costs.

### Crypto — no real intraday series

Only BTC/USDT **4h** (74 cached files, but all 74 are byte-identical copies of a
single 200-bar series priced near 100 — a test fixture, not market data) and
daily, plus ETH/SOL 4h *synthetic*. The only real-looking cached crypto series is
BTC daily (120 days, ~$47.5-52.4k). No 5m anywhere. The screen pulls real 4h bars
from Binance instead. A day-anchored ORB on 4h bars (00:00 UTC boundary, opening range =
first bar, `exit_tod` 23:55, `session_tz` UTC, `range_bars` 1) is a **coarse
proxy**: crypto has no opening auction, so the "open" is a bookkeeping boundary,
not an event. Label it as a proxy anywhere it is shown.

### US equities — no intraday data yet

Only daily Yahoo/cache. 5m needs a fresh pull (`yfinance`/`yahoo_chart` source may
be unreachable in this environment — untested as of this writing).

### Forex — untestable, not merely untested

Zero price series in the repo. 24h market with no opening auction, so ORB would
need a London/NY session anchor the repo does not model for FX.

Structural conclusion: ORB belongs on session-bounded exchanges with a real opening
aucation (NSE, US equities, MCX). FX and crypto are the worst fit, not the best.

### BTST — buy the closing print, sell the next open (`docs/BTST.md`)

Same cache, same 33 complete sessions, 16 names. The signal is long when the
15:15 close is +1% to +8% over the previous official close; buy at the 15:25
close print, sell at the next 09:15 open (engine column `exit_open`, a
market-on-open fill). 125 trades over 386 actionable name-days; the gap table is
built independently from the bars and the screen asserts it reconciles with the
engine to 0.1 bp.

| regime | gross/trade | bill/trade | net/trade | mean account | net+ |
|:--|--:|--:|--:|--:|--:|
| cash delivery | +15.5 bp | ~31 bp | **−15.5 bp** | **−1.19%** | 4/16 |
| stock futures | +15.5 bp | ~8.2 bp | **+7.3 bp** | **+0.58%** | 9/16 |
| buy & hold | - | - | - | +15.32% | - |

The unconditional overnight drift on this window is +8.6 bp, so the futures row
is that drift, not stock selection. Two data facts worth keeping: closing
strength is anti-predictive (top-quartile close = −2.8 bp, 43% win), and the big
gaps follow *down* days but with no daily t-stat (0.21). The practical result is
the cost test: 31 bp is a hurdle almost no signal clears in cash delivery.

**A config bug was found and fixed on the way.** `load_config` layer-merged the
style's `strategy.params` underneath a preset that switched strategy, so this
preset inherited `smc_trend`'s eleven parameters *and* `entry: 1m` - which is why
it took zero trades from the CLI while working in-process. `src/tvlab/config.py`
now replaces the parameter map when a layer switches strategy (presets that keep
the style's strategy still inherit its compatible defaults), pinned by
`tests/test_config_preset_switch.py`. While chasing it, `test_mcx_power`'s
zero-drift control was found asserting `avg_r < 0` per seed - an outlier one-lot
can flip a seed's average R while the book still loses; it now asserts the book
loses (`ret_pct < 0`, `pf < 1`) and leaves avg_r's sign to the planted arms.
Both behaviours were confirmed identical before and after the config fix.

## 6. Next task (was in flight, interrupted)

**Done (2026-12-01):** `scripts/orb_screen.py`, `docs/ORB_SCREEN.md`,
`docs/orb_screen.csv`. Two changes to the task below, both forced by the data:
network is reachable here (the US 5m pull works, and crypto 4h comes from
Binance), and `exit_tod 23:55` never matches a 4h bar, so the crypto proxy exits
at 20:00 UTC — the open of the day's last bar — instead of carrying positions
until the stop.

One consolidated per-instrument ORB screen covering every asset class with usable
data, as a single artifact (CSV + short markdown), ranking each symbol by
net-of-cost result with trades, gross, fees, net, and a go/no-go verdict, and
stating per class whether it is measurement-backed, proxy, or blocked:

- **NSE** — real 5m, as in §5 (measurement-backed).
- **MCX** — run the fixture via the `mcx_orb` preset (fixture-derived; label it so
  it is never read as evidence about real edge).
- **Crypto** — BTC/USDT 4h, day-anchored proxy, explicitly labeled.
- **US equities** — make **one bounded** attempt to pull 5m bars (record the
  attempt + the exact error); if unreachable, mark data-blocked with that reason
  rather than inferring from absence.
- **Forex** — untestable, reason stated.

Constraints: no changes to strategy modules, option strategy code, or MCX strategy
code; full suite must still pass; scratch in `output/` if not committing.

A working scratch script from the NSE-only pass already exists at
`output/orb_screen.py` (exports cached 5m series to CSV, runs `run_study` per
symbol, adds `gross = net + fees`). Its output is `output/orb_screen/screen_indian_equities.csv`.

## 7. Conventions, commands, gotchas

- Tests: `PYTHONPATH=src .venv/Scripts/python.exe -m pytest -p no:cacheprovider`
  (no `-q`; ~69 s).
- CLI: `PYTHONIOENCODING=utf-8 COLUMNS=140 PYTHONPATH=src .venv/Scripts/python.exe -c "from tvlab.cli import cli; cli()" <cmd>`
- MCX run:
  `study --market mcx_commodities --style intraday --config config/presets/mcx_orb.yaml --data-source csv --set data.csv_root=tests/fixtures/mcx --no-walk-forward --no-monte-carlo`
- A/B isolation: `scripts/ab_option_isolation.py --mode options|study --out <json>`;
  run once with the repo `PYTHONPATH` and once with a `git archive <baseline>` tree.
- Injecting in-memory frames into `run_study`: copy the `_StubStore` pattern from
  `tests/test_signal_quality.py`.
- Git Bash on Windows: POSIX syntax, forward slashes, heredocs for long commands.
- Pre-existing quirks (shared with options, deliberately left alone):
  `total_return_pct` and `net_pnl` use different bases (the curve starts at
  ₹98,584, not ₹1,00,000); `total_fees` is summed before the position weight.
- `data/cache/MCX_*.parquet` is **MCX India Ltd the listed stock**, not commodities.
- Do not push. Do not weaken or gate the existing options strategy, its presets or
  its tests. Anything shared must be opt-in with defaults preserved.

## 8. Closed questions (measured - do not reopen)

**Can a <=20% move be bought BEFORE it jumps?** No. Scratch study
`output/firstleg_continuation.py` over `output/bhav_long` (1,710 unique sessions
from 1,804 files, Jan-2020 -> Nov-2026, 3,486 symbols):

- Rule: the day closes +5..15% (so not band-locked), close in the top 15% of its
  range, >=Rs20cr turnover -> buy the **next open**, sell at the close of day t+h,
  0.30% per side.
- 17,114 candidates, median 8 per session, 86 sessions had none.
- Net of 0.60% round trip on close-to-close: h1 median **-1.09%** (win 42%),
  h3 **-1.15%** (win 45%), h5 **-1.04%** (win 47%); net 10th pct
  -4.44 / -7.27 / -8.92%. Negative in every calendar year at every horizon.
- Controls (h3, net median): any liquid stock-day -0.81%; the same +5..15% bucket
  without the close-in-range / turnover filters -1.50%. The "closed strong"
  filter makes the result worse, not better.
- You pay a median **+0.52%** overnight gap at entry and the day then closes
  below the open (42% win at h1): the measured move is the gap, and buying it
  loses. That is the same money the gap-carry trade already harvests.

Conclusion: the pre-jump hunt is closed on evidence. The only measured positive
edge stays the post-jump **gap carry** (buy the event close, sell the next open:
+0.70% median, 63% win, 1,108 trades; `docs/BTST.md`,
`scripts/gap_carry_scan.py`), and it should be forward-tested, not re-derived.
