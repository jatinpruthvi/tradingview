# BTST: buy today's close, sell tomorrow's open

Status: **a screen, not a validation.** 16 liquid NSE names, 32 overnight gaps
each (2026-10-12 → 11-30), one regime. The finding is about cost structure, not
about a hidden edge: the signal is worth about **+15 bp per trade**, the cash
delivery bill is **31 bp**, and the same trades in stock futures clear at
**+7 bp** - which is roughly the unconditional overnight drift of a rising
market, not stock selection.

The per-name rows are not committed: they are computed from the cached 5m bars,
and a fixture or cache is never evidence in this repo. Regenerate everything with
`PYTHONPATH=src .venv/Scripts/python.exe scripts/btst_screen.py`; it writes
`output/btst_screen/btst_screen.csv` alongside the JSON aggregates.

## The rule

| step | when | what |
|:--|:--|:--|
| measure | 15:15 IST | today's move from the previous official close; where 15:15 sits in today's range |
| gate | 15:15 | long only if the move is between +1% and +8% (skip flat days and limit-up blow-offs) |
| buy | the 15:25 bar's open | the official closing print - a market-on-close order |
| sell | the next session's 09:15 open | the first print of tomorrow, via the engine's `exit_open` column |

Long only (the cash segment cannot short overnight and a delivery sale needs no
borrow), no stop (the risk is the gap; a stop is not a resting exchange order
across an auction), sized at 100% notional per name in a single-symbol account.

`signal_tod: 15:15` is not a preference. On NSE's 5m chart feed the last real bar
is 15:15 and the 15:25 bar is a flat close-print marker; the engine's next-open
fill therefore lands on the closing price. On a feed with a real 15:20 bar, set
`signal_tod: "15:20"`.

The strategy is `buy_today_sell_tomorrow` in
[`src/tvlab/strategy/setups.py`](../src/tvlab/strategy/setups.py); the presets are
[`indian_btst_delivery.yaml`](../config/presets/indian_btst_delivery.yaml) and
[`indian_btst_futures.yaml`](../config/presets/indian_btst_futures.yaml).

## The cost arithmetic is the whole result

Per side, in bps of notional:

| component | cash delivery | stock futures |
|:--|--:|--:|
| STT | 10.0 (both legs) | 0.625 (sell only, 1.25 total) |
| exchange txn | 0.3 | 0.19 |
| stamp duty | 0.75 (buy only) | 0.1 (buy only) |
| DP charge | ~1.8 (sell only, on ₹50k) | - |
| brokerage + SEBI + GST | ~0.1 | ~0.6 |
| **statutory/brokerage** | **~13.0** | **~1.6** |
| slippage | 2.5 | 2.5 |
| **round trip** | **~31** | **~8.2** |

The DP charge is absolute, so the cash bill falls to ~29 bp on a ₹1 lakh
position; it never falls below the 20 bp of STT. This is the same 30 bp that
makes delivery swing trading in India expensive, and it is 3.4x the MIS bill the
intraday presets pay.

## Results

16 names, 33 sessions, 386 actionable name-days, 125 trades (7.8/name). Each name
is its own ₹100k account at 100% notional; the risk governor is neutral in this
run, because the question is the signal, not a book policy.

| regime | gross/trade | bill/trade | net/trade | win (gross → net) | mean account | net+ |
|:--|--:|--:|--:|:--|--:|--:|
| cash delivery | +15.5 bp | 31.0 bp | **−15.5 bp** | 53.6% → 32.8% | **−1.19%** | 4/16 |
| stock futures | +15.5 bp | 8.2 bp | **+7.3 bp** | 53.6% → 50.4% | **+0.58%** | 9/16 |
| buy & hold | - | - | - | - | **+15.32%** | - |

Over 32 gaps the compounding was +1.22% per name gross, and the two cost stacks
turn that into −1.19% and +0.58%. The spread across names is wider than either
mean: futures results run from HDFCBANK +6.08% and SUNPHARMA +3.91% down to
BAJFINANCE −6.00% and M&M −1.06%, on 5-12 trades each. At that trade count a
per-name row is noise; only the pooled 125 trades are worth reading.

The benchmark is unforgiving: a +15.3% month, and a rule that is long every
qualifying night captured **1.2%** of it gross. Most of the rally happened
intraday.

## What the gap data says, cut by cut

Measured directly from the bars, independent of the engine; the `day >= +1%` row
is exactly the backtest's 125 trades (the screen asserts they reconcile to 0.1 bp).

| cut | n | mean | median | win | t (by day) | cash net | futures net |
|:--|--:|--:|--:|--:|--:|--:|--:|
| all actionable days | 386 | +8.6 bp | 0.0 bp | 49.0% | +0.88 | −22.4 bp | +0.6 bp |
| day ≥ +1% | 125 | +15.5 bp | +8.5 bp | 53.6% | +1.80 | −15.5 bp | +7.5 bp |
| day ≥ +1.5% | 91 | +17.9 bp | +4.4 bp | 52.7% | +1.85 | −13.1 bp | +9.9 bp |
| day ≥ +2% | 61 | +14.7 bp | +3.1 bp | 50.8% | +1.65 | −16.3 bp | +6.7 bp |
| close in top quartile | 136 | −2.8 bp | −6.0 bp | 43.4% | +0.22 | −33.8 bp | −10.8 bp |
| close in bottom quartile | 100 | +14.1 bp | +11.5 bp | 52.0% | +0.57 | −16.9 bp | +6.1 bp |
| day ≥ +1% and close ≥ mid | 115 | +12.0 bp | +4.4 bp | 52.2% | +1.52 | −19.0 bp | +4.0 bp |
| day ≤ −1% | 81 | +20.2 bp | +32.4 bp | 55.6% | +0.21 | −10.8 bp | +12.2 bp |

Three things fall out:

1. **The unconditional overnight drift is +8.6 bp.** That is the real benchmark
   for any BTST claim; a rule that "works" in futures at +7.3 bp is not beating
   it, it is *being* it. The 15.5 bp conditional figure is 1.8x the drift, and
   its t of 1.80 over 28 days is a hint, not evidence.
2. **Closing strength is anti-predictive here.** The top-quartile close row is
   the worst in the table (−2.8 bp, 43% win); the momentum that matters is the
   day's return, not where it closed in the range. The classic "strong close →
   gap up" story does not survive this sample.
3. **The biggest gaps follow down days, and they are not a daily edge.** The
   `day ≤ −1%` row averages +20 bp but its t by day is 0.21: the mean is a few
   violent reversals, not a repeatable nightly effect. It is also the opposite
   trade to the one implemented (long momentum), and the cash bill still eats it.

## What this means for a real BTST trade

* **In cash delivery, do not run this.** 125 trades, 4 of 16 names positive, and
  the average trade loses 15 bp before the account compounds down 1.2%. No
  parameter in the screen fixes a 31 bp bill against a 15 bp signal.
* **In stock futures it clears, barely.** +7 bp/trade, +0.58% per name over a
  month, 9 of 16 positive. That is not a business; it is the market's overnight
  drift with extra steps and gap risk. The case for futures BTST is cost, not
  alpha, and it disappears if the drift does.
* **The honest use is as a cost test.** If a signal cannot clear 31 bp in cash,
  no amount of stock selection will save it. Run any future BTST idea through
  both presets first; the gap between the columns is the strategy's real hurdle.

## A config bug this uncovered (fixed, with tests)

The preset ran fine in-process but took **zero trades from the CLI**:
`load_config` layer-merges every YAML, so the preset inherited `style: intraday`'s
`entry: 1m` - and there are no 1-minute bars in the CSV root, so the strategy got
nothing to read. Worse, the style's eleven `smc_trend` parameters were merged
underneath the preset's nine, so `cfg.strategy.params` held both sets and
`build_strategy` was one `params_for` check away from feeding another strategy's
noise to this one.

The fix is in [`src/tvlab/config.py`](../src/tvlab/config.py): when a later layer
names a *different* strategy with its own `params`, the map it ships replaces the
previous strategy's map instead of merging into it, and `params_for` follows the
new name. Presets that never switch strategy (`indian_orb_mis`, `mcx_orb`) still
inherit the style's compatible defaults, exactly as before. Pinned by
[`tests/test_config_preset_switch.py`](../tests/test_config_preset_switch.py).

## Limits

- **32 overnight gaps, one month, one regime.** A +15.3% melt-up. There is no
  walk-forward, no hold-out, no deflated Sharpe. The repo's own scoring floor is
  8 trades per name; 10 of 16 names are at or below it.
- **The 15:15 decision bar is not the close.** The real close print is 15:25;
the last ten minutes are not in the feed's real bars. A live BTST places its
market-on-close order later, and the last ten minutes can move the day's return
across the +1% gate (the return is measured at 15:15 here).
- **No basis.** The futures rows use cash prices. A future trades at a basis to
  cash and the basis converges into expiry; one night is small, not zero.
- **No borrow, no circuit limits, no auction mechanics.** A stock that closes at
  the upper circuit cannot be bought at the print; one that gaps through a lower
  circuit cannot be sold at 09:15. Neither is modelled.
- **The close print is a marker.** The feed's 15:25 bar is flat (open = high =
  low = close). Fills at its open are the official close, but the bar carries no
  intrabar information, so no stop or target could be simulated there.
- **Five of 38 sessions are truncated** (last real bar 15:10-15:15, no 15:15
  decision bar) and are not samples; the screen keeps the 33 complete sessions
  and drops the final session's entry, which has no tomorrow to sell into.
- **Costs are a schedule, not a fill.** 2.5 bp per side of slip is an assumption;
  a 15:25 market order in a thin name can do worse, and the DP charge depends on
  position size.

## Reproduce

```
PYTHONPATH=src .venv/Scripts/python.exe scripts/btst_screen.py
```

Writes `output/btst_screen/btst_screen.csv`, `aggregates.json`, `conditional.json`
and the exported bars.
The script refuses to write the CSV if any entry is off the close print, any
next-open exit is off 09:15, `gross − cost ≠ net`, or the independent gap table
disagrees with the engine's trades.
