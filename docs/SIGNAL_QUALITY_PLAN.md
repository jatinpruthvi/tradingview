# Signal-quality plan — eight items, tracked

This file is the resume point. Each item below is one unit of work with its own
status, the evidence it rests on, the file that holds it, and the command that
verifies it. **Read the status table first; it is the only part that changes.**

The ordering is deliberate: items 1-2 and 4 change what the tool does *today*;
items 5, 7 and 8 are research that only becomes trustworthy after 3.

## Status

| # | Item | Status | Where |
|--:|:-----|:------:|:------|
| 1 | Live rule equals a measured rule (`stop_mode`, `max_chase`) | done | `screener/options_scan.py`, `cli.py`, `variants.py` |
| 2 | Persist every candidate with its vetoes | done | `screener/scan_log.py`, `cli.py` |
| 3 | Resolution: 5y of intraday from Dhan | parked - gated, never run live | `data/dhan_history.py`, `data/store.py` |
| 4 | Bar integrity: partial bars, session-keyed cache | done | `data/store.py`, `screener/options_scan.py` |
| 5 | Causal breadth regime gate | done | `screener/breadth.py`, `strategy/setups.py`, `pipeline.py` |
| 6 | 09:45 VWAP-deviation selector replication | cut - killed by its own criterion | (deleted; result kept in `docs/PROFITABILITY_BACKLOG.md`) |
| 7 | Premium stop/target grid | done | `backtest/options_sim.py`, `cli.py` |
| 8 | Limit-fill realism on the option leg | done (measured forward) | `screener/options_scan.py`, `screener/scan_log.py` |

Verification for the six that remain:

```
PYTHONPATH=src .venv/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/test_signal_quality.py tests/test_dhan_history.py
```

Nothing in this list is a strategy claim. Items 5-8 add *measurement*; items 1,
2 and 4 stop the live tool from disagreeing with its own research.

---

## 1. The live rule must equal a measured rule

**Problem.** `options scan` defaulted to `--stop-mode midpoint`, and every
measured ORB result uses `opposite` (baseline) or `midpoint_on_wide` (a variant).
A pure `midpoint` stop sits at the middle of the opening range — half the stop
distance, so half the R — and every downstream threshold is expressed in R:
`--max-entry-r 0.35` fires twice as early, and `premium_stop_pct 0.40` is priced
off a risk distance that never existed in the study. `--max-chase` was 0.50 where
the measured variant used 0.75.

**Change.** Defaults now `stop_mode="midpoint_on_wide"` (what
`config/presets/indian_orb_mis.yaml` already sets) and `max_chase_ratio=0.75`
(the value the `limit_entry_no_chase` variant measured). A pure `midpoint` stop
is kept as an explicit choice and added to the variant suite as its own trial,
so choosing it is charged by the DSR like any other search.

**Resume point.** If you change an ORB default again, you must either point at a
measured variant that uses the new value or add one to `orb_improvement_variants`.
`tests/test_signal_quality.py::test_live_scan_defaults_match_a_measured_variant`
enforces that.

## 2. Persist every candidate with its vetoes

**Problem.** The scanner returns candidates; nothing records them. Eight of the
ten vetoes (`iv_too_rich`, `strong_call_wall_near`, `thin_top_book`,
`excessive_cost_drag`, …) have never been scored against what the stock did next,
so there is no way to say whether a filter earns its keep — only whether it looks
sensible.

**Change.** `screener/scan_log.py` appends one JSONL row per candidate, approved
or vetoed, keyed by `(session, symbol, setup, as_of)`. `tvlab options scan`
writes it by default to `data/scan_log.jsonl` under the repo root, not the
working directory (`--log PATH`, `--no-log`).
`veto_audit(df, forward_bp)` then answers, per veto: how many rows it removed, the
keep rate, and the forward return of the rows it removed versus the rows it kept.
A veto that removes rows which went on to perform *better* than the approved set
is a veto that costs money.

The dashboard does not write this: a GET must not mutate state, and the chain
panel's POST is the one deliberate exception.

**Resume point.** After ~30 sessions run
`PYTHONPATH=src .venv/Scripts/python.exe -c "from tvlab.screener.scan_log import load_scan_log; print(load_scan_log().tail())"`
and feed `veto_audit` a forward-return series built from the same session's
bar data.

## 3. Resolution: 60 sessions -> ~1,250

**Problem.** 60 sessions resolve 8.2 bp/day at t=2. Every filter worth testing
moves 1-5 bp, so the sample cannot see them: the delivery gate "reached
break-even", which is below the noise floor, not proof that it works or fails.
The walk-forward cannot even score its out-of-sample half (1-2 trades per window).

**Change.** `data/dhan_history.py` adds a `dhan` data source: 1/5/15/25/60-minute
bars chunked in 90-day windows (Dhan's documented per-request limit) plus daily
bars, over the 5-year retention Dhan publishes for intraday. Wired into
`DataStore._build_source`, and offered as `--data-source dhan` on `data` and
`study` - the two commands a verification run needs.

**Status: parked, behind a gate.** The code stays because resolution is the one
fix that lifts every other measurement (see "why it matters" below), but it has
never touched the real API, so it must not present itself as a working source:
``DhanHistorySource()`` refuses to construct unless ``TVLAB_DHAN_HISTORY_UNVERIFIED=1``
is set, and the refusal prints the command that would verify it. A
``--data-source dhan`` run therefore fails with that message instead of with a parse
error halfway through a five-year pull. To un-park it, run that command once with
``DHAN_CLIENT_ID`` / ``DHAN_ACCESS_TOKEN`` set; if it returns bars, delete the gate.
If the payload shape differs, ``_frame_from_arrays`` is the only thing to change.

**Why it matters more than any filter:** five years is ~1,250 sessions, which
resolves ~1.8 bp/day at the same confidence — enough to see the 3 bp effects the
current sample is blind to.

## 4. Bar integrity: partial bars and the cache

**Problem (reproduced).** A fetch made mid-session ends in a partial bar whose
timestamp is off the timeframe grid (`2026-12-01 09:25:47` for a 5m frame). That
bar was cached and reused, so the session-exit fill landed ~14 minutes early and
`cur_r` could be computed from an unfinished candle. The cache key also had no
session date, so a mid-session snapshot could be served all day.

**Change.** `DataStore` now (a) drops trailing off-grid bars from any intraday
frame before caching or returning it, and (b) includes the session date in the
cache key for intraday timeframes on session-bound markets (IST for India, UTC
elsewhere), so yesterday's snapshot is never served today. A continuously-
trading market is not dated: a crypto 4h bar belongs to no session, so a
calendar date only expired the same continuous series at midnight and
refetched it. Intraday scans additionally report "session has N bars, the opening
range is complete after 09:30" instead of the indistinguishable- from-an-outage
"fewer than 4 bars in latest session".

**Known limit.** A cache written at 09:26 and reused at 11:00 the same day is
still stale for the bars between. Scans default to `use_cache=False`; explicit
`--cached` runs accept the snapshot. A wall-clock freshness guard is deliberately
not implemented — it would need per-market session hours and would start refetching
inside tests.

## 5. Causal breadth regime gate

**Problem.** `tvlab nse breadth` computes advances/declines and *no strategy
reads it* — the largest unused signal in the repo. ORB is direction-agnostic and
dies in broad chop (40 % green days, an 8-day losing run).

**Change.** `screener/breadth.py` builds breadth from the universe the run
already loaded: share of names closing above their own `lookback`-session EMA,
**shifted one session** so a session's breadth is only ever used after its close.
`pipeline.run_study` injects it as `_breadth` whenever the strategy asks for it,
and ORB gained `breadth_min` / `breadth_max` (longs need breadth >= min, shorts
need breadth <= max). Added as the `breadth_aligned` variant, so it is measured
as its own trial.

**Known limit (warm-up).** `ema(lookback)` has no value for the first `lookback`
sessions, so breadth is undefined there and a bar with an undefined value **passes**
the gate. Failing closed would silently delete the first 20 sessions of every run and
look like a filter that works. On a 60-session sample that leaves ~40 gated sessions;
on item 3's five-year sample it is noise.

**Resume point.** The variant is unmeasured. Run
`tvlab variants --market indian_equities --style intraday --config config/presets/indian_orb_mis.yaml --data-source csv`
once item 3's history is in place — on 60 sessions the effect will be inside the
noise floor, which is itself the answer.

## 6. 09:45 VWAP-deviation selector - cut

**The claim.** ``output/intraday_entry/maxstat.json`` reported the best of 20 entry
rules over 3,600 name-days: 09:45 close vs session VWAP, ranked high, top-1 excess
+54.3 bp, t = 2.06, against a best-of-20 permutation null whose 95th percentile is
49.4 bp (p = 0.02). It was the only result in this repository that survived a
correction for the *search*.

**The criterion, written before the test.** Dead if the quintile ladder is
non-monotone, or if a second window does not reproduce the sign at t >= 1.5. Dead
means nothing gets built on it - not "try another threshold".

**The test, run 2026-12-01** (8 NSE names x 39 sessions of 5m): IC -0.0527
(t = -0.75), top-1 excess +1.9 bp (t = 0.09; half1 -37.1, half2 +38.9), ladder
20.5 / 15.2 / 1.1 / 4.2 / 13.7 bp - non-monotone, and every bucket is negative after
the 16 bp round trip except Q1.

**Verdict: cut.** The ladder did not sort, so the lead is dead by the rule agreed
before the run, and ``studies/vwap_selector.py`` was deleted with it: a harness whose
only job is to test a dead lead is the treadmill the backlog's item 20 exists to
prevent. The result is kept where dead results live - ``docs/PROFITABILITY_BACKLOG.md``
- and it agrees with the independent same-day measurement already there (IC +0.010,
t = 0.6, 3,600 name-days, ladder -9.0 / +3.3 / -3.4 / +3.1 / +5.9 bp).

**What would justify rebuilding it.** Not more data on the same statistic: top-1
excess is one draw per day, so some window will always be found to agree with a
first one. A rebuild would need a *reason* the max-statistic draw was not a draw -
a mechanism the cross-sectional IC should also see. Neither measurement suggests
one.

## 7. Premium stop/target grid

**Problem.** `premium_stop_pct = 0.40` and `premium_target_mult = 2.0` are
asserted, never measured, and they interact with item 1 (halving R changes how
often an R-multiple target prints).

**Change.** `backtest/options_sim.premium_exit_grid()` returns the 3x3 grid
(stop 25/40/60 %, target 1.5x/2.0x/none) as nine separate `OptionSimConfig`
trials on the same tickets, reachable as `tvlab options --premium-grid`. Nine
cells means nine trials and the DSR is told so (`run_option_study` passes
`len(configs)`).

## 8. Limit-fill realism on the option leg

**Problem.** `_compute_entry_exit_plan` builds a passive limit at mid + one tick
and the plan is then presented as if it filled. There is no queue model and no
fill data, so the entry price is an assumption.

**Change.** The plan now carries `opt_fill_status`: `marketable` when the limit
is at or through the ask, `passive` when it needs a pullback. Every scan records
it (item 2), and `scan_log.plan_fill_rate()` measures, across consecutive scans
of the same session, how often the next snapshot's LTP actually reached the
previous limit. That is an estimate from data the tool generates, not a fabricated
queue model — and it is the honest first step to pricing the entry.

---

## What is deliberately not here

Trailing stops, breakeven, the causal relative-volume filter, the delivery gate
and VWAP-as-same-day-ranker are already measured negative or below the sample's
resolution (see `PROFITABILITY_BACKLOG.md`). Re-testing them is how a backlog
becomes a treadmill.
