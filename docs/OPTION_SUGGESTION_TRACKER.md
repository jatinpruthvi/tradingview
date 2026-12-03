# Option-buying strategy — improvement suggestion tracker

**Scope:** the long Call/Put buying strategy end-to-end — `src/tvlab/backtest/options_sim.py`
(BS buyer simulator), `src/tvlab/backtest/option_costs.py` (Indian F&O charges), `src/tvlab/screener/options_scan.py`
(live ORB + chain rules), `src/tvlab/data/option_chain.py` (chain reader), dashboard `Options` / `Chain` tabs.

**Audit date:** 2026-12-03. Every suggestion below came out of a deep-check of the
option-buying improvement proposals against the tree, before any further code was written.

---

## Status legend

- **Implemented** — in the tree, with tests.
- **Validated** — implemented, and walk-forward OOS evidence on cached real data supports it.
- **Measured inert** — implemented and tested, but the flag does not bind on the measured sample (no ROI claim either way).
- **Sound, not yet implemented** — a genuine improvement candidate, code support already partly exists.
- **Partial** — the idea is sound but only half the surface is present.
- **Critical gap** — a structural defect / missing capability that must be fixed before ROI claims are trustworthy.

---

## The suggestions

### S1 — IV percentile regime gate (entry filter)

- **Status:** **Validated survivor** (implemented 2026-12-03; walk-forward evidence below)
- **Finding:** the live scan vetoes on a single-point IV/RV ratio (`atm_iv / rv20_pct > 1.05`), and the simulator buys at `iv_rv_markup × causal RV20`. No percentile/rank of IV over a trailing window.
- **Change:** `rv_percentile()` + `_trailing_rv_history()` in `backtest/options_sim.py`; `OptionSimConfig.max_rv_pctile` (0..1, default `None` = off) and `rv_pctile_window` (default 60 sessions). The entry gate ranks the bar's causal RV20 against its own trailing session history (de-duplicated to one value per session, oldest→newest) and skips with `high_rv_pctile` when the rank exceeds the cap. Warmup (<5 sessions) leaves the gate inert, not vetoing.
- **Sweep:** added `itm65_rv_pctile_eod` (`target_delta=0.65`, EOD hold, `max_rv_pctile=0.80`).
- **Tests:** `test_rv_percentile_ranks_current_vol_in_trailing_history`, `test_rv_percentile_trims_the_most_recent_window_and_needs_warmup`, `test_max_rv_pctile_vetoes_expensive_vol_and_defaults_off`.
- **Design note (deep-check finding):** NSE publishes no IV history (`data/option_chain.py`: "cannot be backfilled"), so the simulator ranks the synthetic pricing vol. `iv = rv20 × iv_rv_markup` with a constant markup is order-equivalent to ranking `rv20` within RV history, which is exactly what a live IV percentile measures once the chain recorder has accumulated enough sessions. The live scan keeps its single-point `iv_rv_ratio` veto until that panel history exists (`chain_study.py` already consumes `atm_iv` / `iv_rv_ratio` from the panel).
- **Validation result:** fixed-config OOS +7.52% vs the EOD baseline's +6.76% with **fewer trades** (40 vs 48), better PF (2.52 vs 2.15), better avg R (0.45 vs 0.34), better win rate (60% vs 50%) and lower drawdown (2.07% vs 2.27%). Improves 6 of 25 symbol×window cells, unchanged in 18, worse in 1; survives the worst-fill bound (7.38%) and rupee costs (7.49% vs 6.73%); flat across caps 0.70–0.90. Only promoted survivor.
- **Why it improves ROI:** avoids buying when implied vol is rich relative to its own history, not just relative to realised vol.
- **Why it improves option picking:** filters entry by vol regime rather than a single threshold; keeps strike selection (delta-based) honest.

### S2 — Stop-aware dynamic DTE

- **Status:** **Implemented** (2026-12-03; positive OOS return, not promoted)
- **Change:** `select_dte()` in `options_sim.py`; `OptionSimConfig.dynamic_dte` (+ `dte_min_days`, `dte_max_days`); `simulate_options` resolves DTE from stop distance vs causal RV (safety 1.5, clamp 3–21 d).
- **Sweep:** added `itm65_dyn_dte_eod` (`target_delta=0.65`, EOD hold, dynamic DTE).
- **Tests:** `test_select_dte_scales_with_stop_distance`, `test_select_dte_clamps_to_bounds`, `test_dynamic_dte_resolves_from_stop_distance_not_fixed_grid`, `test_dynamic_dte_disabled_keeps_fixed_dte`.
- **Result:** full suite green (743 tests); sweep plumbing verified end-to-end.
- **Validation result:** best fixed-config OOS return (+8.94% vs +6.76%), but it keeps the same PF (2.15), raises drawdown (2.72% vs 2.27%) and wins only 11 of 25 symbol×window cells (10 worse, 4 unchanged). The gain is a position-size/leverage effect from cheaper longer/shorter premium, not better per-trade selection. **Keep opt-in; do not promote.**
- **Why it improves ROI:** replaces fixed-DTE grid with stop-aware resolution — no more over-long (theta bleed) or under-dated (expire-before-move) options.

### S3 — Moneyness-aware premium stop

- **Status:** **Implemented** (2026-12-03; measured inert in the simulator)
- **Change:** `premium_stop_pct_for_delta()` in `backtest/option_costs.py`; `OptionSimConfig.moneyness_aware_stop` (+ use via `_stop_pct()` in `backtest/options_sim.py` exit + R-budget); `OptionFilterConfig.moneyness_aware_stop` (+ use in `screener/options_scan.py` veto/plan/sizing).
- **Sweep:** added `itm65_moneyness_stop_eod` (`target_delta=0.65`, EOD hold, moneyness-aware stop).
- **Tests:** `test_premium_stop_pct_for_delta_is_moneyness_aware`, `test_moneyness_aware_stop_flag_defaults_off_and_scales`.
- **Design note (deep-check finding):** the rescale `base_pct × (ref_delta / delta)` is anchored at the strategy's target delta, so in the delta-targeted simulator the effective stop is ~base (inert); it becomes *active* on the live side where strike selection lands away from target (delta bands / nearest strike). The validation below confirmed the simulator side is inert; the live side still needs live/chain evidence.
- **Validation result:** **measured inert** in the delta-targeted simulator: identical OOS return/PF/DD/trade count to the EOD baseline (6.76%, 2.15, 2.27%, 48 trades). It changes the premium budget slightly, but no exit ticket changed on this sample (9 of 10 exits are underlying-stop/session-exit/target). Keep default-off; the live-side case (strike away from target) still needs live/chain evidence.
- **Why it improves ROI:** stops expressed in spot-equivalent terms across OTM/ITM rather than a flat premium fraction.
- **Why it improves option picking:** stop level tracks the chosen strike's moneyness.

### S4 — Time-of-day / expiry-week entry filter

- **Status:** **Implemented** (2026-12-03; expiry-week part limited, intraday cutoff measured inert under ORB)
- **Finding:** live already has `max_scan_tod`, ORB `max_entry_tod`, `max_chase_ratio`; the simulator applies no session/expiry entry-time cut.
- **Change:** `OptionSimConfig.max_entry_tod` (IST `"HH:MM"`, default `None`) skips signal bars at/after the cutoff with reason `late_entry_tod`; the cut is ignored on daily bars, where time-of-day has no meaning. `OptionSimConfig.avoid_expiry_weekday` (0=Mon .. 4=Fri, default `None`) skips signals on that weekday with reason `expiry_weekday`.
- **Sweep:** added `itm65_tod_cutoff_eod` (`target_delta=0.65`, EOD hold, `max_entry_tod="13:00"`).
- **Tests:** `test_max_entry_tod_cutoff_skips_late_signals_on_intraday_bars`, `test_max_entry_tod_ignores_daily_bars`, `test_avoid_expiry_weekday_skips_that_weekday_and_defaults_off`.
- **Design note (deep-check finding):** the simulator synthesises DTE and has no expiry calendar, so "expiry week" cannot be derived from its data. `avoid_expiry_weekday` is an explicit caller-supplied calendar fact (e.g. the instrument's weekly expiry day) and has no sweep config until a real expiry calendar is wired (the chain panel records actual `expiry` dates). The measurable, calendar-free part is the intraday cutoff; it composes with ORB's own `max_entry_tod` (CLI default 11:30), so a 13:00 sim cutoff only bites studies whose signals reach the afternoon.
- **Validation result:** **measured inert at 13:00** under the `indian_orb_mis` preset: every measured entry is 09:35–11:35, because ORB's own 11:30 `max_entry_tod` binds first. OOS metrics are identical to the EOD baseline. The flag works (unit tests + an early cutoff blocks entries); it simply has no room to act under this strategy. A future measurement must use a cutoff tighter than the strategy's own cut (e.g. 11:00) or a strategy with no own cut, which is a new hypothesis rather than validation of the 13:00 config.
- **Why it improves ROI:** theta accelerates into session close and expiry week; entry before those windows is strictly better.

### S5 — IV/RV-informed position sizing

- **Status:** **Implemented** (2026-12-03; small OOS gain, not promoted — S1 subsumes it)
- **Finding:** sizing uses only premium-stop budget and `max_premium_pct`; no vol-regime size multiplier.
- **Change:** `vol_regime_size_multiplier()` in `backtest/option_costs.py` (linear map: cheap vol → `max_mult`, rich vol → `min_mult`, missing score → neutral 1.0). Simulator: `OptionSimConfig.vol_regime_sizing` + `vol_size_min`/`vol_size_max`, driven by the S1 trailing RV percentile rank (shared history scan; warmup neutral); the multiplier scales the risk budget and every trade row records `size_mult` for attribution. Live scan: `OptionFilterConfig.vol_regime_sizing` + `vol_size_min`/`vol_size_max` + `vol_size_cheap_iv_rv=0.90` / `vol_size_rich_iv_rv=1.05`, scaling `risk_per_trade` before `size_option_lots`.
- **Sweep:** added `itm65_vol_size_eod` (`target_delta=0.65`, EOD hold, vol-regime sizing).
- **Tests:** `test_vol_regime_size_multiplier_maps_cheap_to_big_and_rich_to_small`, `test_vol_regime_sizing_scales_units_and_respects_premium_cap`, `test_vol_regime_sizing_scales_live_lots_and_defaults_off`.
- **Design note (deep-check finding):** in the simulator IV is `rv20 × iv_rv_markup` with a constant markup, so the time-varying richness signal is the RV percentile rank (same equivalence as S1); the live scan uses its single-point IV/RV ratio band until the chain panel has enough recorded sessions. `max_iv_rv_ratio` remains the hard live veto and `max_premium_pct` remains the hard premium cap on both sides, so a size-up cannot breach either mandate.
- **Validation result:** +7.14% vs +6.76% with PF 2.32 vs 2.15 and DD 2.17% vs 2.27%; broad like S1 (6 better / 18 unchanged / 1 worse). But under rupee costs the gain shrinks to +6.83% vs +6.73% with **higher** drawdown (2.48% vs 2.27%), and combining it with S1 produces exactly S1's result (the gate already removes the rich-vol entries that sizing was down-weighting). **Keep opt-in; do not promote.**
- **Why it improves ROI:** smaller size when IV/RV rich, larger when cheap — keeps the risk mandate honest while capturing cheap-vol edge.

### S6 — Walk-forward validation for option studies (CRITICAL structural gap)

- **Status:** **Implemented** (2026-12-03, this session)
- **Finding:** `run_option_study` called in-sample `full_report` with `n_trials = len(configs)`; no walk-forward windows were ever run on option configs, so no option ROI number was ever out-of-sample validated.
- **Change:** `run_walk_forward` (`src/tvlab/backtest/walkforward.py`) now accepts `option_configs: Sequence[OptionSimConfig]` (+ `lot_map`). When given, the per-window fit/score loop switches from the strategy parameter grid to the explicit option configs: each window fits the best option config on the training slice via the new `_evaluate_option` (causal BS replay through `simulate_options`), scores it out-of-sample, and stitches the OOS curve exactly like the spot path. Added `run_option_walk_forward(...)` convenience wrapper (defaults to `default_option_sweep`).
- **Implication fixed:** every option ROI number (including `itm65_dyn_dte_eod` / `itm65_moneyness_stop_eod`) can now be produced out-of-sample via `tvlab`-level walk-forward; DSR charged with the option trial count per window.
- **Tests:** `tests/test_option_walkforward.py` (fit+score, trial count, best-params identity, wrapper default, honest failure on too-short data).
- **Validation use:** the whole S1–S8 evidence table below was produced through this wrapper, with one config per run so the scored curve is fixed out-of-sample. Reproducer: `scripts/validate_option_improvements.py` (writes `output/option_wf_validation.csv`).
- **Remaining:** actually *call* the option walk-forward from the user-facing option command / full-study path (plumbing done; CLI wiring is the follow-up if desired).

### S7 — Risk-mandate stop-distance bounds unused in option sim (structural finding)

- **Status:** **Implemented** (2026-12-03; measured inert on the current sample)
- **Finding:** `RiskConfig.min_stop_distance_pct` / `max_stop_distance_pct` are enforced in spot sizers (`risk/sizing.py`, `screener/quality.py`) but **not** in `options_sim`, which instead uses `premium_stop_pct` / `max_premium_pct`.
- **Change:** `OptionSimConfig.enforce_stop_distance_bounds` (default `False`). When on, an entry whose underlying stop is closer than `cfg.risk.min_stop_distance_pct` is skipped as `stop_too_tight`; farther than `max_stop_distance_pct` is skipped as `stop_too_wide` - the same thresholds and reasons the spot sizer uses. The check requires a finite positive stop and `use_underlying_stop=True`; a NaN/absent stop has no spot distance to bound and leaves the premium stop in charge.
- **Sweep:** added `itm65_stop_bounds_eod` (EOD hold, mandate bounds enforced).
- **Tests:** `test_stop_distance_bounds_carry_the_risk_mandate_into_option_entries` (tight/wide vetoed, in-bounds passes, flag-off baseline preserved, NaN stop unaffected).
- **Validation result:** **measured inert** — every ORB midpoint stop on the sample sits inside 0.15%–25%, so no entry is rejected and OOS metrics equal the EOD baseline exactly. This is the intended behavior (a consistency guard, not an alpha filter); keep default-off so prior baselines stay comparable.
- **Implication fixed:** the conservative mandate's stop-distance bounds now travel with option studies instead of silently stopping at the spot sizer.

### S8 — Premium-stop fill model (modeling check, flagged)

- **Status:** **Implemented** (2026-12-03; decision + conservative bound, measured)
- **Finding:** stop exits fill at `exit_opt * (1 − slip_rate)`; target exits at face value. Direction/semantics of the slippage adjustment on stop fills deserves a deliberate decision (adverse vs. favourable).
- **Decision:** the existing direction is correct and stays the default. Entry pays `fair × (1 + slip)`, every non-limit exit sells at `basis × (1 − slip)` (adverse), and a limit target correctly fills at face value. The one optimistic assumption was the premium-stop *basis*: a bar that traded far through the stop still filled at the trigger.
- **Change:** `OptionSimConfig.premium_stop_fill` (`"trigger"` default, `"worst"` opt-in). `"trigger"` = stop level minus half-spread; `"worst"` = `min(trigger, intrabar option extreme) × (1 − slip)`. Gap fills and limit targets are unchanged (the open is the first tradable price; the target is a limit).
- **Sweep:** added `itm65_stop_worst_fill_eod` (EOD hold, `premium_stop_fill="worst"`).
- **Tests:** `test_premium_stop_fill_worst_charges_the_intrabar_extreme` (trigger fill identity, worst fill strictly lower P&L, default preserved).
- **Validation result:** the conservative bound is cheap here: the worst-fill variant returns +6.63% vs +6.76% (PF 2.11 vs 2.15) and only 3 of 25 windows change, because just one of 48 baseline OOS trades exits through the premium stop. All promoted survivors keep their ranking under worst fill (S1 7.38%, S2 8.56%, S5 7.00%). The trigger default is therefore safe; `"worst"` remains the robustness gate for any future ROI claim.
- **Interpretation:** use `"worst"` as the robustness gate for any ROI claim: an edge that only survives under `"trigger"` is relying on the fill assumption. Default-off keeps every prior baseline comparable.

---

## Walk-forward validation (2026-12-03)

**Question:** which implemented flags actually raise out-of-sample ROI / option-pick quality?

**Setup**

- **Data:** cached real NSE 5m bars for RELIANCE.NS, HDFCBANK.NS, ICICIBANK.NS, INFY.NS, SBIN.NS (2,882–2,970 bars each; 2026-10-05 → 2026-12-03, ~40 sessions) plus native daily bias frames (1,236–1,713 bars) for ORB's 50-EMA trend filter. No network.
- **Config:** `config/presets/indian_orb_mis.yaml` (ORB 5m, `use_bias`, own `max_entry_tod=11:30`), capital ₹5,00,000, risk 2%/trade.
- **Method:** `run_option_walk_forward(..., configs=[one_cfg])` per variant, so the scored curve is that **fixed config's** stitched OOS result — nothing is fitted on the data it is scored on. `train_pct=0.4`, 5 splits → ~24 OOS sessions per symbol. Curves pooled equal-weight across the five names; `full_report` charged with `n_trials=9` (every variant measured). 48 baseline OOS trades.
- **Reproducer:** `scripts/validate_option_improvements.py` (add `--worst` for the conservative fill table); CSV at `output/option_wf_validation.csv`.

**Main result — trigger fill (all flags default-off except the named variant)**

| Variant | S | Return | DSR | PF | avg R | Max DD | Trades | Win |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `itm65_dyn_dte_eod` | S2 | **+8.94%** | 0.965 | 2.15 | 0.44 | 2.72% | 48 | 50% |
| `itm65_rv_pctile_eod` | S1 | **+7.52%** | **0.983** | **2.52** | **0.45** | **2.07%** | 40 | **60%** |
| `itm65_vol_size_eod` | S5 | +7.14% | 0.974 | 2.32 | 0.34 | 2.17% | 48 | 50% |
| `itm65_7dte_eod` (baseline) | — | +6.76% | 0.960 | 2.15 | 0.34 | 2.27% | 48 | 50% |
| `itm65_moneyness_stop_eod` | S3 | +6.76% | 0.960 | 2.15 | 0.34 | 2.27% | 48 | 50% |
| `itm65_stop_bounds_eod` | S7 | +6.76% | 0.960 | 2.15 | 0.34 | 2.27% | 48 | 50% |
| `itm65_tod_cutoff_eod` | S4 | +6.76% | 0.960 | 2.15 | 0.34 | 2.27% | 48 | 50% |
| `itm65_stop_worst_fill_eod` | S8 | +6.63% | 0.956 | 2.11 | 0.33 | 2.34% | 48 | 50% |
| `itm65_7dte_60m` | — | −1.48% | 0.080 | 0.63 | −0.08 | 1.72% | 48 | 30% |

**Worst-fill bound (13 configs charged; survivors)**

| Config | Trigger return | Worst return | Trigger PF | Worst PF | Trigger DD | Worst DD |
|---|---:|---:|---:|---:|---:|---:|
| `itm65_dyn_dte_eod` (S2) | +8.94% | +8.56% | 2.15 | 2.05 | 2.72% | 2.81% |
| `itm65_rv_pctile_eod` (S1) | +7.52% | +7.38% | 2.52 | 2.45 | 2.07% | 2.14% |
| `itm65_vol_size_eod` (S5) | +7.14% | +7.00% | 2.32 | 2.27 | 2.17% | 2.24% |
| `itm65_7dte_eod` (baseline) | +6.76% | +6.63% | 2.15 | 2.11 | 2.27% | 2.34% |

Every survivor keeps its ranking under the conservative fill; the bound costs only ~0.1–0.4pp because 47 of 48 baseline OOS exits are underlying-stop / session-exit / limit-target, not premium-stop.

**Per-window stability (25 symbol×window cells; ±0.05pp threshold)**

| Variant | Better | Unchanged | Worse |
|---|---:|---:|---:|
| `itm65_dyn_dte_eod` (S2) | 11 | 4 | 10 |
| `itm65_rv_pctile_eod` (S1) | **6** | 18 | **1** |
| `itm65_vol_size_eod` (S5) | 6 | 18 | 1 |
| `itm65_7dte_60m` | 8 | 3 | 14 |
| `itm65_stop_worst_fill_eod` (S8) | 0 | 22 | 3 |
| S3 / S4 / S7 | 0 | 25 | 0 |

S1's gain is broad (it is almost never worse than baseline), not one lucky window. S2's gain is a coin flip per window — consistent with a leverage effect, not better selection.

**S1 threshold sensitivity (5 names; DSR charged at 5 trials)**

| `max_rv_pctile` | Return | DSR | PF | avg R | Max DD | Trades |
|---:|---:|---:|---:|---:|---:|---:|
| 0.60 | +7.69% | 0.992 | 2.70 | 0.48 | 2.07% | 38 * |
| 0.70 | +7.52% | 0.987 | 2.52 | 0.45 | 2.07% | 40 |
| 0.80 | +7.52% | 0.987 | 2.52 | 0.45 | 2.07% | 40 |
| 0.90 | +7.52% | 0.987 | 2.52 | 0.45 | 2.07% | 40 |
| 1.00 | +6.76% | 0.969 | 2.15 | 0.34 | 2.27% | 48 |

\* 0.60 dropped one INFY window (no trade), so its higher return is not directly comparable. The chosen 0.80 sits inside a flat 0.70–0.90 region; cap 1.00 reproduces the ungated baseline **exactly**, which is the correctness check for the rank gate.

**Combination & rupee-cost robustness (7 configs charged)**

| Config | Return | DSR | PF | avg R | Max DD | Trades |
|---|---:|---:|---:|---:|---:|---:|
| S1 + S5 (bps) | +7.52% | 0.985 | 2.52 | 0.45 | 2.07% | 40 |
| S1, rupee costs | +7.49% | 0.984 | 2.51 | 0.45 | 2.08% | 40 |
| EOD baseline, rupee costs | +6.73% | 0.963 | 2.15 | 0.33 | 2.27% | 48 |
| S5, rupee costs | +6.83% | 0.963 | 2.16 | 0.33 | 2.48% | 48 |
| S1 + S5, rupee | +7.22% | 0.974 | 2.33 | 0.45 | 2.38% | 40 |
| S1 + S5, rupee + worst | +7.05% | 0.970 | 2.26 | 0.44 | 2.46% | 40 |

S1 survives realistic rupee costs and stays ahead of the baseline; S5's gain essentially disappears under rupee costs (and raises drawdown), and S1+S5 is exactly S1 alone — the gate already removes the rich-vol entries that sizing was down-weighting.

**Promotion decision**

- **Promote S1 only.** `itm65_rv_pctile_eod` is the recommended option-study config: better return with fewer trades, best PF / avg R / drawdown, broad per-window improvement, and it survives worst-fill, rupee costs and a ±0.10 threshold perturbation.
- **Do not promote S2/S5.** Both stay implemented and opt-in: S2's extra return comes with higher drawdown and no per-window consistency; S5's edge is small, cost-fragile and subsumed by S1.
- **S3/S4/S7 are measured inert on this sample.** They remain default-off correctness/consistency features, not ROI levers. S4 can only be measured with a cutoff tighter than the strategy's own (e.g. 11:00) or with a strategy that has no own cut — that is a new hypothesis, not a validation of the 13:00 config.
- **S8 confirms the default.** The trigger-fill default is safe; `"worst"` remains the mandatory robustness gate for future claims.
- **No live default is flipped.** The live scanner has no IV percentile history yet (NSE cannot backfill it), so its single-point `iv_rv_ratio` veto and default-off sizing flags stay. The promoted S1 config is for option *studies* / walk-forward, where the RV history exists.

**Honest limits.** Five large caps, ~24 OOS sessions, 40–48 trades, one preset, synthetic BS pricing. This is a screen, not proof, and the annualised figures are not forecasts. A cross-check on a different cached sample (Yahoo-sourced 5m, 2026-09-28 → 2026-11-26) lowered every level — baseline +2.59%, S1 +3.65%, S2 +4.63% — but preserved the ranking (S2 > S1 > S5 > baseline; S3/S4/S7 inert; S8 slightly worse). Re-run `scripts/validate_option_improvements.py` when the 5m cache grows and on a wider universe before treating the absolute numbers as durable.

---

## Consolidated implementation order (when we implement all)

1. ~~**S6**~~ — walk-forward wiring for option studies — **DONE** (2026-12-03): `run_walk_forward(option_configs=...)`, `_evaluate_option`, `run_option_walk_forward`; tests in `tests/test_option_walkforward.py`; used for the validation above. CLI/full-study call sites remain optional follow-ups.
2. ~~**S2**~~ — stop-aware dynamic DTE — **DONE** (2026-12-03); OOS-positive but not promoted (higher DD, inconsistent per window).
3. ~~**S3**~~ — moneyness-aware premium stop — **DONE** (2026-12-03); measured inert in the delta-targeted simulator.
4. ~~**S1**~~ — IV percentile regime gate — **DONE + VALIDATED** (2026-12-03): `rv_percentile` / `_trailing_rv_history`, `OptionSimConfig.max_rv_pctile`, sweep `itm65_rv_pctile_eod`; tests in `tests/test_options_sim.py`. Only promoted survivor.
5. ~~**S5**~~ — IV/RV-informed sizing — **DONE** (2026-12-03): `vol_regime_size_multiplier`, sim + live flags, sweep `itm65_vol_size_eod`; tests in `tests/test_options_sim.py` and `tests/test_options_scan.py`. Not promoted (S1 subsumes it; cost-fragile).
6. ~~**S4**~~ — time-of-day / expiry-week entry filter — **DONE** (2026-12-03): `max_entry_tod` + `avoid_expiry_weekday` on `OptionSimConfig`, sweep `itm65_tod_cutoff_eod`; tests in `tests/test_options_sim.py`. Measured inert under ORB's own 11:30 cut; expiry-week sweep awaits a real expiry calendar.
7. ~~**S8**~~ — premium-stop fill-model decision — **DONE** (2026-12-03): slippage direction confirmed adverse; `premium_stop_fill="worst"` conservative bound, sweep `itm65_stop_worst_fill_eod`; test in `tests/test_options_sim.py`. Measured: bound costs ~0.13pp and preserves the ranking.
8. ~~**S7**~~ — align option sizing with risk-mandate stop-distance bounds — **DONE** (2026-12-03): `enforce_stop_distance_bounds` on `OptionSimConfig`, sweep `itm65_stop_bounds_eod`; test in `tests/test_options_sim.py`. Measured inert on this sample; consistency guard, not an alpha filter.

All eight items are implemented with default-off flags preserving the baselines. Validation (2026-12-03, cached real NSE data) leaves **S1 as the only promotion candidate**: use `itm65_rv_pctile_eod` as the recommended option-study config. S2/S5 remain opt-in, S3/S4/S7 are correctness features, S8's trigger default is confirmed. No live default is flipped (the live IV percentile needs chain-panel history that does not exist yet).

Next steps, in order:

1. Re-run `scripts/validate_option_improvements.py` as the 5m cache grows and on a wider NSE universe; keep the tracker's table updated. The current read is 5 symbols / ~24 OOS sessions.
2. Wire the S6 option walk-forward into the user-facing `tvlab options` path (the plumbing exists; the command still runs the in-sample sweep).
3. Once the chain panel has accumulated enough sessions of `atm_iv`, add the live IV-percentile gate (S1) and compare it with the current single-point `iv_rv_ratio` veto; only then consider changing a live default.
4. If S4 is to be measured seriously, add a sweep with a cutoff tighter than the strategy's own (e.g. 11:00) or a strategy without an own cut — the 13:00 config is a no-op under `indian_orb_mis`.

Spreads / Greeks attribution (new hypothesis space) are deliberately deferred until the promoted S1 config is re-validated on a wider, longer sample.

---

## Suggested live-command surface for each (so changes stay testable)

- `tvlab options --premium-grid` (S3 adjacent), `tvlab options` (S2, S5, S6), `tvlab options scan` (S1, S4, S5), `tvlab variants` (S6).
- Validation reproducer: `scripts/validate_option_improvements.py` (per-variant OOS table + `--worst` bound; writes `output/option_wf_validation.csv`).
- Tests: `tests/test_options_sim.py`, `tests/test_options_scan.py`, `tests/test_option_chain.py`, `tests/test_signal_quality.py`, `tests/test_option_walkforward.py`.
