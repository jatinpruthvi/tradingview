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

- **Status:** **Implemented (sample-sensitive — do not promote on 60-day data)** (implemented 2026-12-03; 20-name follow-up 2026-12-07)
- **Finding:** the live scan vetoes on a single-point IV/RV ratio (`atm_iv / rv20_pct > 1.05`), and the simulator buys at `iv_rv_markup × causal RV20`. No percentile/rank of IV over a trailing window.
- **Change:** `rv_percentile()` + `_trailing_rv_history()` in `backtest/options_sim.py`; `OptionSimConfig.max_rv_pctile` (0..1, default `None` = off) and `rv_pctile_window` (default 60 sessions). The entry gate ranks the bar's causal RV20 against its own trailing session history (de-duplicated to one value per session, oldest→newest) and skips with `high_rv_pctile` when the rank exceeds the cap. Warmup (<5 sessions) leaves the gate inert, not vetoing.
- **Sweep:** added `itm65_rv_pctile_eod` (`target_delta=0.65`, EOD hold, `max_rv_pctile=0.80`).
- **Tests:** `test_rv_percentile_ranks_current_vol_in_trailing_history`, `test_rv_percentile_trims_the_most_recent_window_and_needs_warmup`, `test_max_rv_pctile_vetoes_expensive_vol_and_defaults_off`.
- **Design note (deep-check finding):** NSE publishes no IV history (`data/option_chain.py`: "cannot be backfilled"), so the simulator ranks the synthetic pricing vol. `iv = rv20 × iv_rv_markup` with a constant markup is order-equivalent to ranking `rv20` within RV history, which is exactly what a live IV percentile measures once the chain recorder has accumulated enough sessions. Live wiring is now in `screener/options_scan.py` (`OptionFilterConfig.max_iv_pctile`, `OptionScanCandidate.iv_pctile_rank`, `iv_percentile_from_panel()`) and `cli.py` (`tvlab options scan --max-iv-pctile`), plus `scan_log.py` (`RECORD_COLUMNS`); default stays `None` (off) until `data/option_chain/chain_features.parquet` accumulates ≥5 sessions (2 sessions captured as of `2026-12-07`: `2026-11-25` and `2026-12-07`, 436 rows).
- **Validation result:**
  - *5-name screen:* fixed-config OOS +7.52% vs +6.76% baseline, PF 2.52 vs 2.15, avg R 0.45 vs 0.34, win rate 60% vs 50%, Max DD 2.07% vs 2.27% (40 vs 48 trades; 6 better / 18 unchanged / 1 worse); survives worst-fill (7.38%) and rupee costs (7.49% vs 6.73%); flat across caps 0.70–0.90.
  - *20-name broadened run (Oct 5 – Dec 3, 169 baseline OOS trades):* +2.98% vs +2.90% baseline (+2.92% vs +2.84% worst-fill), highest DSR (0.923 in 12-trial / 0.914 in 18-trial), highest PF (1.62 vs 1.52), avg R 0.23 vs 0.17, lowest EOD Max DD (1.20% vs 1.59%), 130 vs 169 trades, 15 better / 73 same / 11 worse of 99 comparable windows.
  - *20-name shifted window (Oct 8 – Dec 7, 15/20 refreshed to 2026-12-07, 168 baseline OOS trades):* **+0.21% (+0.19% rupee)** vs **+0.62% (+0.59% rupee)** baseline, PF 1.05 vs 1.11, DSR 0.318 vs 0.407, `delta_pnl = -9,308` vs `+37,474`, even with 24 better / 14 worse windows. Shifting the 60-day window by just 3 sessions flips S1 below baseline, proving the 60-day Yahoo window cannot validate any filter's return edge. Keep opt-in until multi-quarter Dhan/CSV history is tested.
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
- **Validation result:** **measured inert at 13:00** under `indian_orb_mis` (every entry is 09:35–11:35 because ORB's own 11:30 `max_entry_tod` binds first). Round-2 tightened hypotheses on 20 names: `itm65_tod_1100_eod` measured +3.03% (+2.97% worst) vs +2.90% baseline, PF 1.59, DD 1.50%, 158 trades (6 better / 89 same / 5 worse of 100); `itm65_tod_1030_eod` degraded to +2.49%, PF 1.54, 138 trades (12 better / 74 same / 14 worse). Cutting inside ORB's own window is marginal at 11:00 and hurts at 10:30.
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
- **Change:** `run_walk_forward` (`src/tvlab/backtest/walkforward.py`) accepts `option_configs: Sequence[OptionSimConfig]` (+ `lot_map`), and `run_option_walk_forward(...)` / `run_option_walk_forward_study(...)` expose single-symbol and equal-weight pooled OOS studies. Wired into `tvlab options --walk-forward` (with `--config-name` and `--out`) in `src/tvlab/cli.py`.
- **Implication fixed:** every option ROI number (including `itm65_dyn_dte_eod` / `itm65_moneyness_stop_eod` / `itm65_rv_pctile_eod`) can now be produced out-of-sample via CLI (`tvlab options --walk-forward`) as well as Python API; DSR charged with the option trial count per window/table.
- **Tests:** `tests/test_option_walkforward.py` (fit+score, trial count, best-params identity, wrapper default, honest failure on too-short data, `run_option_walk_forward_study` pooling, and CLI `--walk-forward` / `--config-name` / `--out`).
- **Validation use:** the whole S1–S8 evidence table below was produced through this wrapper, with one config per run so the scored curve is fixed out-of-sample. Reproducer: `scripts/validate_option_improvements.py` (writes `output/option_wf_validation.csv` / `output/option_wf_validation_20.csv`).
- **Remaining:** none for `tvlab options`; `tvlab variants` still focuses on spot setups.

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

**Honest limits.** Five large caps, ~24 OOS sessions, 40–48 trades, one preset, synthetic BS pricing. This is a screen, not proof, and the annualised figures are not forecasts. A cross-check on a different cached sample (Yahoo-sourced 5m, 2026-09-28 → 2026-11-26) lowered every level — baseline +2.59%, S1 +3.65%, S2 +4.63% — but preserved the ranking (S2 > S1 > S5 > baseline; S3/S4/S7 inert; S8 slightly worse).

### Round-2 broadened validation — 20 NSE names + S4/S1+S2 hypotheses (2026-12-03)

Fetched via `scripts/fetch_option_validation_data.py` (20 liquid NSE F&O stocks, 3,009–3,025 5m bars each over `2026-10-05` → `2026-12-03` + 1,714 daily bias bars each) and run through `scripts/validate_option_improvements.py` (`--out output/option_wf_validation_20.csv` and `--worst --out output/option_wf_validation_20_worst.csv`, 169 baseline OOS trades across 100 symbol×window cells; `MARUTI.NS` window 3 had 0 trades under S1 / S1+S2, leaving 99 cells for those two):

| Variant | S | Trigger ret | Worst ret | DSR (12t / 18t) | PF (trig / worst) | avg R | Max DD (trig / worst) | Trades | vs base (B/S/W) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `itm65_rv_dyn_dte_eod` | S1+S2 | **+3.74%** | +3.44% | 0.919 / 0.909 | 1.56 / 1.49 | **0.28** | 1.89% / 1.97% | 130 | 38 / 22 / 39 of 99 |
| `itm65_dyn_dte_eod` | S2 | +3.68% | +3.38% | 0.894 / 0.883 | 1.47 / 1.42 | 0.22 | 2.15% / 2.23% | 169 | 33 / 24 / 43 of 100 |
| `itm65_tod_1100_eod` | S4 (11:00) | +3.03% | +2.97% | 0.922 / 0.912 | 1.59 / 1.57 | 0.19 | 1.50% / 1.50% | 158 | 6 / 89 / 5 of 100 |
| `itm65_rv_pctile_eod` | S1 | +2.98% | +2.92% | **0.923 / 0.914** | **1.62 / 1.60** | 0.23 | **1.20% / 1.21%** | 130 | 15 / 73 / 11 of 99 |
| `itm65_vol_size_eod` | S5 | +2.97% | +2.91% | 0.914 / 0.904 | 1.57 / 1.55 | 0.17 | 1.39% / 1.40% | 169 | 14 / 77 / 9 of 100 |
| `itm65_7dte_eod` (base) | — | +2.90% | +2.84% | 0.896 / 0.884 | 1.52 / 1.51 | 0.17 | 1.59% / 1.60% | 169 | — |
| `S3 / S4(13:00) / S7` | — | +2.90% | — | 0.896 / 0.884 | 1.52 | 0.17 | 1.59% | 169 | 0 / 100 / 0 of 100 |
| `itm65_tod_1030_eod` | S4 (10:30) | +2.49% | — | 0.892 / 0.880 | 1.54 | 0.18 | 1.36% | 138 | 12 / 74 / 14 of 100 |
| `itm65_7dte_60m` | — | +0.42% | — | 0.485 / 0.462 | 1.13 | 0.03 | 0.97% | 169 | 39 / 17 / 44 of 100 |

**Round-2 conclusions:**
- **S1 (`itm65_rv_pctile_eod`) remains the safest option-study config, now as a risk-quality gate:** on 20 names it holds the highest PF (1.62), highest DSR, lowest EOD Max DD (1.20% vs 1.59%), and positive window balance (15 better / 11 worse) with 23% fewer trades, though its return lead over baseline narrowed to +0.08pp (+2.98% vs +2.90%).
- **S1+S2 (`itm65_rv_dyn_dte_eod`) stays opt-in:** adding S1 to S2 improves S2's return (+3.74% vs +3.68%), PF (1.56 vs 1.47), avg R (0.28 vs 0.22), and cuts Max DD (1.89% vs 2.15%), but per-window consistency vs baseline is still ~50/50 (38 better / 39 worse), so it is not promoted over S1.
- **S4 tightened cutoffs (`11:00` / `10:30`):** `11:00` adds +0.13pp (6 better / 5 worse — neutral), while `10:30` hurts (+2.49% < +2.90%).
- **History limit:** Yahoo's 5m window is capped at ~60 days, so multi-quarter / multi-year OOS option validation requires a longer intraday source (e.g., Dhan or broker CSV).

---

## Round-3: Chain snapshot, live `veto_audit`, Greeks attribution, debit spreads & 20-symbol rupee costs (2026-12-07)

### 1. Chain-panel accumulation (`tvlab chain snapshot`)
- Ran `tvlab chain snapshot` live for `2026-12-07`: **218/218** NSE F&O securities succeeded. `data/option_chain/chain_features.parquet` now holds **436 rows across 2 days** (`2026-11-25`, `2026-12-07`).
- Added `scripts/run_chain_snapshot.ps1` (supports `-RegisterTask -At "15:45"` for Windows Task Scheduler weekdays after market close). >=5 sessions needed for warmup before `--max-iv-pctile` activates.

### 2. Multi-quarter 5m validation (`--source dhan` / `csv`)
- **Blocked on external data/credentials:** `DHAN_CLIENT_ID` / `DHAN_ACCESS_TOKEN` are unset and no multi-quarter broker 5m CSVs exist locally (`data/cache/` holds only Yahoo's ~60-day 5m windows).
- Wired `--source` and `--csv-root` into `scripts/validate_option_improvements.py` so multi-quarter OOS runs execute with a single command once Dhan or broker CSVs are connected.

### 3. Live `veto_audit` (`tvlab options audit`) on `data/scan_log.jsonl`
- Added `forward_bp_from_bars()` in `src/tvlab/screener/scan_log.py` and `tvlab options audit` in `src/tvlab/cli.py`.
- Scored `data/scan_log.jsonl` (**412 rows across 3 sessions** `2026-12-01`..`2026-12-03`, **125 directional `(session, symbol)` pairs** against session-close spot return; limit fill rate **7/16 passive plans = 43.8%**):
  - **Strongest protective vetoes (`delta_bp < 0`):** `counter_index_htf` (`n=206`, `-48.6 bp`, `t=-4.96`), `failing_entry` (`n=122`, `-45.0 bp`, `t=-4.66`), `orb_stopped` (`n=105`, `-43.6 bp`, `t=-4.34`), `opposing_wall_flow` (`n=2`, `-95.3 bp`, `t=-15.81`), `iv_too_rich` (`n=4`, `-6.6 bp`, `t=-0.53`, thin `n`).
  - **Veto removing strong spot continuation (`delta_bp > 0`):** `extended_entry` (`n=150`, vetoed `+43.1 bp` vs passed `-10.2 bp`, `delta_bp=+53.3`, `t=+5.38`) — note: spot continuation after `>0.35R` does not include option stop/theta risk, so keep watching with more sessions. `strong_call_wall_near` (`n=2`, `+95.3 bp`) and liquidity vetoes (`low_option_volume` `n=9`, `wide_option_spread` `n=13`) have small `n` and remain risk/execution guards.

### 4. Greeks attribution, vertical debit spreads & 20-symbol rupee costs
- **Implemented in `src/tvlab/backtest/options_sim.py`:** `bs_greeks()`, step-by-step bar Taylor decomposition (`delta_pnl`, `gamma_pnl`, `theta_pnl`, `vega_pnl`, `cost_drag`, `residual_pnl`, summing identically to `pnl`), and vertical debit spreads (`OptionSimConfig.short_delta`, sweeps `itm65_otm30_spread_eod` and `itm65_otm30_rv_spread_eod`).
- **20-symbol OOS run (`Oct 8 – Dec 7` on 15 refreshed names + `Oct 5 – Dec 3` on 5 names; `--worst` and `--rupee`, `output/option_wf_validation_20_spreads.csv` & `output/option_wf_validation_20_rupee.csv`):**

| Variant | Bps ret | Rupee ret | Worst ret | PF (bps / rupee) | Max DD (bps / rupee) | `delta_pnl` | `gamma_pnl` | `theta_pnl` | `cost_drag` (bps / rupee) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `itm65_dyn_dte_eod` | +1.60% | +1.57% | +1.20% | 1.20 / 1.19 | 2.55% / 2.56% | +26,567 | +224,456 | -48,356 | -37,599 / -40,124 |
| `itm65_rv_dyn_dte_eod` | +1.06% | +1.04% | +0.66% | 1.16 / 1.16 | 2.34% / 2.35% | -13,371 | +192,793 | -34,345 | -25,626 / -27,412 |
| `itm65_tod_1100_eod` | +0.97% | +0.95% | +0.90% | 1.18 / 1.18 | 2.06% / 2.07% | +71,427 | +136,853 | -26,785 | -38,175 / -40,585 |
| `itm65_7dte_eod` (base) | +0.62% | +0.59% | +0.55% | 1.11 / 1.11 | 2.06% / 2.07% | +37,474 | +142,001 | -27,804 | -40,243 / -42,804 |
| `itm65_vol_size_eod` | +0.48% | +0.44% | +0.40% | 1.10 / 1.09 | 1.96% / 1.97% | +20,391 | +135,320 | -24,859 | -34,730 / -38,011 |
| `itm65_rv_pctile_eod` | +0.21% | +0.19% | +0.13% | 1.05 / 1.05 | 1.96% / 1.97% | -9,308 | +126,762 | -21,280 | -27,817 / -29,632 |
| `itm65_otm30_spread_eod` | -0.49% | -0.55% | -0.57% | 0.91 / 0.90 | 1.99% / 2.02% | +52,567 | **-10,045** | **-1,814** | -80,375 / -85,731 |
| `itm65_otm30_rv_spread_eod` | -0.60% | -0.64% | -0.68% | 0.86 / 0.86 | 1.87% / 1.90% | +14,902 | -8,547 | -1,286 | -56,372 / -60,152 |

- **Key structural findings:**
  1. **Intraday ORB option P&L is Gamma-driven, so debit spreads hurt:** single-leg `itm65_7dte_eod` earns `+142,001` from Gamma vs `+37,474` Delta and `-27,804` Theta. Selling the 0.30-delta OTM wing cuts Theta by 93% (`-1,814`), **but** flips Gamma negative (`-10,045`) and doubles two-leg transaction costs (`-80,375` bps / `-85,731` rupee), making spreads net losers (`-0.49%` / `-0.55%`).
  2. **60-day sample instability (S1 demoted):** shifting 15/20 symbols forward by 3 days dropped the baseline from `+2.90%` to `+0.62%` and dropped `S1` from `+2.98%` to `+0.21%` (below baseline). No filter should be promoted on 60-day data; keep all flags opt-in until multi-quarter Dhan/CSV validation runs.
  3. **Rupee-cost sensitivity:** Indian statutory charges + NSE lot sizes trim ~0.02–0.06pp on single-leg configs vs the bps model (preserving rankings) and hit two-leg spreads harder (~0.06pp extra from ₹20/order x 4 orders).

---

## Consolidated implementation order (when we implement all)

1. ~~**S6**~~ — walk-forward wiring for option studies — **DONE** (2026-12-03): `run_walk_forward(option_configs=...)`, `_evaluate_option`, `run_option_walk_forward`, `run_option_walk_forward_study`, and `tvlab options --walk-forward` / `--config-name`; tests in `tests/test_option_walkforward.py`.
2. ~~**S2**~~ — stop-aware dynamic DTE — **DONE** (2026-12-03); OOS-positive (and S1+S2 combo tested) but not promoted (higher DD, inconsistent per window).
3. ~~**S3**~~ — moneyness-aware premium stop — **DONE** (2026-12-03); measured inert in the delta-targeted simulator.
4. ~~**S1**~~ — IV percentile regime gate — **DONE (opt-in; demoted from promoted after Oct 8 – Dec 7 window shift)** (2026-12-03 / 2026-12-07): `rv_percentile` / `_trailing_rv_history`, `OptionSimConfig.max_rv_pctile`, sweep `itm65_rv_pctile_eod`, plus live wiring (`iv_percentile_from_panel`, `OptionFilterConfig.max_iv_pctile`, `--max-iv-pctile`); tests in `tests/test_options_sim.py` and `tests/test_options_scan.py`.
5. ~~**S5**~~ — IV/RV-informed sizing — **DONE** (2026-12-03): `vol_regime_size_multiplier`, sim + live flags, sweep `itm65_vol_size_eod`; tests in `tests/test_options_sim.py` and `tests/test_options_scan.py`. Not promoted (cost-fragile).
6. ~~**S4**~~ — time-of-day / expiry-week entry filter — **DONE** (2026-12-03): `max_entry_tod` + `avoid_expiry_weekday` on `OptionSimConfig`, sweeps `itm65_tod_cutoff_eod` (inert at 13:00), `itm65_tod_1100_eod` (marginal), `itm65_tod_1030_eod` (worse); tests in `tests/test_options_sim.py`. Expiry-week sweep awaits a real expiry calendar.
7. ~~**S8**~~ — premium-stop fill-model decision — **DONE** (2026-12-03): slippage direction confirmed adverse; `premium_stop_fill="worst"` conservative bound, sweep `itm65_stop_worst_fill_eod`; test in `tests/test_options_sim.py`. Measured: bound costs ~0.13pp and preserves the ranking.
8. ~~**S7**~~ — align option sizing with risk-mandate stop-distance bounds — **DONE** (2026-12-03): `enforce_stop_distance_bounds` on `OptionSimConfig`, sweep `itm65_stop_bounds_eod`; test in `tests/test_options_sim.py`. Measured inert on this sample; consistency guard, not an alpha filter.
9. ~~**Spreads / Greeks / Audit CLI**~~ — **DONE** (2026-12-07): `bs_greeks()`, trade-level Greeks attribution, `short_delta` debit spreads (`itm65_otm30_spread_eod`, `itm65_otm30_rv_spread_eod` — measured net negative for intraday ORB due to lost Gamma + 2x costs), `tvlab options audit`, 20-symbol `--rupee` validation, and `scripts/run_chain_snapshot.ps1`.

All items are implemented with default-off flags preserving baselines. Because shifting the 60-day window by 3 sessions swung the baseline from +2.90% to +0.62% and reversed S1 below baseline, **no filter or live default is promoted** until multi-quarter Dhan/CSV bars and >=5 daily chain snapshots exist.

Next steps (external data / daily operations):

1. Run `.\scripts\run_chain_snapshot.ps1 -RegisterTask -At "15:45"` (or run `tvlab chain snapshot` daily) until `data/option_chain/chain_features.parquet` holds >=5 sessions (currently 2: `2026-11-25`, `2026-12-07`).
2. Connect Dhan (`DHAN_CLIENT_ID` / `DHAN_ACCESS_TOKEN` + `TVLAB_DHAN_HISTORY_UNVERIFIED=1`) or place multi-quarter 5m broker CSVs in `data/live/` and run `scripts/validate_option_improvements.py --source dhan --rupee --worst` (or `--source csv`).
3. Keep running `tvlab options audit` as `data/scan_log.jsonl` grows across more sessions.

---

## Suggested live-command surface for each (so changes stay testable)

- `tvlab options --premium-grid` (S3 adjacent), `tvlab options --walk-forward` (S2, S5, S6), `tvlab options scan --max-iv-pctile` (S1, S4, S5), `tvlab options audit` (scan-log `veto_audit`), `tvlab chain snapshot` (`scripts/run_chain_snapshot.ps1`), `tvlab variants` (S6).
- Validation reproducer: `scripts/validate_option_improvements.py` (per-variant OOS table + Greeks attribution + `--worst` / `--rupee` / `--source`; writes `output/option_wf_validation_20*.csv`) and `scripts/fetch_option_validation_data.py`.
- Tests: `tests/test_options_sim.py`, `tests/test_options_scan.py`, `tests/test_option_chain.py`, `tests/test_signal_quality.py`, `tests/test_option_walkforward.py`.
