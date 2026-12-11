# Implementation Plan: NSE F&O Stocks 30-Min Scalp (Phases 0–3)

1. **Phase 0 (`src/tvlab/screener/scalp_tradability.py` + `tests/test_scalp_tradability.py`):**
   - Implement `ScalpTradabilityConfig`, `TradabilityRow`, `estimate_30m_cost_hurdle`, `screen_fo_tradability`.
   - Unit tests for hurdle ratio calculation, theta + charges deduction, liquidity floor rejection, and sorting.
2. **Phase 1 (`scalp.py`, `options_sim.py`, `indian_stocks_scalp_30m.yaml`, `scripts/scalp_tournament.py` + `tests/test_scalp_stocks_tournament.py`):**
   - Extend `ScalpLifecycleConfig` & `DayRiskGuard` for `cooldown_min_after_loss` and `max_per_sector`.
   - Add `require_vwap_volume` and `min_atr_pctile` to `_scalp_context` and strategy defaults in `scalp.py`.
   - Add `min_edge_cost_mult` and `floor_sl_to_spread_mult` to `OptionSimConfig` and `simulate_options`.
   - Create `config/presets/indian_stocks_scalp_30m.yaml` with single-mechanism exit arms, `strategy_params`, and liquid F&O basket.
   - Update `scripts/scalp_tournament.py` (`--profile index|stocks`, `--symbols`, wired `strategy_params`, time-based portfolio `DayRiskGuard`, fixed DSR `n_trials`, `exit_mechanisms` single-arm loop, `50/75/100` stress check, concentration & date-block bootstrap, generalized promotion gate).
3. **Phase 2 & 3 (`src/tvlab/screener/scalp_scan.py`, `src/tvlab/execution/watch.py`, `src/tvlab/cli.py` + `tests/test_scalp_scan.py`):**
   - Implement `scan_live_scalp`, `exit_policy_from_scalp_preset`, F&O ban & earnings blackout checks, closed-bar cutoff, `(symbol, signal_bar)` dedup cache, `60–90s` chain cache, and `summarize_scalp_paper_readiness`.
   - Wire `tvlab scalp`, `tvlab scalp-report`, and `--tier scalp` in `tvlab paper scan-trade` and `tvlab paper watch`.
4. **Verification:**
   - Run targeted scalp test suites + full `pytest` suite.
   - Run Phase 0 live screen & `tvlab scalp` baseline check to verify end-to-end live behavior.
