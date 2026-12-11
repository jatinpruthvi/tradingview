# NSE F&O Stocks 30-Minute Option Scalping Design (Approach C)

Date: 2026-12-11
Status: Approved for implementation across Phases 0–3

## Goal
Extend the 30-minute NSE option scalping pipeline (`NIFTY` / `BANKNIFTY`) to the liquid subset of the top 100 NSE F&O stocks in a phased, backtest-honest, and paper-test-observable architecture.

## Architecture (Phased, Reuse-First)

### Phase 0 — Structural Tradability & Cost-Hurdle Screen (`src/tvlab/screener/scalp_tradability.py`)
Single-stock monthly options (`DTE 5–25`) carry wider bid-ask spreads (`0.4%–2.5%`) and lower 30-min gamma than weekly index options. Before running signals or scanning 100 names:
- Compute causal 30-min expected underlying move: `ATR(5m) * sqrt(30 / 5)`.
- Estimate target-delta (`~0.60`) expected 30-min premium move: `abs(delta) * expected_spot_move`.
- Compute round-trip cost per unit: `round_trip_spread_inr + statutory_charges_per_unit + est_30m_bs_theta_inr`.
- Require `expected_prem_move >= 2.0 * round_trip_cost` alongside `OptionFilterConfig.weak()` liquidity floors (`vol >= 750`, `OI >= 750`, `spread <= 1.25%` on stocks; `vol >= 3000`, `OI >= 2000`, `spread <= 0.60%` on indices).

### Phase 1 — Multi-Stock Tournament & Adaptive Scalp Context
- **Preset (`config/presets/indian_stocks_scalp_30m.yaml`):**
  - Preserves the identical 30-min wall-clock lifecycle (`entry_timeout_min: 5.0`, `max_position_age_min: 30.0`, `hard_time_stop: true`, `max_total_idea_age_min: 35.0`, `no_entry_before_ist: "09:20"`, `no_entry_after_ist: "14:40"`, `force_flat_at_ist: "15:10"`).
  - Excludes `scalp_orb_30m` from stocks v1 (gap distortion); runs `scalp_bb_squeeze`, `scalp_vwap_pullback`, `scalp_sweep_reclaim`.
  - Wires `strategy_params`: `require_vwap_volume: true` (stocks must have `vwap_mode == "vwap"`, no TWAP fallback), `min_atr_pct: 0.0012`, `min_atr_pctile: 0.50` (trailing 50th percentile over 60 bars, causally shifted).
  - Tests **single profit mechanism per cell** (`hard_tp`, `trail`, or `partial`) so mechanisms never collide; floors SL at `max(sl_grid, 3.0 * rt_spread_pct)` (`floor_sl_to_spread_mult: 3.0`); requires `min_edge_cost_mult: 2.0`; uses `iv_rv_markup: 1.05` and `discrete_lots: false` historically to avoid guessing historical F&O lot revisions.
  - Selects at `75 bps` half-spread + `premium_stop_fill="worst"` and validates winner at `50 / 100 bps`.
- **Portfolio Risk & Tournament Generalization (`src/tvlab/strategy/scalp.py`, `scripts/scalp_tournament.py`):**
  - `DayRiskGuard` enforces **wall-clock IST per-symbol cooldown** (`cooldown_min_after_loss`), `max_open_positions: 2`, and `max_per_sector: 1`.
  - `scalp_tournament.py` adds `--profile index|stocks`, `--symbols`, generic `symbol_counts` + `n_contributing_symbols` + `max_symbol_pnl_share <= 0.20`, date-block bootstrap significance over IST days, and DSR over strategy×param×exit cells (not multiplied by cross-sectional stock count).

### Phase 2 — Thin Live Adapter over `options_scan.py` (`src/tvlab/screener/scalp_scan.py` & `tvlab scalp`)
- Evaluates only **closed** `5m` bars (`bar_ts + 5m <= now_ist`), deduplicated by `(symbol, signal_bar_ist)` with `60–90s` chain snapshot caching.
- Reuses `_fetch_chain_with_fallback`, `pick_option_contract(..., prefer_liquid=True)`, `ltp_features`, and `evaluate_option_candidate` configured from `OptionFilterConfig.weak(...)` (`max_scan_tod="14:40"`, `min_rv20_pct=None`, `require_htf_alignment=False`, `include_delivery=False`, `min_dte_index=1`, `min_dte_stock=7`, `max_iv_rv_ratio=1.05`, `block_opposing_coa=True`, `block_counter_index_tape=True`).
- Adds NSE F&O ban list (`nseindia.com/api/fo-secban`) + `fetch_fundamentals` earnings blackout (`-1..+2d`), Phase-0 live cost-hurdle gate, and live option-leg `marketLot` sizing.
- Applies `block_opposing_coa` uniformly until paper results justify per-strategy COA splits.

### Phase 3 — Paper Execution & Readiness Scorecard (`tvlab paper scan-trade/watch --tier scalp`, `tvlab scalp-report`)
- Appends all evaluated scalp candidates (approved & vetoed) to `data/scan_log.jsonl` with `tier="SCALP"` plus scalp metadata (`strategy`, `vwap_mode`, `hurdle_ratio`, `spread_pct`).
- Wires `PositionExitManager` with `hard_time_stop=True`, `time_stop_min=30.0`, `max_total_idea_age_min=35.0`, `mode="dynamic"`, `keep_hard_target_in_dynamic=True`.
- `summarize_scalp_paper_readiness` summarizes closed paper trades & `scan_log.jsonl` across paper days (`>= 10` sessions, `>= 20` trades, exit-reason distribution, hold durations, strategy & COA splits) so the user can review objective metrics before committing real capital.
