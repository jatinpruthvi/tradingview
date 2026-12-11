# 30-Minute NSE Index Options Scalping Strategy & Tournament Design

**Date:** 2026-12-11
**Status:** Finalized for review
**Scope:** Two-phase architecture — **Phase 1 (Backtest Tournament & Lifecycle Parity)** establishes a single canonical `ScalpLifecycleConfig` enforced identically in `options_sim.py` and `PositionExitManager`, adds pending-order TTL + wall-clock 30-min aging + churn/risk guards, and benchmarks 4 causal scalping strategies on `^NSEI` and `^NSEBANK`; **Phase 2 (Live Promotion)** wires only strategies that pass the full out-of-sample, cost-stress, and tail-risk gate into `options_scan` / `PositionExitManager`.

---

## 1. Objectives & Canonical Order/Position Lifecycle

1. **Market & Instruments:** NSE Index Options (`NIFTY` and `BANKNIFTY`, `CE` and `PE`, `DTE >= 2` to avoid 0–1 DTE expiry-pin regime unless tested separately).
2. **Single Source of Truth (`ScalpLifecycleConfig`):**
   One frozen configuration drives the preset, `OptionSimConfig` (Phase 1), and `ExitPolicyConfig` (Phase 2):
   - `signal_ttl_bars = 1` (signal valid only on the immediate next bar; `<= 5 min` on `5m`, `<= 2 min` on `1m`)
   - `entry_timeout_min = 5.0` (pending unfilled LIMIT order TTL; `30.0` min tested as an explicit tournament stress comparison)
   - `max_position_age_min = 30.0` (hard wall-clock cap from **fill timestamp**)
   - `max_hold_bars = 6` on `5m` / `30` on `1m` (secondary bar-count backstop only; wall-clock hits first on any feed gap)
   - `hard_time_stop = True` (forces unconditional exit at `max_position_age_min`, **including winning trades**; overrides `ExitPolicyConfig.time_stop_min_gain_pct = 0.0`)
   - `max_total_idea_age_min = 35.0` (signal-bar close → exit; **hard invariant**). Remaining hold budget shrinks minute-for-minute by pending wait: a limit that fills at minute 5 gets 30 min of position life (total 35), a limit filling at minute 29 under the `30.0` stress arm gets **6 min**, not a fresh 30. Without this cap the `30.0` pending arm silently becomes a 60-min idea (1 signal + 30 pending + 30 hold) and is not comparable to the `5.0` arm.
   - `mode = "dynamic"` (mandatory in `ExitPolicyConfig`, since static mode skips time stops)
   - `no_entry_before_ist = "09:20"` (blocks opening 5m spike for non-ORB setups), `no_entry_after_ist = "14:40"` (so every fresh entry can live a full 30 min), `force_flat_at_ist = "15:10"`

3. **Canonical State Machine & Three-Clock Separation:**

```
[SIGNAL_BAR_CLOSE] --(age <= 1 bar, in window, risk & cooldown ok)--> [ORDER_PENDING]
   │                                                                       │
   │ (stale / outside window / halted / cooldown)                          ├─(fill hit before entry_timeout_min)--> [POSITION_OPEN]
   ▼                                                                       │                                           │
[SKIPPED]                                                                  └─(entry_timeout_min / 15:10 IST)─────────► [CANCELLED_TTL / EXPIRED_FLAT]
                                                                                                                       │
                                       ┌───────────────────────────────────────────────────────────────────────────────┘
                                       ▼ (OCO: first triggered exit wins, strictly in priority order)
                      [STOP_GAP -> UNDERLYING_STOP -> FAILED_BREAKOUT -> PREMIUM_STOP /
                       BREAKEVEN_STOP / TRAILING_STOP -> PARTIAL_TP / PREMIUM_TARGET ->
                       SESSION_FLAT -> LOSING_TIME_STOP -> HARD_TIME_EXIT_30M]
```

| Clock | Anchor (`t = 0`) | Canonical Limit | Action on Expiry | Config Key |
| :--- | :--- | :--- | :--- | :--- |
| **Signal staleness** | Signal bar `i` close | `<= 1 bar` (`5m`: `5 min`, `1m`: `<= 2 min`) | Discard signal; do not place order | `signal_ttl_bars = 1` |
| **Pending order age** | Order placed/accepted | `5.0 min` default (`30.0 min` stress arm) | Cancel unfilled LIMIT (`entry_timeout`) | `entry_timeout_min` |
| **Open position age** | Fill timestamp | **30.0 min wall-clock** (unconditional) | Force exit (`time_exit` / `TIME_STOP`) | `max_position_age_min = 30.0`, `hard_time_stop = True` |
| **Session hard flat** | IST wall clock | No entry `> 14:40`; flat at `15:10 IST` | Cancel pending & flatten open | `no_entry_after_ist`, `force_flat_at_ist` |

- **Zero Lookahead:** All strategies must pass `tvlab.validation.lookahead` (`signals[i]` depends strictly on bars `<= i`).

---

## 2. Phase-1 Execution, Exit Priority & Risk Model (`options_sim.py` & `exit_manager.py`)

### 2.1 Pending-Order & Wall-Clock Parity Extensions (`options_sim.py`)
Add opt-in fields to `OptionSimConfig` (defaults preserve existing non-scalp studies):
- `entry_style: str = "next_open"` — `"next_open"` (legacy), `"market"` (fill at next open + spread), or `"limit_at_signal"` (places passive BUY LIMIT at signal-close fair option price minus `entry_limit_offset_bps`).
- `entry_limit_offset_bps: float = 0.0` — passive limit offset below signal-close fair option price.
- `entry_timeout_bars: Optional[int] = None` & `entry_timeout_min: Optional[float] = None` — tracks pending limit orders bar-by-bar; cancels with `skipped["entry_timeout"] += 1` if unfilled past TTL or `force_flat_at_ist`.
- `entry_fill_assumption: str = "cross"` — `"touch"` (option premium implied by the adverse spot extreme of the fill bar reaches `limit_px`) vs conservative `"cross"` (requires a trade-through of `limit_px`, not just a touch). Direction-aware: for CE the relevant extreme is the bar low, for PE the bar high; the synthetic option premium at that spot extreme is computed with the **entry-time strike/IV frozen at signal** (documented approximation — IV drift between signal and fill is a stress-sensitivity, §5.1, not modelled tick-by-tick).
- `entry_style` is assigned **per strategy**, not globally: `scalp_vwap_pullback` and `scalp_sweep_reclaim` (mean-reversion entries) use `limit_at_signal`; `scalp_bb_squeeze` and `scalp_orb_30m` (momentum breakouts) use `market` at next open. A passive limit below a breakout close is structurally unfilled and would manufacture a fictitious fill rate for breakout setups.
- On a limit fill inside bar `j`, `fill_ts = times[j]` is only an upper bound on age; `max_hold_min` is therefore enforced at bar granularity on `5m` (error ≤ 5 min, aligned because `30.0` is a multiple of the bar) and requires `1m` execution bars for any sub-bar claim. The parity test (§7) asserts exit **bar**, not intra-bar timestamp, as the contract.
- `max_hold_min: Optional[float] = None` — wall-clock check `(times[i] - times[entry_i]).total_seconds() / 60.0 >= max_hold_min`, evaluated alongside `max_hold_bars` (whichever triggers first).

### 2.2 Live Exit-Manager Parity Extension (`exit_manager.py`)
- Add `hard_time_stop: bool = False` and `max_total_idea_age_min: Optional[float] = None` to `ExitPolicyConfig`.
  - When `hard_time_stop = True`, `TIME_STOP` fires unconditionally once `elapsed_from_fill_min >= eff_time_stop` **regardless of whether `gain_now` is positive or negative**, matching `options_sim.py`'s unconditional 30-min exit.
  - When `max_total_idea_age_min` is set, `TIME_STOP` also fires unconditionally once `(now_ist - opened_at_iso) >= max_total_idea_age_min`, enforcing the same signal/order-placement → exit total-age cap (`35.0 min`) as `options_sim.py`.
  - When `hard_time_stop = False` (default), existing `gain_now < time_stop_min_gain_pct` behavior stays unchanged for non-scalp workflows.
- Add optional `soft_time_stop_min: Optional[float] = None` (e.g. `15.0` min when `gain_now < 0.0`, matching `losing_time_stop_fraction = 0.50` in `options_sim.py`).

### 2.3 Deterministic Exit Priority & OCO Semantics
Both `simulate_options()` and `PositionExitManager` enforce the same strict priority order (first hit wins, all other stops/targets cancelled):
1. **Gap at open** through `underlying_stop` or `premium_stop` → `underlying_stop_gap` / `premium_stop_gap` (backtest).
2. **Catastrophic `underlying_stop`** (`STOP_SPOT` / `underlying_stop`).
3. **`FAILED_BREAKOUT` handling:** `options_sim.py` has no tick-level `FAILED_BREAKOUT` stop today, so the 30m scalp preset **explicitly sets `failed_breakout_stop: False`** in both Phase 1 and Phase 2 (relying instead on `underlying_stop`, `premium_stop`, and `soft_time_stop_min = 15.0` which both engines share 1:1). This removes tick-vs-bar divergence from the parity contract.
4. **Primary `premium_stop` / `breakeven_stop` / `trailing_stop`** — evaluated **strictly before** `premium_target` on ambiguous same-bar touches (`premium_stop_fill = "worst"` in cost stress).
5. **`partial_target` / `premium_target`** (`PARTIAL_TP` / `TARGET_HIT`).
6. **Session hard flat** (`15:10 IST` → `session_exit` / `SESSION_FLAT`).
7. **Soft losing time stop** (`15 min` when still losing → `losing_time_stop`).
8. **Hard 30-min position cap** (`30.0 min` wall-clock or `max_hold_bars` → `time_exit` / `TIME_STOP`).

### 2.4 Churn Prevention, Risk Caps & Cost-Stress Grid
- `max_open_positions = 1` per index.
- `cooldown_bars_after_loss = 2` (`10 min` on `5m`) after any stop-out (`premium_stop` / `underlying_stop`).
- `max_entries_per_day = 4` per index; `max_consecutive_losses_per_day = 2`.
- `daily_loss_limit_pct = 0.015` (1.5% of equity) AND `daily_loss_limit_inr` daily kill-switch.
- **Owner:** neither `simulate_options()` (single-symbol, resets cash per run) nor `PositionExitManager` (per-position, stateless across positions) can enforce cooldown/daily-loss today. Add a shared `DayRiskGuard` (one instance across `^NSEI` + `^NSEBANK`, one equity base) invoked by the tournament runner and by `options_scan`/`paper watch`; portfolio-level results aggregate both indices against that single base instead of running two independent ₹1L experiments whose combined risk is 2× the stated limit.
- Fixed risk per trade (`risk_per_trade = 0.01`), discrete NSE index lots (`lot_size` enforced), `max_premium_pct = 0.10`.
- **Cost & Spread Stress:** `use_rupee_costs = True` (`ChargesConfig` statutory charges + ₹20/order brokerage), `iv_rv_markup = 1.05` (aligned identically with Phase 2 `max_iv_rv_ratio = 1.05`), and `option_spread_bps` stress grid `{15, 25, 35}` bps per side (`0.15%`, `0.25%`, `0.35%`) plus `premium_stop_fill = "worst"`.

---

## 3. Shared Causal Signal Helpers (`src/tvlab/strategy/scalp.py`)

All scalping setups live in `src/tvlab/strategy/scalp.py`, registered via `tvlab.strategy.register(...)` and imported by `src/tvlab/strategy/__init__.py`:

1. **Session Clock & Active Windows (`Asia/Kolkata`):**
   - Resets per IST calendar date.
   - Morning window `09:20–11:30 IST` and afternoon window `13:15–14:40 IST` (`allow_midday = False` default; midday chop tested as explicit variant).
2. **Causal Session VWAP / TWAP with Explicit Mode Visibility:**
   - `session_vwap_or_twap(df) -> Tuple[pd.Series, pd.Series]` returns both the causal anchor series and per-session `mode` (`"vwap"` if `cum_vol > 0`, `"twap"` if `cum_vol <= 0` as on Yahoo `^NSEI` / `^NSEBANK`).
   - Cumulative sum strictly resets at `09:15 IST` and depends only on bars `<= i`.
3. **Shared Regime / Volatility Gate (`min_atr_pct` / `min_rv20_pct`):**
   - Enforced uniformly across all 4 strategies so dead low-volatility sessions cannot trigger trades that lose immediately to spread + theta.
4. **Causal Higher-Timeframe Bias (`15m` / `1h`):**
   - Resampled causal bias via `trend_filter` (mandatory for pullback, squeeze, and ORB; tested `True` vs `False` for sweep mean-reversion).
5. **Dual-Timeframe Ready:**
   - Primary tournament runs on `5m` (`60d` Yahoo / multi-year Dhan). Where `1m` bars exist (`^NSEI` 7d Yahoo or Dhan `1m`), tournament also supports `5m` signal + `1m` execution/TTL simulation.

---

## 4. The 4 Candidate Strategies

All strategies emit causal `signal` (`+1` CE, `-1` PE, `0` flat), `stop` (catastrophic underlying invalidation), `target`, and `tag`:

1. **`scalp_vwap_pullback` (Session TWAP/VWAP + EMA Pullback):**
   - *Trend:* `bias == +1` AND `EMA(9) > EMA(21)` AND `close > session_vwap_twap` (inverse for `-1`).
   - *Trigger:* Pullback touches `[min(EMA9, VWAP/TWAP) - 0.2*ATR, EMA9 + 0.1*ATR]` without closing below `EMA21`, followed by closed trend-resumption bar (`close > open` and `close > EMA9`).
   - *Stop / Target:* `stop = min(low[i], low[i-1]) - stop_buffer_atr * ATR(14)`; `target = close + 2.0 * (close - stop)`.
2. **`scalp_sweep_reclaim` (Intraday Liquidity Sweep & Reclaim):**
   - *Reference:* Strictly causal rolling `12`-bar (`60m`) swing high/low (`shift(1).rolling(12)`) or completed prior-day `PDH`/`PDL`.
   - *Trigger:* Single-bar sweep & reclaim (`bar i` wicks beyond level and closes back inside/across it, `confirm_close=True`; optional `sweep_window=2` counted explicitly in DSR trial count `N_total`).
   - *Stop / Target:* `stop` beyond sweep wick extreme (`+- stop_buffer_atr * ATR`); `target` at `2.0R`.
3. **`scalp_bb_squeeze` (Volatility Compression Squeeze Breakout):**
   - *Setup:* `BB(20, 2.0)` width in bottom `30th` percentile of causal trailing `60` bars on bar `i - 1`.
   - *Trigger:* Closed `5m` bar outside `BB_upper`/`BB_lower` with `RSI(14) > 55` (CE) / `< 45` (PE) and `bar_range > 1.0 * ATR(14)`.
   - *Stop / Target (unambiguous):* For long, `stop = max(BB_mid, close - 1.0 * ATR(14))` (for short, `min(BB_mid, close + 1.0 * ATR(14))`) — whichever is closer to `close`, clamped by `min_stop_distance_pct` — and `target = close + 2.2 * (close - stop)` (inverse for short).
4. **`scalp_orb_30m` (True Opening-Range Breakout, 30-Min Hold):**
   - *Definition:* Wraps `orb` (`confirm_close=True`, `max_chase_ratio=0.75`, `stop_mode="midpoint_on_wide"`) on true opening range (`09:15–09:30` = 3 bars or `09:15–09:45` = 6 bars), entries strictly `<= 11:30 IST`, `max_hold_min = 30.0`, and **explicitly emits `tag = "ORB_30M"`** so `PositionExitManager`'s `"ORB" in setup.upper()` guard always matches.

---

## 5. Tournament, Walk-Forward & Promotion Gates (`scripts/scalp_tournament.py`)

### 5.1 Experimental Grid & Global DSR Accounting
- Benchmarks all 4 strategies × per-strategy entry models (§2.1; `limit_at_signal` with `entry_timeout_min` in `{5.0, 30.0}` subject to `max_total_idea_age_min`) × SL/TP grid (`SL` `{0.25, 0.30}`, `TP` `{1.35, 1.50, None}`) × `target_delta` `{0.50, 0.55, 0.65}` × DTE `{2.0, 4.0}` × spread stress `{15, 25, 35}` bps across `^NSEI` and `^NSEBANK`, with `discrete_lots=True` and the live NSE lot sizes (fractional-contract results are not promotable to live). `target_delta` was missing from the grid — delta choice is a first-order scalp variable (premium decay vs spot sensitivity) and must be counted in trials.
- **Data sufficiency:** Yahoo `5m` (~60d) supports only a single 45/15 split and cannot satisfy §5.2's per-fold minimums. Yahoo is therefore a **smoke/sanity source only**; the promotion gate runs exclusively on multi-year Dhan `5m` (signal) / `1m` (execution) with `>= 3` walk-forward folds. If Dhan history cannot be obtained, Phase 1 reports "insufficient data" rather than promoting on one fold.
- Reports **exact global trial count** `N_total = sum(variants_per_strategy) × entry_models × exit_cells × target_deltas × dtes × indices × timeframes` and computes **Deflated Sharpe Ratio (DSR)** over `N_total` (while spread-stress `{15, 25, 35}` bps runs as a robustness stress test on candidates rather than an optimization axis).
- **Walk-Forward:** Rolling calendar-block OOS validation (`45d` train / `15d` test on 60d Yahoo; `60d` / `15d` on multi-year Dhan), plus regime slices (trending vs range, high vs low RV). No random splits.

### 5.2 Promotion Gate (All Criteria Required Before Phase 2)
1. **Per-Index Sample Size:** `>= 30` trades on `NIFTY` AND `>= 30` trades on `BANKNIFTY` (`>= 60` combined), with `>= 10` trades per calendar fold.
2. **Net Expectancy & Cost Stress:**
   - At `15 bps` spread + `use_rupee_costs = True`: `profit_factor >= 1.25` and net expectancy `>= ₹50/lot/trade` **and** `>= 1.5%` of average premium risked per trade (absolute ₹/trade alone scales with lot count and capital, so both normalizations are required).
   - At **`35 bps` spread + `premium_stop_fill = "worst"` + `use_rupee_costs = True`**: `profit_factor >= 1.15` and positive net INR expectancy.
3. **Global Statistical Significance:** Global `DSR >= 0.50` computed over full `N_total`.
4. **Tail-Risk & Hold-Time Sanity:**
   - Max losing streak `<= 5`, max intraday loss within `daily_loss_limit_pct` (`1.5%`), plus reported worst 5-trade drawdown, 95th-percentile loss, break-even win rate vs actual win rate, and MAE/MFE.
   - Median hold in `5–25 min` and **`time_exit` share `<= 40%`** of all exits (disqualifies slow/stalled setups that rely on timing out at 30 min).

---

## 6. Phase 2: Live / Paper Wiring (Conditional on Phase-1 Winner)

Triggered **only** if at least one strategy passes Section 5.2:
1. Create `config/presets/indian_index_scalp_30m.yaml` pinned to the winning strategy and `ScalpLifecycleConfig`:
   - `mode: "dynamic"`, `time_stop_min: 30.0`, `orb_time_stop_min: 30.0`, `hard_time_stop: True`, `max_total_idea_age_min: 35.0`, `soft_time_stop_min: 15.0`, `entry_timeout_min: 5.0` (or `30.0` only if Phase 1 proved it superior **under `max_total_idea_age_min = 35.0`**), `failed_breakout_stop: False` (matching Phase 1 1:1), `no_entry_after_ist: "14:40"`, `force_flat_at_ist: "15:10"`.
   - Exit-dynamics pins (defaults silently diverge from `options_sim` if left unset): `breakeven_at_gain_pct`, `trail_after_gain_pct`/`trail_drawdown_pct`, `partial_tp_gain_pct`/`partial_tp_fraction`, and **`keep_hard_target_in_dynamic: True`** — with the current default `False`, `TARGET_HIT` never fires in dynamic live mode, so a `premium_target`-dependent winner would never take profit live. Every §2.4/§5.1 value used in the tournament must appear verbatim in this preset; the parity test reads the preset, not hand-copied literals.
2. Parity alignment in `options_scan.py`:
   - `max_iv_rv_ratio = 1.05` (matching Phase-1 `iv_rv_markup = 1.05`).
   - `min_dte_index = 2` (matching Phase-1 `dte_days in {2, 4}`; 0–1 DTE forbidden unless explicitly studied).
   - Live Index COA gate (`opposing_coa_regime` vetoed, `net_writer_bias` aligned), `spread <= 0.35–0.50%`.
3. **Paper Validation Bar:** `>= 10` sessions (~2 trading weeks) and `>= 20` paper trades in `tvlab paper watch` with observed exit-reason distribution consistent with Phase 1 before live deployment.

---

## 7. Phase-1 Deliverables & Build Order

1. **`src/tvlab/execution/exit_manager.py` (P0):** `hard_time_stop: bool = False`, `max_total_idea_age_min: Optional[float] = None`, and `soft_time_stop_min: Optional[float] = None` in `ExitPolicyConfig`, plus unconditional `TIME_STOP` on winners when `hard_time_stop=True` and `TIME_STOP` at `max_total_idea_age_min` from `opened_at_iso`.
2. **`src/tvlab/backtest/options_sim.py` (P0):** pending-limit entry + TTL (`entry_style`, `entry_limit_offset_bps`, `entry_timeout_bars`/`min`, `entry_fill_assumption`), wall-clock `max_hold_min`, and `max_total_idea_age_min` shrinking remaining hold by pending wait.
3. **`tests/test_scalp_lifecycle_parity.py` (P0):** cross-engine **Lifecycle Contract Parity Test** feeding identical synthetic timestamps, fill prices, 30-min expiration (both winners and losers), late-fill `max_total_idea_age_min = 35.0` compression, stop breaches, and `15:10 IST` session flat into both `simulate_options()` and `PositionExitManager` to verify identical exit reasons and exit bars/elapsed times.
4. **`src/tvlab/strategy/scalp.py` & `src/tvlab/strategy/__init__.py` (P1):** `ScalpLifecycleConfig`, `DayRiskGuard` (shared across `^NSEI` + `^NSEBANK` on one equity base with `cooldown_bars_after_loss`, `max_entries_per_day`, `max_consecutive_losses_per_day`, `daily_loss_limit_pct`/`inr`), `ScalpVwapPullback`, `ScalpSweepReclaim`, `ScalpBbSqueeze`, `ScalpOrb30m` (emitting `ORB_30M`), `session_vwap_or_twap`, IST window & `min_atr_pct` helpers.
5. **`config/presets/indian_index_scalp_30m.yaml` (P1):** canonical `ScalpLifecycleConfig` + exit-dynamics + tournament preset (read directly by tests and `scripts/scalp_tournament.py`).
6. **`scripts/scalp_tournament.py` (P1):** head-to-head tournament, spread stress matrix (`15/25/35` bps + `premium_stop_fill="worst"`), `>= ₹50/lot/trade` + `>= 1.5%` premium-risked gate, calendar walk-forward (Yahoo smoke-only vs Dhan `>= 3` folds for promotion), global DSR over `N_total`, and tail/hold-time scorecard.
7. **`tests/test_scalp_strategies.py` (P1):** TWAP zero-volume fallback, `09:15 IST` session reset & causality checks, `lookahead_audit` on all 4 strategies, pending-order TTL & fill-assumption tests, `DayRiskGuard` churn/cooldown tests.
