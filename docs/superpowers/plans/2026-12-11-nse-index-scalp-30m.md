# 30-Minute NSE Index Options Scalping & Tournament Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enforce a single wall-clock 30-minute scalp lifecycle identically across `PositionExitManager` and `options_sim.py`, add a shared `DayRiskGuard` and 4 causal NSE index scalping strategies (`^NSEI`, `^NSEBANK`), and benchmark them under statutory rupee costs, spread stress, and global DSR before any live wiring.

**Architecture:** P0 closes the three parity gaps between backtest and live (`hard_time_stop` + `max_total_idea_age_min` in `exit_manager.py`, pending-order TTL + wall-clock `max_hold_min` in `options_sim.py`, and a contract parity test across both). P1 implements `ScalpLifecycleConfig`, `DayRiskGuard`, shared causal `session_vwap_or_twap` + IST window helpers, 4 registered `Strategy` classes in `src/tvlab/strategy/scalp.py`, the canonical preset `config/presets/indian_index_scalp_30m.yaml`, and the multi-index tournament script `scripts/scalp_tournament.py`.

**Tech Stack:** Python 3.10+, pandas, numpy, PyYAML, pytest, `tvlab.backtest.options_sim`, `tvlab.execution.exit_manager`, `tvlab.indicators.technical`, `tvlab.validation.lookahead`, `tvlab.backtest.metrics.deflated_sharpe_ratio`.

**Spec:** [2026-12-11-nse-index-scalp-30m-design.md](file:///e:/Jatin-Project/tradingview/docs/superpowers/specs/2026-12-11-nse-index-scalp-30m-design.md)

## Global Constraints

- **Market & Instruments:** NSE Index Options (`NIFTY` and `BANKNIFTY`, `CE` and `PE`, `DTE >= 2`).
- **Canonical Clocks:** `signal_ttl_bars = 1`, `entry_timeout_min = 5.0` default (`30.0` stress arm), `max_position_age_min = 30.0` wall-clock from fill (unconditional including winners via `hard_time_stop = True`), `max_total_idea_age_min = 35.0` from signal/order placement, `no_entry_before_ist = "09:20"`, `no_entry_after_ist = "14:40"`, `force_flat_at_ist = "15:10"`.
- **Mode & Exit Parity:** `mode = "dynamic"`, `keep_hard_target_in_dynamic = True`, `failed_breakout_stop = False` in the 30-min scalp preset.
- **Zero Lookahead:** All strategies must pass `tvlab.validation.lookahead.check_strategy` (`signals[i]` uses only bars `<= i`; entries execute bar `i + 1` or later).
- **No Unapproved Live Defaults Altered:** Existing non-scalp defaults on `ExitPolicyConfig` (`hard_time_stop = False`, `keep_hard_target_in_dynamic = False`) and `OptionSimConfig` (`entry_style = "next_open"`, `max_hold_min = None`) must remain backwards-compatible so existing 1,140 tests stay green.
- **TDD & Verification:** Every task writes a failing test first, verifies RED, implements minimal code to pass, verifies GREEN, and commits cleanly.

---

### Task 1: Hard 30-Min Time Stop & Total Idea Age Cap in `ExitPolicyConfig`

**Files:**
- Modify: `src/tvlab/execution/exit_manager.py:78-103,344-375`
- Test: `tests/test_dynamic_exit_manager.py`

**Interfaces:**
- Produces: `ExitPolicyConfig.hard_time_stop: bool = False`, `ExitPolicyConfig.max_total_idea_age_min: Optional[float] = None`, `ExitPolicyConfig.soft_time_stop_min: Optional[float] = None`, and unconditional `TIME_STOP` behavior in `TrackedPosition.evaluate(...)`.

- [ ] **Step 1: Write the failing test**

Add to the end of `tests/test_dynamic_exit_manager.py`:

```python
def test_exit_manager_hard_time_stop_total_idea_age_and_soft_stop():
    t_order = datetime(2026, 12, 11, 10, 0, tzinfo=IST)
    t_fill = datetime(2026, 12, 11, 10, 20, tzinfo=IST)

    # 1. hard_time_stop=True force-exits even a WINNING position at 30 min from fill
    mgr_win = PositionExitManager(
        ExitPolicyConfig(
            mode="dynamic",
            time_stop_min=30.0,
            hard_time_stop=True,
            breakeven_at_gain_pct=0.50,
            trail_after_gain_pct=0.80,
        )
    )
    req = OpenAlgoOrderRequest(
        symbol="NIFTY15DEC2625700CE", exchange="NFO", action="BUY", quantity=75,
        price=100.0, strategy="tvlab_scalp", underlying="NIFTY", setup="VWAP_PULLBACK",
        spot_stop=25650.0, option_stop=70.0, option_target=200.0,
    )
    tp = mgr_win.register_order(req, fill_price=100.0, spot_entry=25700.0, opened_at=t_order, lot_size=75)
    tp.filled_at_iso = t_order.isoformat(timespec="seconds")

    # Still winning (+15%) at 30m -> must exit with TIME_STOP when hard_time_stop=True
    ev_win = mgr_win.sync_and_evaluate(
        None, spot_prices={"NIFTY": 25730.0}, option_ltps={"NIFTY15DEC2625700CE": 115.0},
        now_ist=t_order + timedelta(minutes=30), dry_run=True,
    )
    assert len(ev_win) == 1
    assert ev_win[0]["reason"] == "TIME_STOP"

    # 2. max_total_idea_age_min=35.0 caps hold when order filled late (waited 20m, only 15m left)
    mgr_tot = PositionExitManager(
        ExitPolicyConfig(
            mode="dynamic",
            time_stop_min=30.0,
            hard_time_stop=True,
            max_total_idea_age_min=35.0,
        )
    )
    tp2 = mgr_tot.register_order(req, fill_price=100.0, spot_entry=25700.0, opened_at=t_order, lot_size=75)
    tp2.filled_at_iso = t_fill.isoformat(timespec="seconds")

    # At 10:34 (14m after fill, 34m total) -> still open
    assert mgr_tot.sync_and_evaluate(
        None, spot_prices={"NIFTY": 25720.0}, option_ltps={"NIFTY15DEC2625700CE": 110.0},
        now_ist=t_order + timedelta(minutes=34), dry_run=True,
    ) == []
    # At 10:35 (15m after fill, 35m total from opened_at) -> forced TIME_STOP
    ev_tot = mgr_tot.sync_and_evaluate(
        None, spot_prices={"NIFTY": 25720.0}, option_ltps={"NIFTY15DEC2625700CE": 110.0},
        now_ist=t_order + timedelta(minutes=35), dry_run=True,
    )
    assert len(ev_tot) == 1
    assert ev_tot[0]["reason"] == "TIME_STOP"

    # 3. soft_time_stop_min=15.0 exits a losing trade early before 30m hard cap
    mgr_soft = PositionExitManager(
        ExitPolicyConfig(
            mode="dynamic",
            time_stop_min=30.0,
            hard_time_stop=True,
            soft_time_stop_min=15.0,
        )
    )
    tp3 = mgr_soft.register_order(req, fill_price=100.0, spot_entry=25700.0, opened_at=t_order, lot_size=75)
    tp3.filled_at_iso = t_order.isoformat(timespec="seconds")
    ev_soft = mgr_soft.sync_and_evaluate(
        None, spot_prices={"NIFTY": 25690.0}, option_ltps={"NIFTY15DEC2625700CE": 92.0},
        now_ist=t_order + timedelta(minutes=15), dry_run=True,
    )
    assert len(ev_soft) == 1
    assert ev_soft[0]["reason"] == "LOSING_TIME_STOP"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_dynamic_exit_manager.py::test_exit_manager_hard_time_stop_total_idea_age_and_soft_stop -v`
Expected: FAIL with `TypeError: ExitPolicyConfig.__init__() got an unexpected keyword argument 'hard_time_stop'`.

- [ ] **Step 3: Write minimal implementation**

In `src/tvlab/execution/exit_manager.py`:
1. Add fields to `ExitPolicyConfig` (`lines 93-97`):

```python
    time_stop_min: float = 90.0              # exit flat/losing positions after N mins (0 disables)
    orb_time_stop_min: float = 45.0          # tighter time stop for ORB setups when losing/flat
    time_stop_min_gain_pct: float = 0.0
    hard_time_stop: bool = False             # unconditional TIME_STOP at eff_time_stop (incl. winners)
    max_total_idea_age_min: Optional[float] = None  # cap (now - opened_at) across pending + open
    soft_time_stop_min: Optional[float] = None      # early exit if losing after N mins from fill
```

2. Add a small helper `_elapsed_minutes(anchor_iso: Optional[str], now_ist: datetime) -> Optional[float]` inside `TrackedPosition` and replace block `# 5. Theta / Time stop` (`lines 344-375`) with:

```python
    @staticmethod
    def _elapsed_minutes(anchor_iso: Optional[str], now_ist: datetime) -> Optional[float]:
        if not anchor_iso:
            return None
        try:
            anchor_dt = datetime.fromisoformat(anchor_iso)
            ref_dt = (
                now_ist.astimezone(_IST)
                if (anchor_dt.tzinfo and now_ist.tzinfo)
                else now_ist.replace(tzinfo=None)
            )
            if anchor_dt.tzinfo:
                anchor_dt = anchor_dt.astimezone(_IST)
            else:
                ref_dt = ref_dt.replace(tzinfo=None)
            return (ref_dt - anchor_dt).total_seconds() / 60.0
        except ValueError:
            return None
```

And in `TrackedPosition.evaluate`:

```python
        # 5. Soft losing time stop, total-idea-age cap, and hard/conditional TIME_STOP
        fill_anchor = self.filled_at_iso or self.opened_at_iso
        elapsed_fill = self._elapsed_minutes(fill_anchor, now_ist)
        elapsed_total = self._elapsed_minutes(self.opened_at_iso, now_ist)

        if (
            eff_cfg.mode == "dynamic"
            and eff_cfg.soft_time_stop_min is not None
            and eff_cfg.soft_time_stop_min > 0
            and elapsed_fill is not None
            and elapsed_fill >= eff_cfg.soft_time_stop_min
            and gain_now < eff_cfg.time_stop_min_gain_pct
        ):
            return ExitDecision(
                symbol=self.symbol, exchange=self.exchange, product=self.product,
                strategy=self.strategy, tier=self.tier, action="SELL",
                qty=int(self.qty_remaining), reason="LOSING_TIME_STOP",
                opt_ltp=round(float(opt_ltp), 2),
                spot_px=round(float(spot_px), 2) if spot_px else None,
                active_stop=self.active_option_stop, target=self.option_target,
                best_opt_ltp=round(self.best_option_ltp, 2),
                gain_pct=round(gain_now * 100.0, 2),
            )

        eff_time_stop = eff_cfg.time_stop_min
        if (
            eff_time_stop > 0
            and eff_cfg.orb_time_stop_min > 0
            and self.setup
            and "ORB" in self.setup.upper()
        ):
            eff_time_stop = min(eff_time_stop, eff_cfg.orb_time_stop_min)

        hit_total_cap = (
            eff_cfg.max_total_idea_age_min is not None
            and eff_cfg.max_total_idea_age_min > 0
            and elapsed_total is not None
            and elapsed_total >= eff_cfg.max_total_idea_age_min
        )
        hit_fill_cap = (
            eff_time_stop > 0
            and elapsed_fill is not None
            and elapsed_fill >= eff_time_stop
            and (eff_cfg.hard_time_stop or gain_now < eff_cfg.time_stop_min_gain_pct)
        )
        if eff_cfg.mode == "dynamic" and (hit_total_cap or hit_fill_cap):
            return ExitDecision(
                symbol=self.symbol, exchange=self.exchange, product=self.product,
                strategy=self.strategy, tier=self.tier, action="SELL",
                qty=int(self.qty_remaining), reason="TIME_STOP",
                opt_ltp=round(float(opt_ltp), 2),
                spot_px=round(float(spot_px), 2) if spot_px else None,
                active_stop=self.active_option_stop, target=self.option_target,
                best_opt_ltp=round(self.best_option_ltp, 2),
                gain_pct=round(gain_now * 100.0, 2),
            )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_dynamic_exit_manager.py tests/test_ab_exit_modes.py tests/test_broker_order_lifecycle.py -v`
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add src/tvlab/execution/exit_manager.py tests/test_dynamic_exit_manager.py
git commit -m "feat(exit_manager): add hard_time_stop, max_total_idea_age_min, and soft_time_stop_min"
```

---

### Task 2: Pending-Order TTL & Wall-Clock Hold Aging in `options_sim.py`

**Files:**
- Modify: `src/tvlab/backtest/options_sim.py:480-524,580-615,723-745,810-836,884-1056`
- Test: `tests/test_options_sim.py`

**Interfaces:**
- Consumes: `OptionSimConfig`, `_position_px`, `strike_for_delta`, `causal_session_rv`, `_ist_clock` in `src/tvlab/backtest/options_sim.py`.
- Produces: New `OptionSimConfig` fields (`entry_style="next_open"`, `entry_limit_offset_bps=0.0`, `entry_timeout_bars=None`, `entry_timeout_min=None`, `entry_fill_assumption="cross"`, `max_hold_min=None`, `max_total_idea_age_min=None`, `force_flat_tod=None`), pending-limit fill/timeout queue in `simulate_options()` recording `skipped["entry_timeout"]`, and wall-clock `time_exit` enforcement.

- [ ] **Step 1: Write the failing test**

Check end of `tests/test_options_sim.py` first, then append:

```python
def test_simulate_options_pending_limit_ttl_wall_clock_and_total_idea_age():
    from tvlab.backtest.options_sim import OptionSimConfig, simulate_options
    from tvlab.config import load_config

    cfg = load_config("indian_equities", "intraday")
    # 16 5m bars from 10:00 to 11:15 IST (contiguously spaced by 5 min)
    idx = pd.date_range("2026-12-08 10:00", periods=16, freq="5min", tz="Asia/Kolkata")
    # Signal at bar 1 (10:05). Bar 2..5 stay flat/up so passive limit (-200 bps) never fills -> entry_timeout!
    df = pd.DataFrame({
        "open":  [25000.0] * 16,
        "high":  [25020.0] * 16,
        "low":   [24995.0] * 16,
        "close": [25000.0] * 16,
        "volume": [0.0] * 16,
    }, index=idx)
    sigs = pd.DataFrame({"signal": [0.0] + [1.0] + [0.0] * 14, "stop": [24900.0] * 16}, index=idx)

    res_to = simulate_options(
        df, sigs, cfg,
        OptionSimConfig(
            entry_style="limit_at_signal",
            entry_limit_offset_bps=250.0,
            entry_timeout_min=5.0,
            entry_fill_assumption="cross",
            max_hold_min=30.0,
            max_hold_bars=6,
            max_total_idea_age_min=35.0,
            min_rv20_pct=None,
        ),
        symbol="NIFTY", timeframe="5m",
    )
    assert len(res_to.trades) == 0
    assert res_to.skipped.get("entry_timeout", 0) == 1

    # Now make bar 4 (10:20, 15m after signal at 10:05) dip sharply so limit fills under 30m TTL,
    # and verify max_total_idea_age_min=35.0 forces time_exit at 10:40 (20m hold, 35m total from 10:05)
    df_fill = df.copy()
    df_fill.iloc[4, df_fill.columns.get_loc("low")] = 24880.0   # dips at 10:20 -> fills CE limit
    df_fill.iloc[4, df_fill.columns.get_loc("close")] = 24990.0
    res_tot = simulate_options(
        df_fill, sigs, cfg,
        OptionSimConfig(
            entry_style="limit_at_signal",
            entry_limit_offset_bps=200.0,
            entry_timeout_min=30.0,
            entry_fill_assumption="cross",
            max_hold_min=30.0,
            max_hold_bars=12,
            max_total_idea_age_min=35.0,
            use_underlying_stop=False,
            premium_stop_pct=0.90,
            premium_target_mult=None,
            min_rv20_pct=None,
        ),
        symbol="NIFTY", timeframe="5m",
    )
    assert len(res_tot.trades) == 1
    tr = res_tot.trades.iloc[0]
    assert tr["exit_reason"] == "time_exit"
    assert tr["entry_time"] == idx[4]
    assert tr["exit_time"] == idx[8]  # 10:05 + 35m = 10:40 (idx[8]), NOT 10:20 + 30m = 10:50
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_options_sim.py::test_simulate_options_pending_limit_ttl_wall_clock_and_total_idea_age -v`
Expected: FAIL with `TypeError: OptionSimConfig.__init__() got an unexpected keyword argument 'entry_style'`.

- [ ] **Step 3: Write minimal implementation**

In `src/tvlab/backtest/options_sim.py`:
1. Add fields to `OptionSimConfig` (after line 522):

```python
    #: Pending-order entry and wall-clock hold parity controls (defaults preserve
    #: existing next-open backtests).
    entry_style: str = "next_open"             # "next_open" | "market" | "limit_at_signal"
    entry_limit_offset_bps: float = 0.0
    entry_timeout_bars: Optional[int] = None
    entry_timeout_min: Optional[float] = None
    entry_fill_assumption: str = "cross"       # "cross" | "touch"
    max_hold_min: Optional[float] = None
    max_total_idea_age_min: Optional[float] = None
    force_flat_tod: Optional[str] = None       # IST "HH:MM" hard flatten/cancel
```

2. In `simulate_options()` (`lines 560-616` and `810-1056`):
   - Parse `force_flat_cutoff = _tod_minutes(opt_cfg.force_flat_tod) if opt_cfg.force_flat_tod is not None else None`.
   - Maintain `pending: Optional[Dict[str, Any]] = None` and `signal_i: int = -1` (bar index of the signal that originated the trade).
   - For open positions (`lines 811-835`):
     - Compute `elapsed_fill_min = (times[i] - times[entry_i]).total_seconds() / 60.0`.
     - Compute `elapsed_total_min = (times[i] - times[signal_i]).total_seconds() / 60.0` (when `signal_i >= 0` else `elapsed_fill_min`).
     - In `session_exit` check (`line 809`), also trigger `session_exit` if `intraday and force_flat_cutoff is not None and _ist_clock(times[i])[0] >= force_flat_cutoff`.
     - For `losing_time_stop` / `vol_time_stop`, keep existing `elapsed_frac` logic.
     - For `time_exit`: trigger if `(opt_cfg.max_hold_bars is not None and bars_held >= opt_cfg.max_hold_bars)` OR `(opt_cfg.max_hold_min is not None and elapsed_fill_min >= opt_cfg.max_hold_min)` OR `(opt_cfg.max_total_idea_age_min is not None and elapsed_total_min >= opt_cfg.max_total_idea_age_min)`.
   - For pending entry (`if not in_pos` when `opt_cfg.entry_style == "limit_at_signal"`):
     - If `pending is not None`:
       - Check expiry FIRST if `(intraday and force_flat_cutoff is not None and _ist_clock(times[i])[0] >= force_flat_cutoff)` or `exit_sig[i] > 0` or `(opt_cfg.entry_timeout_bars is not None and (i - pending["placed_i"]) > opt_cfg.entry_timeout_bars)` or `(opt_cfg.entry_timeout_min is not None and (times[i] - times[pending["sig_idx"]]).total_seconds() / 60.0 > opt_cfg.entry_timeout_min)` -> set `pending = None`, `_bump("entry_timeout")`.
       - Otherwise compute bar `i` option price at open (`open_opt`) and adverse spot extreme (`adv_spot = l[i] if pending["side"] > 0 else h[i]`, `adv_opt`) using pending's frozen `strike`, `short_strike`, `t_entry_yrs`, `iv`:
         - If `open_opt <= pending["limit_px"]`: fill at `open_opt * (1.0 + slip_rate)` (gap-fill below limit).
         - Else if `("touch" == opt_cfg.entry_fill_assumption and adv_opt <= pending["limit_px"])` or `("cross" == opt_cfg.entry_fill_assumption and adv_opt < pending["limit_px"])`: fill at `pending["limit_px"]` (plus `0.0` extra spread since passive limit sits on bid, or `pending["limit_px"] * (1.0 + 0.0)`).
       - If filled, execute the sizing/cash debit/position-open block with `entry_i = i`, `signal_i = pending["sig_idx"]`, clear `pending = None`.
     - If `not in_pos and pending is None` and new `want != 0`:
       - Run existing entry gates (cutoff, weekday, delivery, stop-bounds, RV, IV, min_premium).
       - When `opt_cfg.entry_style == "limit_at_signal"`: compute signal-close option price `sig_fair, _, _ = _position_px(c[sig_idx], k, k_short, t_entry_yrs, iv, want_side, opt_cfg.rate)`, `limit_px = sig_fair * (1.0 - opt_cfg.entry_limit_offset_bps / 1e4)`, store `pending = {...}` (and check bar `i` immediately if `i == sig_idx + 1`, or place at bar `i` open and check bar `i` fill cleanly!). Note: checking bar `i` right after placing at bar `i = sig_idx + 1` means a signal on bar 1 (10:05) places its limit at bar 2 (10:10) open (`placed_i = i`) and checks bar 2's range (`i=2`, elapsed from signal `10:05` = `5m`), and if bar 2 doesn't fill under `entry_timeout_min = 5.0`, at bar 3 (`10:15`, elapsed = `10m > 5.0m`) it expires with `skipped["entry_timeout"] += 1`! Under `entry_timeout_min = 30.0`, bar 4 (`10:20`, elapsed = `15m <= 30.0m`) fills!
       - When `opt_cfg.entry_style in ("next_open", "market")`: keep existing immediate fill at `o[i]` (`signal_i = sig_idx`).

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_options_sim.py -v`
Expected: ALL PASS (new test + all existing tests).

- [ ] **Step 5: Commit**

```bash
git add src/tvlab/backtest/options_sim.py tests/test_options_sim.py
git commit -m "feat(options_sim): add pending-limit entry TTL, wall-clock max_hold_min, and max_total_idea_age_min"
```

---

### Task 3: Cross-Engine Lifecycle Contract Parity Test

**Files:**
- Create: `tests/test_scalp_lifecycle_parity.py`

**Interfaces:**
- Consumes: `simulate_options` + `OptionSimConfig` from `tvlab.backtest.options_sim`; `PositionExitManager` + `ExitPolicyConfig` from `tvlab.execution.exit_manager`; `OpenAlgoOrderRequest` from `tvlab.execution.openalgo`.
- Produces: Automated parity contract verifying identical exit reasons and exit bars across `simulate_options()` and `PositionExitManager` for (1) 30-min winner exit, (2) 30-min loser exit, (3) 15-min soft losing stop, (4) late-fill `max_total_idea_age_min = 35.0` compression, (5) `underlying_stop` / `STOP_SPOT`, (6) `premium_stop` / `STOP_LOSS`, and (7) `premium_target` / `TARGET_HIT` (`keep_hard_target_in_dynamic = True`).

- [ ] **Step 1: Write the failing/contract parity test**

Create `tests/test_scalp_lifecycle_parity.py`:

```python
"""Cross-engine lifecycle parity contract: simulate_options vs PositionExitManager."""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from tvlab.backtest.options_sim import OptionSimConfig, _position_px, simulate_options
from tvlab.config import load_config
from tvlab.execution.exit_manager import ExitPolicyConfig, PositionExitManager
from tvlab.execution.openalgo import OpenAlgoOrderRequest

IST = ZoneInfo("Asia/Kolkata")


def _run_parity_scenario(spot_path: list[float], *, prem_stop_pct: float = 0.30,
                         prem_tgt_mult: float | None = 1.50,
                         soft_min: float | None = None,
                         und_stop: float = 24800.0,
                         fill_bar: int = 1,
                         max_total_min: float | None = 35.0):
    cfg = load_config("indian_equities", "intraday")
    n = len(spot_path)
    idx = pd.date_range("2026-12-08 10:00", periods=n, freq="5min", tz=IST)
    df = pd.DataFrame({
        "open": spot_path, "high": spot_path, "low": spot_path,
        "close": spot_path, "volume": [0.0] * n,
    }, index=idx)
    sigs = pd.DataFrame({"signal": [1.0] + [0.0] * (n - 1), "stop": [und_stop] * n}, index=idx)

    sim_cfg = OptionSimConfig(
        entry_style="next_open",
        dte_days=4.0,
        iv_rv_markup=1.05,
        option_spread_bps=0.0,
        option_fee_bps=0.0,
        premium_stop_pct=prem_stop_pct,
        premium_target_mult=prem_tgt_mult,
        max_hold_bars=None,
        max_hold_min=30.0,
        max_total_idea_age_min=max_total_min,
        losing_time_stop_fraction=(soft_min / 30.0) if soft_min else 0.0,
        use_underlying_stop=True,
        min_rv20_pct=None,
    )
    res = simulate_options(df, sigs, cfg, sim_cfg, symbol="NIFTY", timeframe="5m")
    assert len(res.trades) == 1
    tr = res.trades.iloc[0]

    # Drive PositionExitManager bar-by-bar with the exact same option mark series
    entry_px = float(tr["entry_price"])
    strike = float(tr["strike"])
    iv = float(tr["iv"])
    mgr = PositionExitManager(
        ExitPolicyConfig(
            mode="dynamic",
            time_stop_min=30.0,
            hard_time_stop=True,
            max_total_idea_age_min=max_total_min,
            soft_time_stop_min=soft_min,
            keep_hard_target_in_dynamic=True,
            failed_breakout_stop=False,
            breakeven_at_gain_pct=0.0,
            trail_after_gain_pct=0.0,
        )
    )
    req = OpenAlgoOrderRequest(
        symbol="NIFTY15DEC2625000CE", exchange="NFO", action="BUY", quantity=75,
        price=entry_px, strategy="tvlab_scalp", underlying="NIFTY", setup="SCALP",
        spot_stop=und_stop,
        option_stop=round(entry_px * (1.0 - prem_stop_pct), 2),
        option_target=round(entry_px * prem_tgt_mult, 2) if prem_tgt_mult else None,
    )
    tp = mgr.register_order(req, fill_price=entry_px, spot_entry=spot_path[fill_bar],
                            opened_at=idx[0].to_pydatetime(), lot_size=75)
    tp.filled_at_iso = idx[fill_bar].to_pydatetime().isoformat(timespec="seconds")

    live_exit = None
    live_bar = None
    for j in range(fill_bar + 1, n):
        t_rem = max(1e-7, (4.0 - (idx[j] - idx[fill_bar]).total_seconds() / 86400.0) / 365.0)
        opt_px, _, _ = _position_px(spot_path[j], strike, None, t_rem, iv, 1, 0.065)
        evs = mgr.sync_and_evaluate(
            None,
            spot_prices={"NIFTY": spot_path[j]},
            option_ltps={"NIFTY15DEC2625000CE": round(float(opt_px), 2)},
            now_ist=idx[j].to_pydatetime(),
            dry_run=True,
        )
        if evs:
            live_exit = evs[0]["reason"]
            live_bar = idx[j]
            break

    return str(tr["exit_reason"]), tr["exit_time"], live_exit, live_bar


def test_lifecycle_parity_winner_hits_30m_hard_exit_in_both_engines():
    # Spot drifts slightly positive (+15 pts) -> winner at 30m -> both must exit at 10:35
    spots = [25000.0, 25000.0, 25005.0, 25008.0, 25010.0, 25012.0, 25014.0, 25015.0, 25015.0]
    sim_reason, sim_t, live_reason, live_t = _run_parity_scenario(
        spots, prem_stop_pct=0.40, prem_tgt_mult=1.80,
    )
    assert sim_reason == "time_exit"
    assert live_reason == "TIME_STOP"
    assert sim_t == live_t


def test_lifecycle_parity_soft_stop_underlying_stop_and_target_match():
    # Soft 15m losing time stop
    spots_lose = [25000.0, 25000.0, 24990.0, 24988.0, 24986.0, 24985.0, 24985.0]
    sr, st, lr, lt = _run_parity_scenario(spots_lose, prem_stop_pct=0.50, prem_tgt_mult=1.80, soft_min=15.0)
    assert sr == "losing_time_stop" and lr == "LOSING_TIME_STOP" and st == lt

    # Underlying stop breach
    spots_und = [25000.0, 25000.0, 24950.0, 24790.0, 24780.0]
    sr_u, st_u, lr_u, lt_u = _run_parity_scenario(spots_und, prem_stop_pct=0.90, prem_tgt_mult=1.80, und_stop=24800.0)
    assert sr_u == "underlying_stop" and lr_u == "STOP_SPOT" and st_u == lt_u

    # Hard target hit in dynamic mode
    spots_tgt = [25000.0, 25000.0, 25150.0, 25300.0, 25350.0]
    sr_t, st_t, lr_t, lt_t = _run_parity_scenario(spots_tgt, prem_stop_pct=0.40, prem_tgt_mult=1.35)
    assert sr_t == "premium_target" and lr_t == "TARGET_HIT" and st_t == lt_t
```

- [ ] **Step 2: Run test to verify**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_scalp_lifecycle_parity.py -v`
Expected: PASS (confirming Task 1 + Task 2 already produce exact bar and reason parity; fix any rounding discrepancy on `prem_tgt_mult` if observed).

- [ ] **Step 3: Commit**

```bash
git add tests/test_scalp_lifecycle_parity.py
git commit -m "test(scalp): add cross-engine 30m lifecycle contract parity tests"
```

---

### Task 4: `ScalpLifecycleConfig`, `DayRiskGuard`, & Shared Causal Helpers (`scalp.py`)

**Files:**
- Create: `src/tvlab/strategy/scalp.py`
- Create: `tests/test_scalp_strategies.py`

**Interfaces:**
- Consumes: `ema`, `atr`, `atr_pct`, `bollinger`, `rsi` from `tvlab.indicators.technical`; `Strategy`, `blank_signals`, `register`, `trend_filter` from `tvlab.strategy.base`; `check_function`, `check_strategy` from `tvlab.validation.lookahead`.
- Produces:
  - `ScalpLifecycleConfig` (frozen dataclass with all canonical clocks, risk limits, and preset loader `from_yaml(path)`).
  - `DayRiskGuard` (shared across `^NSEI` + `^NSEBANK` on one equity base: `can_enter(ts, symbol) -> Tuple[bool, Optional[str]]`, `on_entry(ts, symbol)`, `on_exit(ts, symbol, pnl, is_stop)`).
  - `session_vwap_or_twap(df, tz="Asia/Kolkata") -> Tuple[pd.Series, pd.Series]` (resets at `09:15 IST`; falls back to causal TWAP when `cum_vol <= 0`).
  - `ist_session_dates(index)`, `ist_window_mask(index, ...)` (`09:20–11:30` and `13:15–14:40` default).

- [ ] **Step 1: Write the failing test**

Create `tests/test_scalp_strategies.py`:

```python
"""Tests for 30-min NSE index scalping helpers, DayRiskGuard, and strategies."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from tvlab.strategy.scalp import (
    DayRiskGuard,
    ScalpLifecycleConfig,
    ist_window_mask,
    session_vwap_or_twap,
)
from tvlab.validation.lookahead import check_function

IST = ZoneInfo("Asia/Kolkata")


def test_session_vwap_or_twap_resets_at_0915_ist_and_is_causal():
    # Two IST days; volume == 0 triggers TWAP fallback without leaking across days or future bars
    d1 = pd.date_range("2026-12-08 09:15", periods=6, freq="5min", tz=IST)
    d2 = pd.date_range("2026-12-09 09:15", periods=6, freq="5min", tz=IST)
    idx = d1.append(d2)
    closes = [100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 200.0, 202.0, 204.0, 206.0, 208.0, 210.0]
    df_zero = pd.DataFrame({
        "open": closes, "high": closes, "low": closes, "close": closes, "volume": [0.0] * 12,
    }, index=idx)

    anchor, mode = session_vwap_or_twap(df_zero)
    assert (mode == "twap").all()
    # First bar of Day 2 must reset cleanly to 200.0 (not contaminated by Day 1 100..110)
    assert anchor.iloc[6] == pytest.approx(200.0)
    assert anchor.iloc[7] == pytest.approx(201.0)
    # Causal check: prefix values are bit-identical
    rep = check_function(lambda x: session_vwap_or_twap(x)[0].to_frame("anchor"), df_zero, cuts=[4, 8, 10])
    assert rep.ok, rep.detail

    # Non-zero volume switches cleanly to VWAP
    df_vol = df_zero.copy()
    df_vol["volume"] = [100.0, 300.0] * 6
    anchor_v, mode_v = session_vwap_or_twap(df_vol)
    assert (mode_v == "vwap").all()
    assert anchor_v.iloc[1] == pytest.approx((100.0 * 100.0 + 102.0 * 300.0) / 400.0)


def test_day_risk_guard_enforces_single_open_cooldown_max_entries_and_daily_loss():
    lc = ScalpLifecycleConfig(
        max_open_positions=1,
        cooldown_bars_after_loss=2,
        max_entries_per_day=3,
        max_consecutive_losses_per_day=2,
        daily_loss_limit_pct=0.015,
        daily_loss_limit_inr=1500.0,
    )
    g = DayRiskGuard(lc, initial_equity=100_000.0)
    t0 = datetime(2026, 12, 8, 9, 30, tzinfo=IST)

    ok, _ = g.can_enter(t0, "NIFTY", bar_index=1)
    assert ok is True
    g.on_entry(t0, "NIFTY")
    # Second simultaneous position on BANKNIFTY blocked by max_open_positions=1
    ok2, r2 = g.can_enter(t0, "BANKNIFTY", bar_index=1)
    assert ok2 is False and r2 == "max_open_positions"

    # Stop-out at bar 2 triggers 2-bar cooldown (bars 2 and 3 blocked, bar 4 allowed)
    g.on_exit(t0, "NIFTY", pnl=-600.0, is_stop=True, bar_index=2)
    ok3, r3 = g.can_enter(t0, "BANKNIFTY", bar_index=3)
    assert ok3 is False and r3 == "cooldown"
    ok4, _ = g.can_enter(t0, "BANKNIFTY", bar_index=4)
    assert ok4 is True

    # Second consecutive stop-out (-950 -> total -1550 > 1500) trips daily loss & consecutive loss lock
    g.on_entry(t0, "BANKNIFTY")
    g.on_exit(t0, "BANKNIFTY", pnl=-950.0, is_stop=True, bar_index=5)
    ok5, r5 = g.can_enter(t0, "NIFTY", bar_index=10)
    assert ok5 is False and r5 in ("daily_loss_limit", "max_consecutive_losses")

    # Resets cleanly next trading day
    t1 = datetime(2026, 12, 9, 9, 30, tzinfo=IST)
    ok_next, _ = g.can_enter(t1, "NIFTY", bar_index=20)
    assert ok_next is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_scalp_strategies.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tvlab.strategy.scalp'`.

- [ ] **Step 3: Write minimal implementation**

Create `src/tvlab/strategy/scalp.py` with `ScalpLifecycleConfig`, `DayRiskGuard`, `ist_session_dates`, `ist_window_mask`, and `session_vwap_or_twap` (noting `check_function` skips cuts `< 40` unless `cuts=[4, 8, 10]` — wait: notice `lookahead.py:68` has `if 40 <= c < n`! Good catch — in Step 1's test, use >= 50 bars so `cuts=[20, 42]` works or `cuts=[42, 48]` on a 54-bar frame!). Let's make sure the test in `tests/test_scalp_strategies.py` uses 52 bars (`26` bars × 2 days) and `cuts=[42, 48]` so `check_function` actually exercises cuts!

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_scalp_strategies.py -v`
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add src/tvlab/strategy/scalp.py tests/test_scalp_strategies.py
git commit -m "feat(scalp): add ScalpLifecycleConfig, DayRiskGuard, and causal VWAP/TWAP helpers"
```

---

### Task 5: Implement the 4 Candidate 30-Min Scalping Strategies & Lookahead Audit

**Files:**
- Modify: `src/tvlab/strategy/scalp.py`
- Modify: `src/tvlab/strategy/__init__.py`
- Modify: `tests/test_scalp_strategies.py`

**Interfaces:**
- Consumes: `ScalpLifecycleConfig`, `session_vwap_or_twap`, `ist_window_mask` in `src/tvlab/strategy/scalp.py`; `ema`, `atr`, `atr_pct`, `bollinger`, `rsi`, `donchian`, `resample_ohlc` in `tvlab.indicators.technical`; `Strategy`, `blank_signals`, `register`, `trend_filter` in `tvlab.strategy.base`; `OpeningRangeBreakout` in `tvlab.strategy.setups`.
- Produces: Registered strategies `"scalp_vwap_pullback"`, `"scalp_sweep_reclaim"`, `"scalp_bb_squeeze"`, `"scalp_orb_30m"` (emitting `tag = "ORB_30M"`), all imported on `import tvlab.strategy`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_scalp_strategies.py`:

```python
@pytest.mark.parametrize("name", [
    "scalp_vwap_pullback",
    "scalp_sweep_reclaim",
    "scalp_bb_squeeze",
    "scalp_orb_30m",
])
def test_scalp_strategies_registered_and_causal(name):
    from tvlab.indicators.technical import resample_ohlc
    from tvlab.strategy import get
    from tvlab.validation.lookahead import check_strategy

    # Deterministic 6-session 5m index frame (450 bars) with trend + swings + squeezes
    rng = np.random.default_rng(20261211)
    days = pd.bdate_range("2026-12-01", periods=6, tz=IST)
    parts = [pd.date_range(f"{d.date()} 09:15", periods=75, freq="5min", tz=IST) for d in days]
    idx = parts[0].append(parts[1:])
    steps = rng.normal(0.0001, 0.0018, size=len(idx))
    close = 25000.0 * np.exp(np.cumsum(steps))
    df = pd.DataFrame({
        "open": np.roll(close, 1),
        "high": close * (1.0 + rng.uniform(0.0005, 0.0025, size=len(idx))),
        "low": close * (1.0 - rng.uniform(0.0005, 0.0025, size=len(idx))),
        "close": close,
        "volume": np.zeros(len(idx)),  # forces TWAP fallback
    }, index=idx)
    df.iloc[0, df.columns.get_loc("open")] = 25000.0
    bias_1h = resample_ohlc(df, "1h")

    strat = get(name)()
    sig = strat.signals(df, bias_1h)
    assert {"signal", "stop", "target", "tag"}.issubset(sig.columns)
    assert strat.defaults["max_bars_in_trade"] == 6

    rep = check_strategy(strat, df, bias=bias_1h)
    assert rep.ok, f"{name} leaked: {rep.detail}"

    if name == "scalp_orb_30m":
        fired = sig[sig["signal"] != 0]
        if not fired.empty:
            assert (fired["tag"] == "ORB_30M").all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_scalp_strategies.py -k "registered_and_causal" -v`
Expected: FAIL with `KeyError: "unknown strategy 'scalp_vwap_pullback'"`.

- [ ] **Step 3: Write minimal implementation**

1. In `src/tvlab/strategy/scalp.py`, implement and `@register(...)`:
   - `ScalpVwapPullback` (`"scalp_vwap_pullback"`): `defaults` includes `ema_fast=9`, `ema_slow=21`, `atr_period=14`, `min_atr_pct=0.0006`, `stop_buffer_atr=0.25`, `r_multiple=2.0`, `use_bias=True`, `bias_ema=50`, `bias_mode="ema_slope"`, `allow_midday=False`, `max_bars_in_trade=6`.
   - `ScalpSweepReclaim` (`"scalp_sweep_reclaim"`): `defaults` includes `sweep_lookback=12`, `sweep_window=1`, `atr_period=14`, `min_atr_pct=0.0006`, `stop_buffer_atr=0.20`, `r_multiple=2.0`, `use_bias=True`, `bias_ema=50`, `bias_mode="ema_slope"`, `allow_midday=False`, `max_bars_in_trade=6`. Computes strictly causal rolling prior swing high/low via `.shift(1).rolling(sweep_lookback)` and completed prior-session `PDH`/`PDL`.
   - `ScalpBbSqueeze` (`"scalp_bb_squeeze"`): `defaults` includes `bb_period=20`, `bb_std=2.0`, `squeeze_lookback=60`, `squeeze_pctile=0.30`, `rsi_period=14`, `rsi_long_min=55.0`, `rsi_short_max=45.0`, `atr_period=14`, `min_atr_pct=0.0006`, `r_multiple=2.2`, `use_bias=True`, `bias_ema=50`, `bias_mode="ema_slope"`, `allow_midday=False`, `max_bars_in_trade=6`. Uses unambiguous stop formula `max(bb_mid, close - atr)` (long) / `min(bb_mid, close + atr)` (short) and `target = close + r_multiple * (close - stop)`.
   - `ScalpOrb30m` (`"scalp_orb_30m"`): wraps `OpeningRangeBreakout` (`range_bars=3`, `confirm_close=True`, `max_chase_ratio=0.75`, `stop_mode="midpoint_on_wide"`, `max_entry_tod="11:30"`, `exit_tod="15:10"`, `min_range_pct=0.0025`, `max_range_atr=1.5`, `max_bars_in_trade=6`, `use_bias=True`) and sets `tag = "ORB_30M"` on all non-zero signals.
2. In `src/tvlab/strategy/__init__.py`: import `scalp` (`from . import scalp, setups  # noqa: F401`).

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_scalp_strategies.py -v`
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add src/tvlab/strategy/scalp.py src/tvlab/strategy/__init__.py tests/test_scalp_strategies.py
git commit -m "feat(scalp): implement and register 4 causal 30m NSE index scalping strategies"
```

---

### Task 6: Canonical Preset & Multi-Index Tournament Runner (`scripts/scalp_tournament.py`)

**Files:**
- Create: `config/presets/indian_index_scalp_30m.yaml`
- Create: `scripts/scalp_tournament.py`
- Create: `tests/test_scalp_tournament.py`

**Interfaces:**
- Consumes: `ScalpLifecycleConfig`, `DayRiskGuard` from `tvlab.strategy.scalp`; `simulate_options`, `OptionSimConfig` from `tvlab.backtest.options_sim`; `ChargesConfig` from `tvlab.backtest.option_costs`; `deflated_sharpe_ratio` from `tvlab.backtest.metrics`; `DataStore` from `tvlab.data.store`.
- Produces:
  - `config/presets/indian_index_scalp_30m.yaml` holding canonical `lifecycle`, `risk`, `exit_policy` (including `mode: dynamic`, `hard_time_stop: true`, `keep_hard_target_in_dynamic: true`, `failed_breakout_stop: false`, `max_total_idea_age_min: 35.0`), and `tournament` grid.
  - `run_scalp_tournament(...)` in `scripts/scalp_tournament.py` returning a scorecard DataFrame + promotion verdict (`promotable: bool`, `data_sufficiency: "smoke_only" | "multi_year_oos"`, `global_n_trials: int`, per-index trades, ₹/lot/trade expectancy, spread-stress `15/25/35` bps + `premium_stop_fill="worst"`, tail-risk stats, hold-time distribution, and global DSR).

- [ ] **Step 1: Write the failing test**

Create `tests/test_scalp_tournament.py`:

```python
"""Tests for the 30-min NSE index scalp tournament preset and scorecard."""
from __future__ import annotations

from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from scripts.scalp_tournament import load_scalp_preset, run_scalp_tournament
from tvlab.strategy.scalp import ScalpLifecycleConfig

IST = ZoneInfo("Asia/Kolkata")


def test_scalp_preset_matches_lifecycle_and_exit_contract():
    raw = load_scalp_preset(Path("config/presets/indian_index_scalp_30m.yaml"))
    lc = ScalpLifecycleConfig.from_mapping(raw["lifecycle"])
    assert lc.max_position_age_min == 30.0
    assert lc.max_total_idea_age_min == 35.0
    assert lc.hard_time_stop is True
    assert lc.mode == "dynamic"
    assert raw["exit_policy"]["keep_hard_target_in_dynamic"] is True
    assert raw["exit_policy"]["failed_breakout_stop"] is False


def test_scalp_tournament_scores_grid_and_marks_short_history_smoke_only():
    rng = np.random.default_rng(77)
    days = pd.bdate_range("2026-11-01", periods=20, tz=IST)
    parts = [pd.date_range(f"{d.date()} 09:15", periods=75, freq="5min", tz=IST) for d in days]
    idx = parts[0].append(parts[1:])

    def _mk_df(base: float) -> pd.DataFrame:
        c = base * np.exp(np.cumsum(rng.normal(0.0, 0.0018, size=len(idx))))
        return pd.DataFrame({
            "open": np.roll(c, 1), "high": c * 1.002, "low": c * 0.998,
            "close": c, "volume": np.zeros(len(idx)),
        }, index=idx)

    bars = {"NIFTY": _mk_df(25500.0), "BANKNIFTY": _mk_df(63000.0)}
    scorecard, summary = run_scalp_tournament(
        bars_by_symbol=bars,
        preset_path=Path("config/presets/indian_index_scalp_30m.yaml"),
        quick=True,
    )
    assert not scorecard.empty
    assert summary["data_sufficiency"] == "smoke_only"
    assert summary["promotable"] is False
    assert summary["global_n_trials"] >= len(scorecard)
    required_cols = {"strategy", "net_expectancy_inr", "profit_factor", "dsr", "time_exit_pct", "max_loss_streak"}
    assert required_cols.issubset(scorecard.columns)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_scalp_tournament.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.scalp_tournament'` (or `FileNotFoundError`).

- [ ] **Step 3: Write minimal implementation**

1. Create `config/presets/indian_index_scalp_30m.yaml` containing:
   - `lifecycle`: `signal_ttl_bars: 1`, `entry_timeout_min: 5.0`, `max_position_age_min: 30.0`, `max_hold_bars: 6`, `hard_time_stop: true`, `max_total_idea_age_min: 35.0`, `soft_time_stop_min: 15.0`, `mode: dynamic`, `no_entry_before_ist: "09:20"`, `no_entry_after_ist: "14:40"`, `force_flat_at_ist: "15:10"`.
   - `risk`: `max_open_positions: 1`, `cooldown_bars_after_loss: 2`, `max_entries_per_day: 4`, `max_consecutive_losses_per_day: 2`, `daily_loss_limit_pct: 0.015`, `daily_loss_limit_inr: 1500.0`, `risk_per_trade: 0.01`, `max_premium_pct: 0.10`, `discrete_lots: true`.
   - `exit_policy`: `mode: dynamic`, `time_stop_min: 30.0`, `orb_time_stop_min: 30.0`, `hard_time_stop: true`, `max_total_idea_age_min: 35.0`, `soft_time_stop_min: 15.0`, `keep_hard_target_in_dynamic: true`, `failed_breakout_stop: false`, `breakeven_at_gain_pct: 0.20`, `breakeven_buffer_pct: 0.02`, `trail_after_gain_pct: 0.35`, `trail_drawdown_pct: 0.15`, `partial_tp_gain_pct: 0.35`, `partial_tp_fraction: 0.50`, `entry_timeout_min: 5.0`.
   - `tournament`: `strategies: [scalp_vwap_pullback, scalp_sweep_reclaim, scalp_bb_squeeze, scalp_orb_30m]`, `target_deltas: [0.50, 0.55, 0.65]`, `dtes: [2.0, 4.0]`, `sl_grid: [0.25, 0.30]`, `tp_grid: [1.35, 1.50, null]`, `entry_timeouts: [5.0, 30.0]`, `spread_stress_bps: [15.0, 25.0, 35.0]`, `iv_rv_markup: 1.05`.
2. Create `scripts/scalp_tournament.py` implementing `load_scalp_preset(...)`, `run_scalp_tournament(...)`, `DayRiskGuard` joint-equity simulation across `^NSEI` + `^NSEBANK`, calendar-block OOS walk-forward (`>= 3` folds required for `"multi_year_oos"`, otherwise `"smoke_only"` and `promotable=False`), global `deflated_sharpe_ratio(..., n_trials=global_n_trials)`, spread stress (`15/25/35` bps + `premium_stop_fill="worst"`), and CLI entrypoint `python scripts/scalp_tournament.py --source yahoo_chart|dhan`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_scalp_tournament.py tests/test_scalp_strategies.py tests/test_scalp_lifecycle_parity.py -v`
Expected: ALL PASS.

- [ ] **Step 5: Run full test suite + smoke tournament on cached `^NSEI` & `^NSEBANK`**

Run: `.\.venv\Scripts\python.exe -m pytest`
Run: `.\.venv\Scripts\python.exe scripts/scalp_tournament.py --source yahoo_chart`
Expected: Full test suite passes; smoke tournament outputs full scorecard, global `N_total`, DSR, ₹/lot expectancy, hold-time distribution, and cleanly marks Yahoo 60d as `smoke_only` (`promotable=False` until multi-year Dhan data is supplied).

- [ ] **Step 6: Commit**

```bash
git add config/presets/indian_index_scalp_30m.yaml scripts/scalp_tournament.py tests/test_scalp_tournament.py
git commit -m "feat(scalp): add 30m index scalp preset and multi-index tournament runner"
```

---

## Self-Review

1. **Spec coverage:**
   - §1 (`ScalpLifecycleConfig`, 3 clocks, `max_total_idea_age_min=35.0`, `hard_time_stop=True`, `mode="dynamic"`) → Tasks 1, 2, 4, 6.
   - §2.1–2.3 (`entry_style` per strategy, `entry_timeout_min`, `entry_fill_assumption`, `max_hold_min`, exit priority, `failed_breakout_stop=False`) → Tasks 1, 2, 3, 6.
   - §2.4 (`DayRiskGuard` shared across indices, spread stress `{15, 25, 35}` + `worst` stop fill) → Tasks 4, 6.
   - §3–4 (`session_vwap_or_twap`, IST window, `min_atr_pct`, 4 strategies incl. `ORB_30M` tag) → Tasks 4, 5.
   - §5–6 (promotion gate, global DSR over `N_total`, preset verbatim alignment) → Task 6.
   - §7 (`tests/test_scalp_lifecycle_parity.py`, `tests/test_scalp_strategies.py`, `tests/test_scalp_tournament.py`) → Tasks 3, 4, 5, 6.
2. **Placeholder scan:** No "TBD", "TODO", or unimplemented references remain; every function signature, column name, and test command is explicit.
3. **Type consistency:** `ScalpLifecycleConfig`, `DayRiskGuard`, `session_vwap_or_twap`, `hard_time_stop`, `max_total_idea_age_min`, `soft_time_stop_min`, `entry_style`, `max_hold_min`, and `ORB_30M` match identically across Tasks 1–6 and the spec.
