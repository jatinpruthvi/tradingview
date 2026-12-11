"""Multi-index 30-minute NSE option scalping tournament runner.

Benchmarks ``scalp_vwap_pullback``, ``scalp_sweep_reclaim``, ``scalp_bb_squeeze``,
and ``scalp_orb_30m`` across ``NIFTY`` and ``BANKNIFTY`` under statutory rupee
charges, spread stress (15/25/35 bps + worst-case stop fills), shared
``DayRiskGuard``, calendar-block walk-forward folds, and global DSR.

Usage:
    python scripts/scalp_tournament.py --source yahoo_chart
    python scripts/scalp_tournament.py --source dhan
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tvlab.backtest.metrics import deflated_sharpe_ratio  # noqa: E402
from tvlab.backtest.option_costs import ChargesConfig  # noqa: E402
from tvlab.backtest.options_sim import OptionSimConfig, simulate_options  # noqa: E402
from tvlab.config import load_config  # noqa: E402
from tvlab.data.store import DataStore  # noqa: E402
from tvlab.indicators.technical import resample_ohlc  # noqa: E402
from tvlab.strategy import get  # noqa: E402
from tvlab.strategy.scalp import DayRiskGuard, ScalpLifecycleConfig  # noqa: E402

DEFAULT_PRESET = ROOT / "config" / "presets" / "indian_index_scalp_30m.yaml"


def load_scalp_preset(path: Path = DEFAULT_PRESET) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def _apply_joint_day_risk_guard(
    trades_by_sym: Mapping[str, pd.DataFrame],
    lifecycle: ScalpLifecycleConfig,
    initial_equity: float,
) -> pd.DataFrame:
    """Filter chronological trades across both indices through one shared DayRiskGuard."""
    frames: List[pd.DataFrame] = []
    for sym, tdf in trades_by_sym.items():
        if tdf is None or tdf.empty:
            continue
        cp = tdf.copy()
        cp["_sym"] = sym
        frames.append(cp)
    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True).sort_values("entry_time").reset_index(drop=True)
    guard = DayRiskGuard(lifecycle, initial_equity=initial_equity)
    kept: List[Dict[str, Any]] = []
    open_until: Optional[pd.Timestamp] = None

    for idx_row, row in combined.iterrows():
        t_in = pd.Timestamp(row["entry_time"])
        t_out = pd.Timestamp(row["exit_time"])
        sym = str(row["_sym"])
        if open_until is not None and t_in >= open_until:
            open_until = None
            guard._open_symbols.clear()
        ok, _ = guard.can_enter(t_in, sym, bar_index=idx_row)
        if not ok:
            continue
        guard.on_entry(t_in, sym)
        open_until = t_out
        is_stop = "stop" in str(row.get("exit_reason") or "").lower()
        guard.on_exit(t_out, sym, pnl=float(row["pnl"]), is_stop=is_stop, bar_index=idx_row)
        kept.append(row.to_dict())

    return pd.DataFrame(kept)


def _max_loss_streak(pnls: np.ndarray) -> int:
    best = cur = 0
    for p in pnls:
        if p < 0:
            cur += 1
            best = max(best, cur)
        elif p > 0:
            cur = 0
    return int(best)


def _worst_k_sum(pnls: np.ndarray, k: int = 5) -> float:
    if len(pnls) == 0:
        return 0.0
    if len(pnls) <= k:
        return float(np.min([0.0, float(np.sum(pnls))]))
    cs = np.cumsum(np.insert(pnls, 0, 0.0))
    return float(np.min(cs[k:] - cs[:-k]))


def _calendar_oos_folds(trades: pd.DataFrame, *, train_days: int = 45, test_days: int = 15) -> int:
    from datetime import timedelta

    if trades.empty:
        return 0
    ts = pd.to_datetime(trades["entry_time"]).dt.tz_convert("Asia/Kolkata").dt.date
    days = sorted(ts.unique())
    if len(days) < 2:
        return 0
    span_days = (days[-1] - days[0]).days + 1
    if span_days < train_days + test_days:
        return 0
    folds = 0
    cur_start = days[0]
    while True:
        test_lo = cur_start + timedelta(days=train_days)
        test_hi = test_lo + timedelta(days=test_days)
        in_fold = trades[(ts >= test_lo) & (ts < test_hi)]
        if len(in_fold) >= 10:
            folds += 1
        cur_start = cur_start + timedelta(days=test_days)
        if test_hi > days[-1]:
            break
    return folds


def _score_trades(
    trades: pd.DataFrame,
    *,
    lot_sizes: Mapping[str, int],
    initial_equity: float,
    n_trials: int,
) -> Dict[str, Any]:
    if trades.empty:
        return {
            "n_trades": 0,
            "n_nifty": 0,
            "n_banknifty": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "net_pnl_inr": 0.0,
            "net_expectancy_inr": 0.0,
            "expectancy_pct_of_prem": 0.0,
            "sharpe_trade": 0.0,
            "dsr": 0.0,
            "median_hold_min": 0.0,
            "time_exit_pct": 0.0,
            "max_loss_streak": 0,
            "worst_5_trade_dd_inr": 0.0,
            "p95_loss_inr": 0.0,
        }

    pnls = trades["pnl"].to_numpy(dtype="float64")
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    gross_win = float(np.sum(wins))
    gross_loss = float(np.abs(np.sum(losses)))
    pf = gross_win / gross_loss if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

    units = trades["units"].to_numpy(dtype="float64")
    lots = np.array([
        max(1.0, u / max(1, int(lot_sizes.get(str(sym), 1))))
        for u, sym in zip(units, trades["_sym"])
    ])
    exp_per_lot = float(np.mean(pnls / lots))
    notionals = np.maximum(trades["notional"].to_numpy(dtype="float64"), 1e-9)
    exp_pct_prem = float(np.mean(pnls / notionals) * 100.0)

    ret_eq = pnls / max(initial_equity, 1.0)
    mu = float(np.mean(ret_eq))
    sd = float(np.std(ret_eq, ddof=1)) if len(ret_eq) > 1 else 0.0
    sr_ann = (mu / sd) * np.sqrt(max(len(ret_eq), 1)) if sd > 0 else 0.0
    dsr_res = deflated_sharpe_ratio(sr_ann, n_trials=max(1, n_trials), n_obs=len(ret_eq), periods_per_year=max(len(ret_eq), 1))

    hold_min = (
        pd.to_datetime(trades["exit_time"]) - pd.to_datetime(trades["entry_time"])
    ).dt.total_seconds() / 60.0
    t_exit_pct = float((trades["exit_reason"] == "time_exit").mean() * 100.0)
    p95_loss = float(np.percentile(losses, 5)) if len(losses) else 0.0

    return {
        "n_trades": int(len(trades)),
        "n_nifty": int((trades["_sym"] == "NIFTY").sum()),
        "n_banknifty": int((trades["_sym"] == "BANKNIFTY").sum()),
        "win_rate": round(float((pnls > 0).mean() * 100.0), 2),
        "profit_factor": round(float(pf), 3),
        "net_pnl_inr": round(float(np.sum(pnls)), 2),
        "net_expectancy_inr": round(exp_per_lot, 2),
        "expectancy_pct_of_prem": round(exp_pct_prem, 3),
        "sharpe_trade": round(float(sr_ann), 3),
        "dsr": round(float(dsr_res["dsr"]) if np.isfinite(dsr_res["dsr"]) else 0.0, 3),
        "median_hold_min": round(float(hold_min.median()), 1),
        "time_exit_pct": round(t_exit_pct, 1),
        "max_loss_streak": _max_loss_streak(pnls),
        "worst_5_trade_dd_inr": round(_worst_k_sum(pnls, 5), 2),
        "p95_loss_inr": round(p95_loss, 2),
    }


def run_scalp_tournament(
    *,
    bars_by_symbol: Optional[Mapping[str, pd.DataFrame]] = None,
    source: str = "yahoo_chart",
    preset_path: Path = DEFAULT_PRESET,
    quick: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run all 4 scalp strategies across NIFTY & BANKNIFTY and return scorecard + verdict."""
    raw = load_scalp_preset(preset_path)
    lc = ScalpLifecycleConfig.from_yaml(preset_path)
    risk = raw["risk"]
    ep = raw["exit_policy"]
    t_cfg = raw["tournament"]

    cfg_base = load_config("indian_equities", "intraday")
    cfg = cfg_base.merge({
        "backtest": {"initial_capital": float(risk["initial_capital"])},
        "risk": {
            "risk_per_trade": float(risk["risk_per_trade"]),
            "max_open_positions": int(risk["max_open_positions"]),
        },
    })

    if bars_by_symbol is None:
        st = DataStore(cfg)
        bars: Dict[str, pd.DataFrame] = {}
        for label, yf_sym in t_cfg["symbols"].items():
            df = st.ohlcv(yf_sym, t_cfg["timeframe"], use_cache=True, source=source)
            if df is not None and not df.empty:
                bars[label] = df
    else:
        bars = dict(bars_by_symbol)

    bias_frames = {sym: resample_ohlc(df, t_cfg["bias_timeframe"]) for sym, df in bars.items()}
    lot_sizes = dict(risk.get("lot_sizes") or {"NIFTY": 75, "BANKNIFTY": 30})
    strategies: Sequence[str] = t_cfg["strategies"]
    deltas = [0.55] if quick else list(t_cfg["target_deltas"])
    dtes = [4.0] if quick else list(t_cfg["dtes"])
    sl_grid = [0.25] if quick else list(t_cfg["sl_grid"])
    tp_grid = [1.35] if quick else list(t_cfg["tp_grid"])
    entry_timeouts = [float(lc.entry_timeout_min)] if quick else list(t_cfg["entry_timeouts"])
    base_spread = float(t_cfg["spread_stress_bps"][0])

    # Exact global trial count across full selection grid
    n_global_trials = 0
    for s_name in strategies:
        e_style = t_cfg["entry_styles"].get(s_name, "market")
        n_to = len(entry_timeouts) if e_style == "limit_at_signal" else 1
        n_global_trials += n_to * len(deltas) * len(dtes) * len(sl_grid) * len(tp_grid) * max(1, len(bars))

    # Precompute signals once per (strategy, symbol)
    sig_cache: Dict[Tuple[str, str], pd.DataFrame] = {}
    for s_name in strategies:
        strat = get(s_name)()
        for sym, df in bars.items():
            sig_cache[(s_name, sym)] = strat.signals(df, bias_frames.get(sym))

    rows: List[Dict[str, Any]] = []
    charges = ChargesConfig()

    for s_name in strategies:
        e_style = t_cfg["entry_styles"].get(s_name, "market")
        timeouts = entry_timeouts if e_style == "limit_at_signal" else [0.0]
        for to_min in timeouts:
            for delta in deltas:
                for dte in dtes:
                    for sl_pct in sl_grid:
                        for tp_mult in tp_grid:
                            t_by_sym: Dict[str, pd.DataFrame] = {}
                            for sym, df in bars.items():
                                ocfg = OptionSimConfig(
                                    name=f"{s_name}_d{int(delta*100)}",
                                    target_delta=float(delta),
                                    dte_days=float(dte),
                                    iv_rv_markup=float(t_cfg["iv_rv_markup"]),
                                    premium_stop_pct=float(sl_pct),
                                    premium_target_mult=None if tp_mult is None else float(tp_mult),
                                    max_hold_bars=int(lc.max_hold_bars),
                                    max_hold_min=float(lc.max_position_age_min),
                                    max_total_idea_age_min=float(lc.max_total_idea_age_min),
                                    losing_time_stop_fraction=(
                                        float(lc.soft_time_stop_min) / float(lc.max_position_age_min)
                                        if lc.soft_time_stop_min else 0.0
                                    ),
                                    force_flat_tod=str(lc.force_flat_at_ist),
                                    max_entry_tod=str(lc.no_entry_after_ist),
                                    option_spread_bps=base_spread,
                                    lot_size=int(lot_sizes.get(sym, 1)),
                                    discrete_lots=bool(risk.get("discrete_lots", True)),
                                    use_rupee_costs=bool(t_cfg.get("use_rupee_costs", True)),
                                    charges=charges,
                                    max_premium_pct=float(risk["max_premium_pct"]),
                                    entry_style=e_style,
                                    entry_limit_offset_bps=float(t_cfg.get("entry_limit_offset_bps", 0.0)),
                                    entry_timeout_min=float(to_min) if e_style == "limit_at_signal" else None,
                                    entry_fill_assumption=str(t_cfg.get("entry_fill_assumption", "cross")),
                                    breakeven_at_gain_pct=float(ep["breakeven_at_gain_pct"]),
                                    breakeven_buffer_pct=float(ep["breakeven_buffer_pct"]),
                                    trail_after_gain_pct=float(ep["trail_after_gain_pct"]),
                                    trail_drawdown_pct=float(ep["trail_drawdown_pct"]),
                                    partial_tp_gain_pct=float(ep["partial_tp_gain_pct"]),
                                    partial_tp_fraction=float(ep["partial_tp_fraction"]),
                                )
                                res = simulate_options(df, sig_cache[(s_name, sym)], cfg, ocfg, symbol=sym, timeframe=t_cfg["timeframe"])
                                t_by_sym[sym] = res.trades

                            joint = _apply_joint_day_risk_guard(t_by_sym, lc, float(risk["initial_capital"]))
                            metrics = _score_trades(
                                joint,
                                lot_sizes=lot_sizes,
                                initial_equity=float(risk["initial_capital"]),
                                n_trials=n_global_trials,
                            )
                            folds = _calendar_oos_folds(joint)
                            rows.append({
                                "strategy": s_name,
                                "entry_style": e_style,
                                "entry_timeout_min": to_min,
                                "delta": delta,
                                "dte": dte,
                                "sl_pct": sl_pct,
                                "tp_mult": tp_mult,
                                "oos_folds": folds,
                                **metrics,
                            })

    scorecard = pd.DataFrame(rows).sort_values(
        ["profit_factor", "net_expectancy_inr", "dsr"], ascending=[False, False, False],
    ).reset_index(drop=True)

    # Check data sufficiency across actual index histories
    total_span_days = max(
        ((pd.to_datetime(df.index.max()) - pd.to_datetime(df.index.min())).days + 1)
        for df in bars.values()
    ) if bars else 0
    sufficient_history = total_span_days >= 180 and (scorecard["oos_folds"].max() >= 3 if not scorecard.empty else False)
    data_sufficiency = "multi_year_oos" if sufficient_history else "smoke_only"

    # Spread-stress check (35 bps + worst stop fill) on top candidate if data is sufficient
    promotable = False
    best_stress: Dict[str, Any] = {}
    if not scorecard.empty:
        top = scorecard.iloc[0]
        # Run 35 bps + worst stop fill stress on top row regardless of sufficiency for full visibility
        stress_sym: Dict[str, pd.DataFrame] = {}
        s_name = str(top["strategy"])
        e_style = str(top["entry_style"])
        for sym, df in bars.items():
            ocfg_s = OptionSimConfig(
                name=f"{s_name}_stress35",
                target_delta=float(top["delta"]),
                dte_days=float(top["dte"]),
                iv_rv_markup=float(t_cfg["iv_rv_markup"]),
                premium_stop_pct=float(top["sl_pct"]),
                premium_target_mult=None if pd.isna(top["tp_mult"]) else float(top["tp_mult"]),
                max_hold_bars=int(lc.max_hold_bars),
                max_hold_min=float(lc.max_position_age_min),
                max_total_idea_age_min=float(lc.max_total_idea_age_min),
                losing_time_stop_fraction=(float(lc.soft_time_stop_min) / float(lc.max_position_age_min)) if lc.soft_time_stop_min else 0.0,
                force_flat_tod=str(lc.force_flat_at_ist),
                max_entry_tod=str(lc.no_entry_after_ist),
                option_spread_bps=float(t_cfg["spread_stress_bps"][-1]),
                premium_stop_fill="worst",
                lot_size=int(lot_sizes.get(sym, 1)),
                discrete_lots=bool(risk.get("discrete_lots", True)),
                use_rupee_costs=bool(t_cfg.get("use_rupee_costs", True)),
                charges=charges,
                max_premium_pct=float(risk["max_premium_pct"]),
                entry_style=e_style,
                entry_limit_offset_bps=float(t_cfg.get("entry_limit_offset_bps", 0.0)),
                entry_timeout_min=float(top["entry_timeout_min"]) if e_style == "limit_at_signal" else None,
                entry_fill_assumption=str(t_cfg.get("entry_fill_assumption", "cross")),
                breakeven_at_gain_pct=float(ep["breakeven_at_gain_pct"]),
                breakeven_buffer_pct=float(ep["breakeven_buffer_pct"]),
                trail_after_gain_pct=float(ep["trail_after_gain_pct"]),
                trail_drawdown_pct=float(ep["trail_drawdown_pct"]),
                partial_tp_gain_pct=float(ep["partial_tp_gain_pct"]),
                partial_tp_fraction=float(ep["partial_tp_fraction"]),
            )
            stress_sym[sym] = simulate_options(df, sig_cache[(s_name, sym)], cfg, ocfg_s, symbol=sym, timeframe=t_cfg["timeframe"]).trades
        stress_joint = _apply_joint_day_risk_guard(stress_sym, lc, float(risk["initial_capital"]))
        best_stress = _score_trades(stress_joint, lot_sizes=lot_sizes, initial_equity=float(risk["initial_capital"]), n_trials=n_global_trials)

        promotable = bool(
            sufficient_history
            and top["n_nifty"] >= 30
            and top["n_banknifty"] >= 30
            and top["profit_factor"] >= 1.25
            and top["net_expectancy_inr"] >= 50.0
            and top["expectancy_pct_of_prem"] >= 1.5
            and top["dsr"] >= 0.50
            and top["max_loss_streak"] <= 5
            and top["time_exit_pct"] <= 40.0
            and 5.0 <= top["median_hold_min"] <= 25.0
            and best_stress.get("profit_factor", 0.0) >= 1.15
            and best_stress.get("net_expectancy_inr", 0.0) > 0.0
        )

    summary = {
        "data_sufficiency": data_sufficiency,
        "span_days": int(total_span_days),
        "global_n_trials": int(n_global_trials),
        "promotable": promotable,
        "top_stress_35bps_worst": best_stress,
    }
    return scorecard, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 30-minute NSE index options scalp tournament")
    parser.add_argument("--source", default="yahoo_chart", choices=["yahoo_chart", "dhan", "csv"])
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    scorecard, summary = run_scalp_tournament(source=args.source, preset_path=args.preset, quick=args.quick)
    print(f"Summary: {summary}")
    if not scorecard.empty:
        cols = [
            "strategy", "entry_style", "entry_timeout_min", "delta", "dte", "sl_pct", "tp_mult",
            "n_trades", "n_nifty", "n_banknifty", "win_rate", "profit_factor",
            "net_expectancy_inr", "expectancy_pct_of_prem", "dsr", "median_hold_min", "time_exit_pct", "max_loss_streak",
        ]
        print(scorecard[cols].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
