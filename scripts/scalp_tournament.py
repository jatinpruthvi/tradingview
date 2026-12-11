"""Multi-index & multi-stock 30-minute NSE option scalping tournament runner.

Benchmarks scalp strategies across ``NIFTY``/``BANKNIFTY`` (``--profile index``)
or the liquid NSE F&O stock basket (``--profile stocks``) under statutory rupee
charges, spread stress + worst-case stop fills, wall-clock ``DayRiskGuard``
(with portfolio sector caps), calendar-block OOS folds, date-block bootstrap,
and non-inflated cross-sectional DSR.

Usage:
    python scripts/scalp_tournament.py --profile index --source yahoo_chart
    python scripts/scalp_tournament.py --profile stocks --source nse
    python scripts/scalp_tournament.py --profile stocks --source dhan
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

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
from tvlab.screener.options_scan import INDEX_YF_MAP, select_active_fo_symbols  # noqa: E402
from tvlab.strategy import get  # noqa: E402
from tvlab.strategy.scalp import DayRiskGuard, ScalpLifecycleConfig  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_PRESET = ROOT / "config" / "presets" / "indian_index_scalp_30m.yaml"
PRESET_BY_PROFILE: Dict[str, Path] = {
    "index": DEFAULT_PRESET,
    "stocks": ROOT / "config" / "presets" / "indian_stocks_scalp_30m.yaml",
}


def load_scalp_preset(path: Path = DEFAULT_PRESET) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def _apply_joint_day_risk_guard(
    trades_by_sym: Mapping[str, pd.DataFrame],
    lifecycle: ScalpLifecycleConfig,
    initial_equity: float,
    sector_map: Optional[Mapping[str, str]] = None,
) -> pd.DataFrame:
    """Filter chronological trades across multiple underlyings via one DayRiskGuard."""
    frames: List[pd.DataFrame] = []
    for sym, tdf in trades_by_sym.items():
        if tdf is None or tdf.empty:
            continue
        cp = tdf.copy()
        cp["_sym"] = str(sym).upper()
        frames.append(cp)
    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True).sort_values("entry_time").reset_index(drop=True)
    guard = DayRiskGuard(lifecycle, initial_equity=initial_equity)
    sec_lookup = {str(k).upper(): str(v).upper() for k, v in (sector_map or {}).items()}
    kept: List[Dict[str, Any]] = []
    open_positions: List[Tuple[pd.Timestamp, str, float, bool]] = []
    use_bar_cd = float(getattr(lifecycle, "cooldown_min_after_loss", 0.0) or 0.0) <= 0.0

    for idx_row, row in combined.iterrows():
        t_in = pd.Timestamp(row["entry_time"])
        t_out = pd.Timestamp(row["exit_time"])
        sym = str(row["_sym"])
        sec = sec_lookup.get(sym)

        # Release any positions that exited at or before this entry timestamp
        open_positions.sort(key=lambda item: item[0])
        while open_positions and open_positions[0][0] <= t_in:
            ex_ts, ex_sym, ex_pnl, ex_stop = open_positions.pop(0)
            guard.on_exit(
                ex_ts,
                ex_sym,
                pnl=ex_pnl,
                is_stop=ex_stop,
                bar_index=(idx_row if use_bar_cd else None),
            )

        ok, _ = guard.can_enter(
            t_in,
            sym,
            bar_index=(idx_row if use_bar_cd else None),
            sector=sec,
        )
        if not ok:
            continue
        guard.on_entry(t_in, sym, sector=sec)
        is_stop = "stop" in str(row.get("exit_reason") or "").lower()
        open_positions.append((t_out, sym, float(row["pnl"]), is_stop))
        kept.append(row.to_dict())

    open_positions.sort(key=lambda item: item[0])
    for ex_ts, ex_sym, ex_pnl, ex_stop in open_positions:
        guard.on_exit(ex_ts, ex_sym, pnl=ex_pnl, is_stop=ex_stop)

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
    ts_s = pd.to_datetime(trades["entry_time"])
    if ts_s.dt.tz is None:
        ts_s = ts_s.dt.tz_localize(IST)
    else:
        ts_s = ts_s.dt.tz_convert(IST)
    ts = ts_s.dt.date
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


def _date_block_bootstrap(trades: pd.DataFrame, *, n_boot: int = 300, seed: int = 42) -> Tuple[float, float]:
    """Resample IST session dates with replacement to gauge day-level stability."""
    if trades.empty:
        return 0.0, 0.0
    ts_s = pd.to_datetime(trades["entry_time"])
    if ts_s.dt.tz is None:
        ts_s = ts_s.dt.tz_localize(IST)
    else:
        ts_s = ts_s.dt.tz_convert(IST)
    day_pnls = trades.groupby(ts_s.dt.date)["pnl"].sum().to_numpy(dtype="float64")
    if len(day_pnls) < 2:
        tot = float(np.sum(day_pnls))
        return (1.0 if tot > 0 else 0.0), round(tot, 2)
    rng = np.random.default_rng(seed)
    draws = rng.choice(day_pnls, size=(int(n_boot), len(day_pnls)), replace=True).sum(axis=1)
    prob_pos = float((draws > 0.0).mean())
    p05 = float(np.percentile(draws, 5))
    return round(prob_pos, 3), round(p05, 2)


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
            "n_contributing_symbols": 0,
            "max_symbol_pnl_share": 0.0,
            "symbol_counts": {},
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "net_pnl_inr": 0.0,
            "net_expectancy_inr": 0.0,
            "expectancy_pct_of_prem": 0.0,
            "sharpe_trade": 0.0,
            "dsr": 0.0,
            "boot_prob_pos": 0.0,
            "boot_p05_pnl": 0.0,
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

    sym_col = trades["_sym"].astype(str)
    sym_counts = {str(k): int(v) for k, v in sym_col.value_counts().items()}
    sym_pnl = trades.groupby(sym_col)["pnl"].sum()
    net_pnl = float(np.sum(pnls))
    if net_pnl > 0 and not sym_pnl.empty:
        pos_max = float(max(0.0, float(sym_pnl.max())))
        max_share = min(1.0, pos_max / net_pnl)
    else:
        max_share = 0.0

    units = trades["units"].to_numpy(dtype="float64")
    lots = np.array([
        max(1.0, u / max(1, int(lot_sizes.get(str(sym), 1))))
        for u, sym in zip(units, sym_col)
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
    boot_prob, boot_p05 = _date_block_bootstrap(trades)

    return {
        "n_trades": int(len(trades)),
        "n_nifty": int(sym_counts.get("NIFTY", 0)),
        "n_banknifty": int(sym_counts.get("BANKNIFTY", 0)),
        "n_contributing_symbols": int(len(sym_counts)),
        "max_symbol_pnl_share": round(float(max_share), 3),
        "symbol_counts": sym_counts,
        "win_rate": round(float((pnls > 0).mean() * 100.0), 2),
        "profit_factor": round(float(pf), 3),
        "net_pnl_inr": round(net_pnl, 2),
        "net_expectancy_inr": round(exp_per_lot, 2),
        "expectancy_pct_of_prem": round(exp_pct_prem, 3),
        "sharpe_trade": round(float(sr_ann), 3),
        "dsr": round(float(dsr_res["dsr"]) if np.isfinite(dsr_res["dsr"]) else 0.0, 3),
        "boot_prob_pos": boot_prob,
        "boot_p05_pnl": boot_p05,
        "median_hold_min": round(float(hold_min.median()), 1),
        "time_exit_pct": round(t_exit_pct, 1),
        "max_loss_streak": _max_loss_streak(pnls),
        "worst_5_trade_dd_inr": round(_worst_k_sum(pnls, 5), 2),
        "p95_loss_inr": round(p95_loss, 2),
    }


def _resolve_strategy_params(strat_cls: Any, s_name: str, strategy_params: Mapping[str, Any]) -> Dict[str, Any]:
    if not strategy_params:
        return {}
    merged: Dict[str, Any] = {}
    valid = set(getattr(strat_cls, "defaults", {}).keys())
    for k, v in strategy_params.items():
        if not isinstance(v, Mapping) and k in valid:
            merged[k] = v
    per_strat = strategy_params.get(s_name)
    if isinstance(per_strat, Mapping):
        for k, v in per_strat.items():
            if k in valid:
                merged[k] = v
    return merged


def _build_exit_arms(raw: Mapping[str, Any], *, quick: bool) -> List[Dict[str, Any]]:
    ep = dict(raw.get("exit_policy") or {})
    t_cfg = raw["tournament"]
    mechs = t_cfg.get("exit_mechanisms")
    if not mechs:
        tp_list = [1.35] if quick else list(t_cfg["tp_grid"])
        return [
            {
                "mechanism": "default",
                "tp_grid": tp_list,
                "breakeven_at_gain_pct": float(ep.get("breakeven_at_gain_pct", 0.0)),
                "breakeven_buffer_pct": float(ep.get("breakeven_buffer_pct", 0.02)),
                "trail_after_gain_pct": float(ep.get("trail_after_gain_pct", 0.0)),
                "trail_drawdown_pct": float(ep.get("trail_drawdown_pct", 0.20)),
                "partial_tp_gain_pct": float(ep.get("partial_tp_gain_pct", 0.0)),
                "partial_tp_fraction": float(ep.get("partial_tp_fraction", 0.50)),
            }
        ]

    arms: List[Dict[str, Any]] = []
    for name, m_cfg in mechs.items():
        tp_vals = list(m_cfg.get("tp_grid") or [None])
        if quick:
            tp_vals = tp_vals[:1]
        arms.append({
            "mechanism": str(name),
            "tp_grid": tp_vals,
            "breakeven_at_gain_pct": float(m_cfg.get("breakeven_at_gain_pct", 0.0)),
            "breakeven_buffer_pct": float(m_cfg.get("breakeven_buffer_pct", 0.02)),
            "trail_after_gain_pct": float(m_cfg.get("trail_after_gain_pct", 0.0)),
            "trail_drawdown_pct": float(m_cfg.get("trail_drawdown_pct", 0.20)),
            "partial_tp_gain_pct": float(m_cfg.get("partial_tp_gain_pct", 0.0)),
            "partial_tp_fraction": float(m_cfg.get("partial_tp_fraction", 0.50)),
        })
        if quick:
            break
    return arms


def run_scalp_tournament(
    *,
    bars_by_symbol: Optional[Mapping[str, pd.DataFrame]] = None,
    source: Optional[str] = None,
    profile: Optional[str] = None,
    preset_path: Optional[Path] = None,
    symbols: Optional[Sequence[str]] = None,
    top_fo: Optional[int] = None,
    quick: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run scalp tournament across indices or liquid NSE F&O stocks and score readiness."""
    eff_profile = (profile or "").lower().strip()
    if preset_path is None:
        preset_path = PRESET_BY_PROFILE.get(eff_profile or "index", DEFAULT_PRESET)
    raw = load_scalp_preset(preset_path)
    resolved_profile = eff_profile or str(raw.get("profile") or ("stocks" if "stocks" in str(preset_path) else "index"))
    lc = ScalpLifecycleConfig.from_yaml(preset_path)
    risk = raw["risk"]
    t_cfg = raw["tournament"]
    sector_map = dict(raw.get("sector_map") or {})
    strat_params_cfg = dict(raw.get("strategy_params") or {})

    cfg_base = load_config("indian_equities", "intraday")
    cfg = cfg_base.merge({
        "backtest": {"initial_capital": float(risk["initial_capital"])},
        "risk": {
            "risk_per_trade": float(risk["risk_per_trade"]),
            "max_open_positions": int(risk["max_open_positions"]),
        },
    })

    sym_map: Dict[str, str] = {}
    if symbols:
        for s in symbols:
            clean = str(s).replace(".NS", "").upper().strip()
            sym_map[clean] = INDEX_YF_MAP.get(clean, f"{clean}.NS")
    elif top_fo is not None and int(top_fo) > 0:
        st_tmp = DataStore(cfg)
        for clean in select_active_fo_symbols(cfg, top_n=int(top_fo), store=st_tmp, indices=()):
            sym_map[clean] = INDEX_YF_MAP.get(clean, f"{clean}.NS")
    else:
        sym_map = {str(k).upper(): str(v) for k, v in dict(t_cfg["symbols"]).items()}

    if bars_by_symbol is None:
        st = DataStore(cfg)
        bars: Dict[str, pd.DataFrame] = {}
        for label, yf_sym in sym_map.items():
            is_idx = label in INDEX_YF_MAP
            bar_src = source or ("yahoo_chart" if is_idx else "nse")
            try:
                df = st.ohlcv(yf_sym, t_cfg["timeframe"], use_cache=True, source=bar_src)
            except Exception:
                df = pd.DataFrame()
            if df is not None and not df.empty:
                bars[label] = df
    else:
        bars = {str(k).upper(): v for k, v in bars_by_symbol.items()}

    bias_frames = {sym: resample_ohlc(df, t_cfg["bias_timeframe"]) for sym, df in bars.items()}
    lot_sizes = dict(risk.get("lot_sizes") or {})
    strategies: Sequence[str] = t_cfg["strategies"]
    deltas = [0.55] if quick else list(t_cfg["target_deltas"])
    dtes = ([4.0] if resolved_profile == "index" else [14.0]) if quick else list(t_cfg["dtes"])
    sl_grid = [0.25] if quick else list(t_cfg["sl_grid"])
    entry_timeouts = [float(lc.entry_timeout_min)] if quick else list(t_cfg["entry_timeouts"])
    exit_arms = _build_exit_arms(raw, quick=quick)
    stress_list = [float(x) for x in t_cfg["spread_stress_bps"]]
    base_spread = stress_list[0]
    min_edge_mult = t_cfg.get("min_edge_cost_mult")
    floor_sl_mult = float(t_cfg.get("floor_sl_to_spread_mult", 0.0) or 0.0)
    base_stop_fill = "worst" if resolved_profile == "stocks" else "trigger"

    # Cross-sectional DSR: count unique strategy x param x exit cells (not x N_symbols)
    n_global_trials = 0
    for s_name in strategies:
        e_style = t_cfg["entry_styles"].get(s_name, "market")
        n_to = len(entry_timeouts) if e_style == "limit_at_signal" else 1
        n_tp = sum(len(a["tp_grid"]) for a in exit_arms)
        n_global_trials += n_to * len(deltas) * len(dtes) * len(sl_grid) * n_tp

    sig_cache: Dict[Tuple[str, str], pd.DataFrame] = {}
    for s_name in strategies:
        strat_cls = get(s_name)
        s_kwargs = _resolve_strategy_params(strat_cls, s_name, strat_params_cfg)
        strat = strat_cls(s_kwargs or None)
        for sym, df in bars.items():
            sig_cache[(s_name, sym)] = strat.signals(df, bias_frames.get(sym))

    rows: List[Dict[str, Any]] = []
    charges = ChargesConfig()

    def _run_cell(
        *,
        s_name: str,
        e_style: str,
        to_min: float,
        delta: float,
        dte: float,
        sl_pct: float,
        tp_mult: Optional[float],
        arm: Dict[str, Any],
        spread_bps: float,
        stop_fill: str,
    ) -> pd.DataFrame:
        t_by_sym: Dict[str, pd.DataFrame] = {}
        for sym, df in bars.items():
            ls = int(lot_sizes.get(sym, 1))
            use_disc = bool(risk.get("discrete_lots", False)) and (sym in lot_sizes)
            ocfg = OptionSimConfig(
                name=f"{s_name}_{arm['mechanism']}_d{int(delta*100)}",
                target_delta=float(delta),
                dte_days=float(dte),
                iv_rv_markup=float(t_cfg["iv_rv_markup"]),
                premium_stop_pct=float(sl_pct),
                premium_target_mult=None if (tp_mult is None or pd.isna(tp_mult)) else float(tp_mult),
                max_hold_bars=int(lc.max_hold_bars),
                max_hold_min=float(lc.max_position_age_min),
                max_total_idea_age_min=float(lc.max_total_idea_age_min),
                losing_time_stop_fraction=(
                    float(lc.soft_time_stop_min) / float(lc.max_position_age_min)
                    if lc.soft_time_stop_min else 0.0
                ),
                force_flat_tod=str(lc.force_flat_at_ist),
                max_entry_tod=str(lc.no_entry_after_ist),
                option_spread_bps=float(spread_bps),
                premium_stop_fill=stop_fill,
                lot_size=ls,
                discrete_lots=use_disc,
                use_rupee_costs=bool(t_cfg.get("use_rupee_costs", True)),
                charges=charges,
                max_premium_pct=float(risk["max_premium_pct"]),
                entry_style=e_style,
                entry_limit_offset_bps=float(t_cfg.get("entry_limit_offset_bps", 0.0)),
                entry_timeout_min=float(to_min) if e_style == "limit_at_signal" else None,
                entry_fill_assumption=str(t_cfg.get("entry_fill_assumption", "cross")),
                breakeven_at_gain_pct=arm["breakeven_at_gain_pct"],
                breakeven_buffer_pct=arm["breakeven_buffer_pct"],
                trail_after_gain_pct=arm["trail_after_gain_pct"],
                trail_drawdown_pct=arm["trail_drawdown_pct"],
                partial_tp_gain_pct=arm["partial_tp_gain_pct"],
                partial_tp_fraction=arm["partial_tp_fraction"],
                min_edge_cost_mult=None if min_edge_mult is None else float(min_edge_mult),
                floor_sl_to_spread_mult=floor_sl_mult,
            )
            t_by_sym[sym] = simulate_options(
                df, sig_cache[(s_name, sym)], cfg, ocfg, symbol=sym, timeframe=t_cfg["timeframe"]
            ).trades
        return _apply_joint_day_risk_guard(t_by_sym, lc, float(risk["initial_capital"]), sector_map=sector_map)

    for s_name in strategies:
        e_style = t_cfg["entry_styles"].get(s_name, "market")
        timeouts = entry_timeouts if e_style == "limit_at_signal" else [0.0]
        for arm in exit_arms:
            for to_min in timeouts:
                for delta in deltas:
                    for dte in dtes:
                        for sl_pct in sl_grid:
                            for tp_mult in arm["tp_grid"]:
                                joint = _run_cell(
                                    s_name=s_name,
                                    e_style=e_style,
                                    to_min=to_min,
                                    delta=delta,
                                    dte=dte,
                                    sl_pct=sl_pct,
                                    tp_mult=tp_mult,
                                    arm=arm,
                                    spread_bps=base_spread,
                                    stop_fill=base_stop_fill,
                                )
                                metrics = _score_trades(
                                    joint,
                                    lot_sizes=lot_sizes,
                                    initial_equity=float(risk["initial_capital"]),
                                    n_trials=n_global_trials,
                                )
                                folds = _calendar_oos_folds(joint)
                                rows.append({
                                    "strategy": s_name,
                                    "exit_mechanism": arm["mechanism"],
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
        ["profit_factor", "expectancy_pct_of_prem", "dsr"], ascending=[False, False, False],
    ).reset_index(drop=True)

    total_span_days = max(
        ((pd.to_datetime(df.index.max()) - pd.to_datetime(df.index.min())).days + 1)
        for df in bars.values()
    ) if bars else 0
    sufficient_history = total_span_days >= 180 and (scorecard["oos_folds"].max() >= 3 if not scorecard.empty else False)
    data_sufficiency = "multi_year_oos" if sufficient_history else "smoke_only"

    promotable = False
    stress_results: Dict[str, Dict[str, Any]] = {}
    if not scorecard.empty:
        top = scorecard.iloc[0]
        top_arm = next((a for a in exit_arms if a["mechanism"] == str(top["exit_mechanism"])), exit_arms[0])
        val_spreads = sorted(set(stress_list[1:] or [stress_list[-1]]))
        for sp_bps in val_spreads:
            st_joint = _run_cell(
                s_name=str(top["strategy"]),
                e_style=str(top["entry_style"]),
                to_min=float(top["entry_timeout_min"]),
                delta=float(top["delta"]),
                dte=float(top["dte"]),
                sl_pct=float(top["sl_pct"]),
                tp_mult=None if pd.isna(top["tp_mult"]) else float(top["tp_mult"]),
                arm=top_arm,
                spread_bps=float(sp_bps),
                stop_fill="worst",
            )
            stress_results[f"{int(sp_bps)}bps_worst"] = _score_trades(
                st_joint,
                lot_sizes=lot_sizes,
                initial_equity=float(risk["initial_capital"]),
                n_trials=n_global_trials,
            )

        worst_key = f"{int(max(val_spreads))}bps_worst"
        worst_stress = stress_results.get(worst_key, {})
        common_ok = bool(
            sufficient_history
            and top["profit_factor"] >= 1.25
            and top["expectancy_pct_of_prem"] >= 1.5
            and top["dsr"] >= 0.50
            and top["max_loss_streak"] <= 5
            and top["time_exit_pct"] <= 40.0
            and 5.0 <= top["median_hold_min"] <= 25.0
            and worst_stress.get("profit_factor", 0.0) >= 1.15
            and worst_stress.get("net_pnl_inr", 0.0) > 0.0
        )
        if resolved_profile == "stocks":
            promotable = bool(
                common_ok
                and top["n_trades"] >= 30
                and top["n_contributing_symbols"] >= 8
                and top["max_symbol_pnl_share"] <= 0.20
                and top["boot_prob_pos"] >= 0.80
            )
        else:
            promotable = bool(
                common_ok
                and top["n_nifty"] >= 30
                and top["n_banknifty"] >= 30
                and top["net_expectancy_inr"] >= 50.0
            )

    summary = {
        "profile": resolved_profile,
        "n_symbols_loaded": len(bars),
        "data_sufficiency": data_sufficiency,
        "span_days": int(total_span_days),
        "global_n_trials": int(n_global_trials),
        "base_spread_bps": base_spread,
        "promotable": promotable,
        "stress_checks": stress_results,
        "top_stress_35bps_worst": stress_results.get("35bps_worst", {}),
    }
    return scorecard, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 30-minute NSE options scalp tournament")
    parser.add_argument("--profile", default="index", choices=["index", "stocks"])
    parser.add_argument("--source", default=None, choices=["yahoo_chart", "nse", "dhan", "csv"])
    parser.add_argument("--preset", type=Path, default=None)
    parser.add_argument("--symbols", default=None, help="Comma-separated NSE symbols override")
    parser.add_argument("--top-fo", type=int, default=None, help="Load top N liquid F&O names")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    sym_list = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    scorecard, summary = run_scalp_tournament(
        source=args.source,
        profile=args.profile,
        preset_path=args.preset,
        symbols=sym_list,
        top_fo=args.top_fo,
        quick=args.quick,
    )
    print(f"Summary: {summary}")
    if not scorecard.empty:
        cols = [
            "strategy", "exit_mechanism", "entry_style", "delta", "dte", "sl_pct", "tp_mult",
            "n_trades", "n_contributing_symbols", "max_symbol_pnl_share",
            "win_rate", "profit_factor", "expectancy_pct_of_prem",
            "dsr", "boot_prob_pos", "median_hold_min", "time_exit_pct", "max_loss_streak",
        ]
        print(scorecard[[c for c in cols if c in scorecard.columns]].head(12).to_string(index=False))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": summary, "top_rows": scorecard.head(20).to_dict(orient="records")}
        args.json_out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
