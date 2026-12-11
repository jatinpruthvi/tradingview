"""Phase-0 structural tradability & cost-hurdle screen for 30-min option scalps."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..backtest.option_costs import ChargesConfig, estimate_option_rt_cost
from ..backtest.options_sim import bs_price
from ..config import AppConfig
from ..data.dhan_chain import DhanChainAdapter
from ..data.option_chain import ChainHttp, _quote_prices
from ..data.store import DataStore
from ..indicators.technical import atr, realised_vol, resample_ohlc
from ..strategy.scalp import session_vwap_or_twap
from .options_scan import (
    INDEX_YF_MAP,
    OptionFilterConfig,
    _fetch_chain_with_fallback,
    pick_option_contract,
    select_active_fo_symbols,
)

IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class ScalpTradabilityConfig:
    """Parameters governing Phase-0 30-min option tradability & cost-hurdle screening."""

    target_delta: float = 0.60
    hold_min: float = 30.0
    bar_minutes: float = 5.0
    min_edge_cost_mult: float = 2.0
    min_dte_index: int = 1
    min_dte_stock: int = 7
    atr_period: int = 14
    require_vwap_volume_stocks: bool = True
    filter_cfg: OptionFilterConfig = field(default_factory=OptionFilterConfig.weak)
    charges: ChargesConfig = field(default_factory=ChargesConfig)


@dataclass(frozen=True)
class TradabilityRow:
    """Result of the Phase-0 tradability screen for one underlying."""

    symbol: str
    is_index: bool
    tradable: bool
    spot: float
    atr_5m: float
    atr_pct: float
    vwap_mode: str
    expiry: Optional[str]
    dte: Optional[int]
    lot_size: Optional[int]
    spread_pct: Optional[float]
    option_ltp: Optional[float]
    option_volume: int
    option_oi: int
    delta: float
    exp_prem_move: float
    rt_cost_unit: float
    hurdle_ratio: float
    reasons: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["reasons"] = list(self.reasons)
        return d


def estimate_30m_cost_hurdle(
    *,
    spot: float,
    atr_5m: float,
    option_ltp: float,
    strike: float,
    dte: float,
    iv_frac: float,
    delta: float,
    spread_pct: float,
    lot_size: Optional[int] = None,
    hold_min: float = 30.0,
    bar_minutes: float = 5.0,
    side: int = 1,
    charges: Optional[ChargesConfig] = None,
) -> Dict[str, float]:
    """Compare expected 30-min option move against round-trip spread + charges + theta."""
    # When live chain omits marketLot (e.g. NSE option-chain-v3), never divide flat
    # per-order brokerage by 1 unit: conservatively assume at least ~INR 5L notional/lot.
    ls = int(lot_size) if (lot_size is not None and int(lot_size) > 0) else max(1, int(round(500_000.0 / max(float(spot), 1.0))))
    n_bars = max(float(hold_min) / max(float(bar_minutes), 1.0), 1.0)
    exp_spot_move = max(0.0, float(atr_5m)) * math.sqrt(n_bars)
    exp_prem_move = abs(float(delta)) * exp_spot_move

    rt_spread_unit = max(0.0, float(option_ltp)) * (max(float(spread_pct), 0.0) / 100.0)
    bd, _ = estimate_option_rt_cost(float(option_ltp), float(option_ltp), ls, charges=charges)
    charges_unit = float(bd.total) / ls

    t0 = max(float(dte), 0.5) / 365.0
    dt = max(float(hold_min), 1.0) / (365.0 * 24.0 * 60.0)
    t1 = max(t0 - dt, 1e-6)
    iv = max(float(iv_frac), 0.05)
    p0 = bs_price(float(spot), float(strike), t0, iv, side)
    p1 = bs_price(float(spot), float(strike), t1, iv, side)
    theta_unit = max(0.0, p0 - p1)

    rt_cost_unit = rt_spread_unit + charges_unit + theta_unit
    hurdle_ratio = (exp_prem_move / rt_cost_unit) if rt_cost_unit > 1e-9 else 0.0
    return {
        "exp_spot_move": round(exp_spot_move, 4),
        "exp_prem_move": round(exp_prem_move, 4),
        "rt_spread_unit": round(rt_spread_unit, 4),
        "charges_unit": round(charges_unit, 4),
        "theta_unit": round(theta_unit, 4),
        "rt_cost_unit": round(rt_cost_unit, 4),
        "hurdle_ratio": round(hurdle_ratio, 3),
    }


def _median_atm_spread(record: Dict[str, Any], spot: float) -> Optional[float]:
    rows = record.get("data") or []
    if not rows or spot <= 0:
        return None
    nearest = sorted(rows, key=lambda r: abs(float(r.get("strikePrice") or 0) - spot))[:3]
    spreads: List[float] = []
    for row in nearest:
        for k in ("CE", "PE"):
            leg = row.get(k) or {}
            ltp, bid, ask = _quote_prices(leg)
            if ltp > 0 and bid > 0 and ask > bid:
                spreads.append((ask - bid) / ltp * 100.0)
    if not spreads:
        return None
    return float(np.median(spreads))


def evaluate_symbol_tradability(
    sym: str,
    df5: pd.DataFrame,
    expiry: Optional[str],
    dte: Optional[int],
    record: Optional[Dict[str, Any]],
    cfg: Optional[ScalpTradabilityConfig] = None,
) -> TradabilityRow:
    """Evaluate Phase-0 structural tradability for one symbol from bars + option chain."""
    c = cfg or ScalpTradabilityConfig()
    is_idx = sym.upper() in INDEX_YF_MAP
    if df5 is None or df5.empty or len(df5) < max(c.atr_period + 2, 20):
        return TradabilityRow(
            symbol=sym, is_index=is_idx, tradable=False, spot=0.0, atr_5m=0.0, atr_pct=0.0,
            vwap_mode="none", expiry=expiry, dte=dte, lot_size=None, spread_pct=None,
            option_ltp=None, option_volume=0, option_oi=0, delta=c.target_delta,
            exp_prem_move=0.0, rt_cost_unit=0.0, hurdle_ratio=0.0, reasons=("insufficient_5m_bars",),
        )

    spot = float(df5["close"].iloc[-1])
    atr_s = atr(df5, c.atr_period)
    atr_val = float(atr_s.iloc[-1]) if np.isfinite(atr_s.iloc[-1]) else 0.0
    atr_p = (atr_val / spot * 100.0) if spot > 0 else 0.0
    _, mode_s = session_vwap_or_twap(df5)
    vwap_mode = str(mode_s.iloc[-1]) if not mode_s.empty else "twap"

    reasons: List[str] = []
    if (not is_idx) and c.require_vwap_volume_stocks and vwap_mode != "vwap":
        reasons.append("no_vwap_volume")

    if not record or not (record.get("data") or []):
        reasons.append("missing_chain")
        return TradabilityRow(
            symbol=sym, is_index=is_idx, tradable=False, spot=round(spot, 2), atr_5m=round(atr_val, 3),
            atr_pct=round(atr_p, 4), vwap_mode=vwap_mode, expiry=expiry, dte=dte, lot_size=None,
            spread_pct=None, option_ltp=None, option_volume=0, option_oi=0, delta=c.target_delta,
            exp_prem_move=0.0, rt_cost_unit=0.0, hurdle_ratio=0.0, reasons=tuple(reasons),
        )

    df1h = resample_ohlc(df5, "1h")
    rv_s = realised_vol(df1h, 20) if len(df1h) >= 22 else pd.Series(dtype=float)
    rv_frac = float(rv_s.iloc[-1]) if (not rv_s.empty and np.isfinite(rv_s.iloc[-1])) else 0.18
    min_vol, min_oi, max_spr = c.filter_cfg.effective_liquidity_floors(is_idx)
    chain_spot = float((record.get("underlyingValue") or 0) or spot)
    eff_dte = int(dte if dte is not None else (c.min_dte_index if is_idx else c.min_dte_stock))

    ce_pick = pick_option_contract(
        record, chain_spot, eff_dte, rv_frac, 1, target_delta=c.target_delta,
        symbol=sym, prefer_liquid=True, min_volume=min_vol, min_oi=min_oi, max_spread_pct=max_spr,
    )
    pe_pick = pick_option_contract(
        record, chain_spot, eff_dte, rv_frac, -1, target_delta=c.target_delta,
        symbol=sym, prefer_liquid=True, min_volume=min_vol, min_oi=min_oi, max_spread_pct=max_spr,
    )
    picks = [p for p in (ce_pick, pe_pick) if p is not None]
    if not picks:
        reasons.append("no_liquid_contract")
        return TradabilityRow(
            symbol=sym, is_index=is_idx, tradable=False, spot=round(chain_spot, 2), atr_5m=round(atr_val, 3),
            atr_pct=round(atr_p, 4), vwap_mode=vwap_mode, expiry=expiry, dte=eff_dte, lot_size=None,
            spread_pct=None, option_ltp=None, option_volume=0, option_oi=0, delta=c.target_delta,
            exp_prem_move=0.0, rt_cost_unit=0.0, hurdle_ratio=0.0, reasons=tuple(reasons),
        )

    # Evaluate the more liquid of CE/PE (max hurdle_ratio when quotes exist)
    atm_med_spr = _median_atm_spread(record, chain_spot)
    best_eval: Optional[Tuple[Dict[str, Any], Dict[str, float], float]] = None
    for p in picks:
        spr = p.get("spread_pct") if p.get("spread_pct") is not None else atm_med_spr
        spr_val = float(spr) if spr is not None else max_spr * 2.0
        lot = p.get("lot_size")
        iv_f = float(p.get("strike_iv") or p.get("atm_iv") or rv_frac * 100.0) / 100.0
        sign = 1 if p.get("option_type") == "CE" else -1
        h = estimate_30m_cost_hurdle(
            spot=chain_spot, atr_5m=atr_val, option_ltp=float(p["ltp"]),
            strike=float(p["strike"]), dte=float(eff_dte), iv_frac=iv_f,
            delta=abs(float(p.get("delta") or c.target_delta)),
            spread_pct=spr_val, lot_size=lot, hold_min=c.hold_min,
            bar_minutes=c.bar_minutes, side=sign, charges=c.charges,
        )
        if best_eval is None or h["hurdle_ratio"] > best_eval[1]["hurdle_ratio"]:
            best_eval = (p, h, spr_val)

    assert best_eval is not None
    pick, hurdle, eff_spr = best_eval
    opt_vol = int(pick.get("volume") or 0)
    opt_oi = int(pick.get("oi") or 0)
    if opt_vol < min_vol:
        reasons.append(f"low_vol({opt_vol}<{min_vol})")
    if opt_oi < min_oi:
        reasons.append(f"low_oi({opt_oi}<{min_oi})")
    if pick.get("spread_pct") is None and atm_med_spr is None:
        reasons.append("missing_spread")
    elif eff_spr > max_spr:
        reasons.append(f"wide_spread({eff_spr:.2f}%>{max_spr:.2f}%)")
    if hurdle["hurdle_ratio"] < c.min_edge_cost_mult:
        reasons.append(f"low_cost_hurdle({hurdle['hurdle_ratio']:.2f}<{c.min_edge_cost_mult:.1f})")

    return TradabilityRow(
        symbol=sym,
        is_index=is_idx,
        tradable=len(reasons) == 0,
        spot=round(chain_spot, 2),
        atr_5m=round(atr_val, 3),
        atr_pct=round(atr_p, 4),
        vwap_mode=vwap_mode,
        expiry=expiry,
        dte=eff_dte,
        lot_size=pick.get("lot_size"),
        spread_pct=round(eff_spr, 2) if (pick.get("spread_pct") is not None or atm_med_spr is not None) else None,
        option_ltp=pick.get("ltp"),
        option_volume=opt_vol,
        option_oi=opt_oi,
        delta=abs(float(pick.get("delta") or c.target_delta)),
        exp_prem_move=hurdle["exp_prem_move"],
        rt_cost_unit=hurdle["rt_cost_unit"],
        hurdle_ratio=hurdle["hurdle_ratio"],
        reasons=tuple(reasons),
    )


def screen_fo_tradability(
    symbols: Optional[Sequence[str]] = None,
    *,
    cfg: Optional[ScalpTradabilityConfig] = None,
    app_cfg: Optional[AppConfig] = None,
    top_fo: int = 100,
    use_cache: bool = False,
    chain_source: str = "auto",
    max_workers: int = 8,
    bars_loader: Optional[Callable[[str], pd.DataFrame]] = None,
    chain_loader: Optional[Callable[[str, int], Tuple[Optional[str], Optional[int], Optional[Dict[str, Any]]]]] = None,
) -> List[TradabilityRow]:
    """Run Phase-0 structural 30-min scalp tradability screen across indices & F&O stocks."""
    c = cfg or ScalpTradabilityConfig()
    store: Optional[DataStore] = None
    http: Optional[ChainHttp] = None
    dhan: Optional[DhanChainAdapter] = None
    today_ist = datetime.now(IST).date()

    if bars_loader is None or chain_loader is None or symbols is None:
        from ..config import load_config

        ac = app_cfg or load_config(market="indian_equities", style="intraday")
        store = DataStore(ac)
        http = ChainHttp()
        dhan = DhanChainAdapter() if chain_source.lower() in ("dhan", "auto") else None
        if symbols is None:
            symbols = select_active_fo_symbols(ac, top_n=top_fo, store=store, indices=("NIFTY", "BANKNIFTY"))

    def _run_one(sym: str) -> TradabilityRow:
        is_idx = sym.upper() in INDEX_YF_MAP
        yf_sym = INDEX_YF_MAP.get(sym.upper(), f"{sym.upper()}.NS")
        bar_src = "yahoo_chart" if is_idx else "nse"
        min_dte = c.min_dte_index if is_idx else c.min_dte_stock
        try:
            df5 = bars_loader(sym) if bars_loader is not None else store.ohlcv(yf_sym, "5m", use_cache=use_cache, source=bar_src)  # type: ignore[union-attr]
        except Exception:
            df5 = pd.DataFrame()
        try:
            exp, dte, rec = (
                chain_loader(sym, min_dte)
                if chain_loader is not None
                else _fetch_chain_with_fallback(
                    sym, as_of_date=today_ist, min_dte=min_dte,
                    http=http, dhan_client=dhan, chain_source=chain_source,  # type: ignore[arg-type]
                )
            )
        except Exception:
            exp, dte, rec = None, None, None
        return evaluate_symbol_tradability(sym, df5, exp, dte, rec, cfg=c)

    out: List[TradabilityRow] = []
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futs = [pool.submit(_run_one, s) for s in symbols]
        for f in as_completed(futs):
            out.append(f.result())

    out.sort(key=lambda r: (0 if r.tradable else 1, -r.hurdle_ratio, -r.option_volume, r.symbol))
    return out
