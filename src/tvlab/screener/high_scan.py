"""High-convexity liquid option breakout scanner (``tvlab high``).

Designed to capture genuine +50% to +90% option moves (like liquid
``NAVINFLUOR 11200 CE`` / ``11500 CE``) without falling into dead-strike
``OI=0..7`` stale-quote traps:

1. **Zero reliance on option chain ``% change``** — never chases stale-base prints.
2. **Universe = Active NSE F&O stocks (``top_fo=100``+, not capped at 40)**,
   filtered to top-decile **``RS >= 90%``** leaders (125d-to-5d momentum).
3. **Breakout trigger (multi-engine)** — daily ``DONCHIAN_20`` breakout,
   intraday Prior-Day-High (``PDH``) break on a green tape, or active ``ORB``.
4. **Short-covering + real liquidity + anti-stale book** — enforces
   ``CALL_SHORT_COVERING``, ``Vol >= 1,000``, ``OI >= 150``,
   ``spread <= 2.0%``, live bid/ask ``abs(ltp - mid)/mid <= 5%``,
   ``IV/RV <= 1.15``, convex delta (``0.40..0.65``, target ``0.50``), and
   strong call-wall headroom ``>= 2.0%``.
5. **Two-stage target plan** — ``SL -35%``, ``TGT1 +50%`` (scale out & trail SL
   to cost), ``TGT2 +90%`` runner.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..backtest.option_costs import (
    ChargesConfig,
    resolve_lot_size,
    size_option_lots,
)
from ..backtest.options_sim import bs_delta, causal_session_rv, strike_for_delta
from ..config import AppConfig
from ..data.dhan_chain import DhanChainAdapter
from ..data.nse import IST, NseSource
from ..data.option_chain import (
    ChainHttp,
    _quote_prices,
    _top_qtys,
    assess_chain_health,
    leg_iv,
    ltp_features,
)
from ..data.store import DataStore
from ..strategy import get
from .delivery_swing import _trim_forming_daily_bar
from .options_scan import (
    _derive_wall_flow,
    _fetch_chain_with_fallback,
    select_active_fo_symbols,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class HighFilterConfig:
    """Explicit parameters for the ``-high`` option breakout scanner."""

    top_fo: int = 100
    rs_min_pct: float = 90.0
    rs_lookback_days: int = 125
    rs_skip_days: int = 5
    min_traded_value_cr: float = 25.0
    donchian_period: int = 20
    min_dte: int = 7
    target_delta: float = 0.50
    delta_band: Tuple[float, float] = (0.40, 0.65)
    min_option_volume: int = 1_000
    min_option_oi: int = 150
    max_spread_pct: float = 2.0
    max_stale_mid_diff_pct: float = 5.0
    max_iv_rv_ratio: float = 1.15
    min_strong_wall_dist_pct: float = 2.0
    require_call_short_covering: bool = True
    block_bearish_coa: bool = True
    require_daily_breakout: bool = True
    confirm_close: bool = True
    block_counter_index_tape: bool = True
    min_sector_rs_1d: Optional[float] = 0.0
    max_cost_pct_of_prem: float = 4.0
    stop_pct: float = 0.35
    target1_mult: float = 1.50   # +50% scale-out
    target2_mult: float = 1.90   # +90% runner
    tick_size: float = 0.05
    capital: float = 100_000.0
    risk_per_trade: float = 0.02
    max_premium_pct: float = 0.20
    charges: ChargesConfig = field(default_factory=ChargesConfig)
    include_sector_rs: bool = False
    include_news: bool = False


@dataclass(frozen=True)
class HighScanCandidate:
    """One evaluated ``-high`` option-buying candidate with full rule audit."""

    symbol: str
    as_of_ist: str
    spot: float
    prev_close: Optional[float] = None
    pdh: Optional[float] = None
    day_chg_pct: Optional[float] = None
    traded_value_cr: Optional[float] = None
    rs_pct: Optional[float] = None
    mom_125_5_pct: Optional[float] = None
    trigger: str = "-"                   # e.g. "DONCHIAN_20+PDH", "PDH_BREAK", "ORB"
    donchian_20_high: Optional[float] = None
    spot_stop: Optional[float] = None
    action: str = "BUY CE"
    expiry: Optional[str] = None
    dte: Optional[int] = None
    strike: Optional[float] = None
    option_type: Optional[str] = None
    option_ltp: Optional[float] = None
    bid: Optional[float] = None
    ask: Optional[float] = None
    mid_price: Optional[float] = None
    spread_pct: Optional[float] = None
    ltp_mid_diff_pct: Optional[float] = None
    option_volume: int = 0
    option_oi: int = 0
    delta: Optional[float] = None
    strike_iv: Optional[float] = None
    atm_iv: Optional[float] = None
    rv20: Optional[float] = None
    iv_rv_ratio: Optional[float] = None
    wall_flow: Optional[str] = None
    oi_pcr: Optional[float] = None
    vol_pcr: Optional[float] = None
    res_strike: Optional[float] = None
    res_state: Optional[str] = None
    strong_wall_dist_pct: Optional[float] = None
    coa_regime: Optional[str] = None
    lot_size: Optional[int] = None
    recommended_lots: Optional[int] = None
    est_rt_cost_inr: Optional[float] = None
    cost_pct_of_prem: Optional[float] = None
    opt_entry_limit: Optional[float] = None
    prem_stop: Optional[float] = None
    prem_target1: Optional[float] = None
    prem_target2: Optional[float] = None
    feed_health: Optional[str] = None
    sector: Optional[str] = None
    sector_status: Optional[str] = None
    sector_rs_1d: Optional[float] = None
    sector_rs_1w: Optional[float] = None
    index_intraday_side: int = 0
    index_net_writer_bias: Optional[int] = None
    news_tag: Optional[str] = None
    news_alert: Optional[str] = None
    approved: bool = False
    vetoes: Tuple[str, ...] = field(default_factory=tuple)
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["vetoes"] = list(self.vetoes)
        return d


def _round_tick(px: float, tick: float = 0.05) -> float:
    return round(round(float(px) / tick) * tick, 2)


def pick_convex_liquid_call(
    record: Dict[str, Any],
    spot: float,
    dte: int,
    rv20_frac: float,
    cfg: HighFilterConfig,
    *,
    symbol: str = "",
    lot_map: Optional[Mapping[str, int]] = None,
    rate: float = 0.065,
) -> Optional[Dict[str, Any]]:
    """Select the cleanest liquid, non-stale CE contract near ``cfg.target_delta``.

    Strictly avoids relying on ``pChange`` and actively prefers strikes with a
    valid two-sided quote (``bid > 0``, ``ask > bid``, ``abs(ltp - mid)/mid``
    within ``cfg.max_stale_mid_diff_pct``), ``Vol >= min_option_volume``,
    ``OI >= min_option_oi``, and ``spread <= max_spread_pct``.
    """
    rows = record.get("data") or []
    if not rows or spot <= 0:
        return None

    t_yrs = max(int(dte), 1) / 365.0
    atm_row = min(rows, key=lambda r: abs(float(r.get("strikePrice") or 0) - spot))
    atm_k = float(atm_row.get("strikePrice") or spot)
    atm_ivs: List[float] = []
    atm_sources: List[str] = []
    for k_side, s_sign in (("CE", 1), ("PE", -1)):
        v, src = leg_iv(atm_row.get(k_side), spot=spot, strike=atm_k, dte=max(int(dte), 1), side=s_sign, rate=rate)
        if v:
            atm_ivs.append(v)
            atm_sources.append(src)
    atm_iv_pct = float(np.mean(atm_ivs)) if atm_ivs else None
    vol = (atm_iv_pct / 100.0) if atm_iv_pct else max(rv20_frac, 0.15)
    ideal_k = strike_for_delta(spot, t_yrs, vol, cfg.target_delta, 1, rate=rate)

    pool: List[Tuple[Any, ...]] = []
    for r in rows:
        k = float(r.get("strikePrice") or 0)
        leg = r.get("CE") or {}
        ltp, bid_c, ask_c = _quote_prices(leg)
        oi = int(leg.get("openInterest") or 0)
        vol_t = int(leg.get("totalTradedVolume") or 0)
        if k <= 0 or ltp <= 0:
            continue
        mid = 0.5 * (bid_c + ask_c) if (bid_c > 0 and ask_c >= bid_c) else None
        spr = ((ask_c - bid_c) / ltp * 100.0) if (bid_c > 0 and ask_c > bid_c) else None
        diff_mid = (abs(ltp - mid) / mid * 100.0) if (mid and mid > 0) else None
        d_c = abs(bs_delta(spot, k, t_yrs, vol, 1, rate=rate))
        pool.append((abs(k - ideal_k), k, leg, ltp, oi, vol_t, bid_c, ask_c, mid, spr, diff_mid, d_c))

    if not pool:
        return None

    lo_d, hi_d = cfg.delta_band
    in_band = [c for c in pool if lo_d <= c[11] <= hi_d] or pool

    def _rank_key(c: Tuple[Any, ...]) -> Tuple[Any, ...]:
        _, k_c, _, _, oi_c, vol_c, bid_c, ask_c, _, spr_c, diff_c, d_c = c
        has_book = bid_c > 0 and ask_c > bid_c
        not_stale = diff_c is None or diff_c <= cfg.max_stale_mid_diff_pct
        liq_ok = (
            vol_c >= cfg.min_option_volume
            and oi_c >= cfg.min_option_oi
            and has_book
            and (spr_c is not None and spr_c <= cfg.max_spread_pct)
            and not_stale
        )
        if liq_ok:
            return (0, round(abs(d_c - cfg.target_delta), 3), spr_c, -vol_c, k_c)
        return (
            1,
            0 if (has_book and not_stale) else 1,
            0 if vol_c >= cfg.min_option_volume else 1,
            spr_c if spr_c is not None else 999.0,
            -min(vol_c, 50_000),
            abs(d_c - cfg.target_delta),
            k_c,
        )

    _, strike, leg, ltp, oi, vol_t, bid, ask, mid, spread_pct, diff_mid, _ = min(in_band, key=_rank_key)
    iv_leg, leg_src = leg_iv(leg, spot=spot, strike=strike, dte=max(int(dte), 1), side=1, rate=rate)
    if iv_leg is None:
        iv_leg = atm_iv_pct or (rv20_frac * 100.0)
        leg_src = "exchange" if ("exchange" in atm_sources) else ("derived" if atm_iv_pct else "rv_fallback")
    elif "exchange" in atm_sources:
        leg_src = "exchange"
    delta_est = bs_delta(spot, strike, t_yrs, iv_leg / 100.0, 1, rate=rate)
    bid_qty, ask_qty = _top_qtys(leg)
    lot_size = resolve_lot_size(symbol, record=record, leg=leg, lot_map=lot_map)
    return {
        "option_type": "CE",
        "strike": strike,
        "ltp": round(ltp, 2),
        "bid": round(bid, 2) if bid > 0 else None,
        "ask": round(ask, 2) if ask > 0 else None,
        "mid_price": round(mid, 2) if mid is not None else None,
        "spread_pct": round(spread_pct, 2) if spread_pct is not None else None,
        "ltp_mid_diff_pct": round(diff_mid, 2) if diff_mid is not None else None,
        "oi": oi,
        "volume": vol_t,
        "strike_iv": round(iv_leg, 2),
        "atm_iv": round(atm_iv_pct, 2) if atm_iv_pct is not None else None,
        "iv_source": leg_src,
        "delta": round(delta_est, 2),
        "lot_size": lot_size,
        "bid_qty": bid_qty,
        "ask_qty": ask_qty,
    }


def evaluate_high_candidate(
    *,
    symbol: str,
    as_of_ist: str,
    spot: float,
    prev_close: Optional[float],
    pdh: Optional[float],
    traded_value_cr: Optional[float],
    rs_pct: Optional[float],
    mom_125_5_pct: Optional[float],
    trigger: str,
    donchian_20_high: Optional[float] = None,
    spot_stop: Optional[float] = None,
    rv20_pct: float = 25.0,
    expiry: Optional[str] = None,
    dte: Optional[int] = None,
    option: Optional[Dict[str, Any]] = None,
    ltp: Optional[Dict[str, Any]] = None,
    rules: Optional[HighFilterConfig] = None,
    feed_health: Optional[str] = None,
    sector: Optional[str] = None,
    sector_status: Optional[str] = None,
    sector_rs_1d: Optional[float] = None,
    sector_rs_1w: Optional[float] = None,
    index_intraday_side: int = 0,
    index_net_writer_bias: Optional[int] = None,
    news_tag: Optional[str] = None,
    news_alert: Optional[str] = None,
) -> HighScanCandidate:
    """Evaluate one high-momentum breakout candidate against all ``-high`` rules."""
    cfg = rules or HighFilterConfig()
    vetoes: List[str] = []

    day_chg = (
        round((spot / prev_close - 1.0) * 100.0, 2)
        if (prev_close is not None and prev_close > 0)
        else None
    )

    if rs_pct is None or rs_pct < cfg.rs_min_pct:
        vetoes.append(f"rs_below_90({rs_pct if rs_pct is not None else 'na'}<{cfg.rs_min_pct:.0f})")

    if trigger == "-" or not trigger:
        vetoes.append("no_breakout_trigger")
    elif cfg.require_daily_breakout and not ("DONCHIAN" in trigger or "PDH" in trigger):
        vetoes.append("orb_only_below_pdh")

    if traded_value_cr is not None and traded_value_cr < cfg.min_traded_value_cr:
        vetoes.append(f"low_spot_turnover({traded_value_cr:.1f}Cr<{cfg.min_traded_value_cr:.0f}Cr)")

    ltp_ctx = ltp or {}
    if cfg.block_bearish_coa and str(ltp_ctx.get("coa_regime") or "").upper() == "BEARISH":
        vetoes.append("bearish_coa_regime")
    if cfg.min_sector_rs_1d is not None and sector_rs_1d is not None and float(sector_rs_1d) < float(cfg.min_sector_rs_1d):
        vetoes.append(f"lagging_intraday_sector({float(sector_rs_1d):+.2f}%<{float(cfg.min_sector_rs_1d):+.1f}%)")
    if cfg.block_counter_index_tape:
        if index_intraday_side != 0 and index_intraday_side != 1:
            vetoes.append(f"counter_index_intraday(idx={index_intraday_side:+d})")
        if index_net_writer_bias is not None and index_net_writer_bias < 0:
            vetoes.append(f"counter_index_writer_bias({index_net_writer_bias:+d})")
    wall_flow = _derive_wall_flow(1, ltp_ctx)
    if cfg.require_call_short_covering and wall_flow != "CALL_SHORT_COVERING":
        vetoes.append(f"no_call_short_covering({wall_flow or 'NONE'})")

    res_k = ltp_ctx.get("res_strike")
    res_st = ltp_ctx.get("res_state")
    strong_dist: Optional[float] = None
    if res_k and res_st == "STRONG" and spot > 0:
        strong_dist = round((float(res_k) - spot) / spot * 100.0, 2)
        if 0.0 <= strong_dist < cfg.min_strong_wall_dist_pct:
            vetoes.append(f"strong_call_wall_near({strong_dist:.2f}%<{cfg.min_strong_wall_dist_pct:.1f}%)")

    opt = option or {}
    opt_ltp = opt.get("ltp")
    bid = opt.get("bid")
    ask = opt.get("ask")
    mid = opt.get("mid_price")
    spread = opt.get("spread_pct")
    diff_mid = opt.get("ltp_mid_diff_pct")
    opt_vol = int(opt.get("volume") or 0)
    opt_oi = int(opt.get("oi") or 0)
    atm_iv = opt.get("atm_iv")
    lot_size = opt.get("lot_size")
    iv_rv = round(float(atm_iv) / rv20_pct, 2) if (atm_iv and rv20_pct > 0) else None

    buy_limit: Optional[float] = None
    prem_stop: Optional[float] = None
    prem_tgt1: Optional[float] = None
    prem_tgt2: Optional[float] = None
    est_rt_cost_inr: Optional[float] = None
    cost_pct_of_prem: Optional[float] = None
    rec_lots: Optional[int] = None

    if not option:
        vetoes.append("no_option_quote")
    else:
        if opt_vol < cfg.min_option_volume:
            vetoes.append(f"low_option_volume({opt_vol}<{cfg.min_option_volume})")
        if opt_oi < cfg.min_option_oi:
            vetoes.append(f"low_option_oi({opt_oi}<{cfg.min_option_oi})")
        if bid is None or ask is None or bid <= 0 or ask <= bid:
            vetoes.append("no_live_bid_ask")
        elif diff_mid is not None and diff_mid > cfg.max_stale_mid_diff_pct:
            vetoes.append(f"stale_ltp_vs_mid({diff_mid:.1f}%>{cfg.max_stale_mid_diff_pct:.1f}%)")
        if spread is not None and float(spread) > cfg.max_spread_pct:
            vetoes.append(f"wide_option_spread({spread:.2f}%>{cfg.max_spread_pct:.2f}%)")
        if cfg.max_iv_rv_ratio is not None and iv_rv is not None and iv_rv > cfg.max_iv_rv_ratio:
            vetoes.append(f"iv_too_rich({iv_rv:.2f}>{cfg.max_iv_rv_ratio:.2f})")

        if opt_ltp and opt_ltp > 0:
            ref_px = mid if (mid and bid and ask and diff_mid is not None and diff_mid <= cfg.max_stale_mid_diff_pct) else float(opt_ltp)
            if ask and ask > 0 and bid and bid > 0:
                buy_limit = _round_tick(min(float(ask), 0.5 * (float(ref_px) + float(ask))), cfg.tick_size)
            else:
                buy_limit = _round_tick(float(opt_ltp), cfg.tick_size)
            prem_stop = _round_tick(max(cfg.tick_size, buy_limit * (1.0 - cfg.stop_pct)), cfg.tick_size)
            prem_tgt1 = _round_tick(buy_limit * cfg.target1_mult, cfg.tick_size)
            prem_tgt2 = _round_tick(buy_limit * cfg.target2_mult, cfg.tick_size)

            if lot_size and lot_size > 0:
                spread_pts = float(ask - bid) if (bid and ask and ask > bid) else 0.0
                ls_res = size_option_lots(
                    equity=cfg.capital,
                    entry_premium=buy_limit,
                    premium_stop_pct=cfg.stop_pct,
                    max_premium_pct=cfg.max_premium_pct,
                    risk_per_trade=cfg.risk_per_trade,
                    lot_size=int(lot_size),
                    spread_points=spread_pts,
                    tick_size=cfg.tick_size,
                    charges=cfg.charges,
                )
                rec_lots = int(ls_res.lots)
                est_rt_cost_inr = round(float(ls_res.est_rt_cost_inr), 2)
                cost_pct_of_prem = round(float(ls_res.cost_pct_of_prem), 2)
                if rec_lots <= 0:
                    vetoes.append(f"lot_exceeds_budget(lot={lot_size},prem={buy_limit * lot_size:.0f})")
                elif cost_pct_of_prem > cfg.max_cost_pct_of_prem:
                    vetoes.append(f"high_cost({cost_pct_of_prem:.2f}%>{cfg.max_cost_pct_of_prem:.1f}%)")

    approved = len(vetoes) == 0
    # Composite ranking score (high RS, high option vol, tight spread, cheap IV/RV, covering bonus)
    score = (
        (float(rs_pct or 0.0) - 80.0) * 2.0
        + (20.0 if wall_flow == "CALL_SHORT_COVERING" else 0.0)
        + min(float(opt_vol) / 500.0, 12.0)
        - (float(spread) * 3.0 if spread is not None else 10.0)
        - (max(0.0, float(iv_rv) - 0.85) * 15.0 if iv_rv is not None else 0.0)
        + (4.0 if sector_status == "LEADING" else 0.0)
    )

    return HighScanCandidate(
        symbol=symbol,
        as_of_ist=as_of_ist,
        spot=round(float(spot), 2),
        prev_close=round(float(prev_close), 2) if prev_close is not None else None,
        pdh=round(float(pdh), 2) if pdh is not None else None,
        day_chg_pct=day_chg,
        traded_value_cr=round(float(traded_value_cr), 1) if traded_value_cr is not None else None,
        rs_pct=round(float(rs_pct), 1) if rs_pct is not None else None,
        mom_125_5_pct=round(float(mom_125_5_pct), 1) if mom_125_5_pct is not None else None,
        trigger=trigger,
        donchian_20_high=round(float(donchian_20_high), 2) if donchian_20_high is not None else None,
        spot_stop=round(float(spot_stop), 2) if spot_stop is not None else None,
        action="BUY CE",
        expiry=expiry,
        dte=dte,
        strike=opt.get("strike"),
        option_type=opt.get("option_type"),
        option_ltp=opt_ltp,
        bid=bid,
        ask=ask,
        mid_price=mid,
        spread_pct=spread,
        ltp_mid_diff_pct=diff_mid,
        option_volume=opt_vol,
        option_oi=opt_oi,
        delta=opt.get("delta"),
        strike_iv=opt.get("strike_iv"),
        atm_iv=atm_iv,
        rv20=round(float(rv20_pct), 2),
        iv_rv_ratio=iv_rv,
        wall_flow=wall_flow,
        oi_pcr=ltp_ctx.get("oi_pcr"),
        vol_pcr=ltp_ctx.get("vol_pcr"),
        res_strike=res_k,
        res_state=res_st,
        strong_wall_dist_pct=strong_dist,
        coa_regime=ltp_ctx.get("coa_regime"),
        lot_size=lot_size,
        recommended_lots=rec_lots,
        est_rt_cost_inr=est_rt_cost_inr,
        cost_pct_of_prem=cost_pct_of_prem,
        opt_entry_limit=buy_limit,
        prem_stop=prem_stop,
        prem_target1=prem_tgt1,
        prem_target2=prem_tgt2,
        feed_health=feed_health,
        sector=sector,
        sector_status=sector_status,
        sector_rs_1d=round(float(sector_rs_1d), 2) if sector_rs_1d is not None else None,
        sector_rs_1w=sector_rs_1w,
        index_intraday_side=int(index_intraday_side),
        index_net_writer_bias=index_net_writer_bias,
        news_tag=news_tag,
        news_alert=news_alert,
        approved=approved,
        vetoes=tuple(vetoes),
        score=round(score, 2),
    )


def rank_high_candidates(candidates: Sequence[HighScanCandidate]) -> List[HighScanCandidate]:
    """Sort approved picks first, then fewest vetoes, then highest score."""
    return sorted(
        candidates,
        key=lambda c: (0 if c.approved else 1, len(c.vetoes), -c.score, c.symbol),
    )


def scan_high_momentum(
    cfg: AppConfig,
    symbols: Optional[Sequence[str]] = None,
    *,
    store: Optional[DataStore] = None,
    http: Optional[ChainHttp] = None,
    rules: Optional[HighFilterConfig] = None,
    source: Optional[str] = None,
    today: Optional[date] = None,
    now_ist: Optional[datetime] = None,
    use_cache: bool = False,
    chain_source: str = "auto",
    dhan_client: Optional[DhanChainAdapter] = None,
    lot_map: Optional[Mapping[str, int]] = None,
    nse_source: Any = None,
    max_workers: int = 8,
    sector_context: Optional[Mapping[str, Mapping[str, Any]]] = None,
    news_http: Optional[Any] = None,
    include_live_bar: bool = True,
    index_intraday_side: Optional[int] = None,
    index_net_writer_bias: Optional[int] = None,
) -> Tuple[List[HighScanCandidate], Dict[str, str]]:
    """Run the 2-stage ``-high`` option breakout scan across NSE F&O RS leaders."""
    rules = rules or HighFilterConfig()
    st = store or DataStore(cfg)
    http = http or ChainHttp()
    dhan = dhan_client if dhan_client is not None else (
        DhanChainAdapter() if chain_source.lower() in ("dhan", "auto") else None
    )
    now = now_ist or datetime.now(IST)
    as_of_date = today or now.date()

    mw_meta: Dict[str, Dict[str, Any]] = {}
    if symbols:
        target_syms = [str(s).replace(".NS", "").upper().strip() for s in symbols if str(s).strip()]
        explicit_mode = True
    else:
        explicit_mode = False
        try:
            nse_src = nse_source
            if nse_src is None and hasattr(st, "source"):
                nse_src = st.source("nse")
            if nse_src is not None and hasattr(nse_src, "market_watch"):
                for r in nse_src.market_watch("SECURITIES IN F&O") or []:
                    sym = str(r.get("symbol") or "").replace(".NS", "").upper().strip()
                    if not sym or str(r.get("series") or "EQ").upper() not in ("EQ", ""):
                        continue
                    mw_meta[sym] = {
                        "ltp": float(r["lastPrice"]) if r.get("lastPrice") else None,
                        "prev_close": float(r["previousClose"]) if r.get("previousClose") else None,
                        "traded_value_cr": float(r.get("totalTradedValue") or 0.0) / 1e7,
                    }
        except Exception as exc:  # noqa: BLE001
            log.debug("high scan F&O market_watch lookup failed (%s)", exc)

        if mw_meta:
            ranked_mw = sorted(
                mw_meta.keys(),
                key=lambda s: mw_meta[s].get("traded_value_cr") or 0.0,
                reverse=True,
            )
            limit = int(rules.top_fo) if rules.top_fo and rules.top_fo > 0 else len(ranked_mw)
            target_syms = ranked_mw[:limit]
        else:
            target_syms = [
                s for s in select_active_fo_symbols(
                    cfg, top_n=rules.top_fo, store=st, nse_source=nse_source, indices=(),
                )
            ]

    if not target_syms:
        return [], {}

    # Stage 0: Load 1Y daily bars across target F&O stocks to compute causal RS ranks
    start_str = (as_of_date - timedelta(days=365)).isoformat()
    bar_src = source or "yahoo_chart"
    daily_frames: Dict[str, pd.DataFrame] = {}
    errors: Dict[str, str] = {}

    def _load_daily(s: str) -> Tuple[str, Optional[pd.DataFrame], Optional[str]]:
        try:
            df = st.ohlcv(f"{s}.NS", "1d", start=start_str, use_cache=use_cache, source=bar_src)
            if df is None or df.empty or len(df) < 30:
                return s, None, f"insufficient_1d_bars({0 if df is None else len(df)})"
            return s, df, None
        except Exception as exc:  # noqa: BLE001
            return s, None, f"{type(exc).__name__}: {exc}"

    if max_workers > 1 and len(target_syms) > 2:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(target_syms))) as pool:
            for s, df, err in pool.map(_load_daily, target_syms):
                if err:
                    errors[s] = err
                elif df is not None:
                    daily_frames[s] = df
    else:
        for s in target_syms:
            _, df, err = _load_daily(s)
            if err:
                errors[s] = err
            elif df is not None:
                daily_frames[s] = df

    if not daily_frames:
        return [], errors

    # Compute cross-sectional causal RS rank (t-1 completed daily closes)
    completed_closes: Dict[str, pd.Series] = {}
    completed_frames: Dict[str, pd.DataFrame] = {}
    for s, df in daily_frames.items():
        comp = _trim_forming_daily_bar(df, now_ist=now, include_live_bar=False)
        completed_frames[s] = comp
        completed_closes[s] = comp["close"]

    close_mat = pd.DataFrame(completed_closes).sort_index()
    mom_raw = close_mat.shift(rules.rs_skip_days) / close_mat.shift(rules.rs_lookback_days) - 1.0
    if len(close_mat.columns) >= 3:
        rs_ranks = mom_raw.rank(axis=1, pct=True) * 100.0
        rs_row = rs_ranks.iloc[-1]
    else:
        rs_row = pd.Series(dtype="float64")
    mom_row = mom_raw.iloc[-1] * 100.0 if not mom_raw.empty else pd.Series(dtype="float64")

    # Stage 1: Evaluate RS >= 90% + Donchian/PDH/ORB breakout triggers (only fetch 5m for RS leaders)
    strat_orb = get("orb")({
        "session_tz": "Asia/Kolkata",
        "exit_tod": "15:25",
        "min_range_pct": 0.005,
        "confirm_close": rules.confirm_close,
        "allow_short": False,
    })

    eff_idx_side = int(index_intraday_side) if index_intraday_side is not None else 0
    if index_intraday_side is None and rules.block_counter_index_tape:
        try:
            idx_5m = st.ohlcv("^NSEI", "5m", use_cache=use_cache, source=source or "yahoo_chart")
            if idx_5m is not None and not idx_5m.empty:
                i_ist = idx_5m.index.tz_convert(IST) if idx_5m.index.tz is not None else idx_5m.index
                i_day = i_ist.normalize().max()
                i_today = idx_5m[i_ist.normalize() == i_day]
                if len(i_today) >= 4:
                    i_rhi = float(i_today["high"].iloc[:3].max())
                    i_rlo = float(i_today["low"].iloc[:3].min())
                    i_last = float(i_today["close"].iloc[-1])
                    eff_idx_side = 1 if i_last > i_rhi else (-1 if i_last < i_rlo else 0)
        except Exception as exc:  # noqa: BLE001
            log.debug("high scan index intraday side skipped (%s)", exc)

    survivors: List[Dict[str, Any]] = []
    for sym in target_syms:
        df1d_full = daily_frames.get(sym)
        df1d_comp = completed_frames.get(sym)
        if df1d_full is None or df1d_comp is None or len(df1d_comp) < 22:
            continue

        rs_val = (
            float(rs_row[sym])
            if (sym in rs_row and pd.notna(rs_row[sym]))
            else (95.0 if explicit_mode and len(daily_frames) < 3 else None)
        )
        mom_val = float(mom_row[sym]) if (sym in mom_row and pd.notna(mom_row[sym])) else None

        # Skip non-RS leaders early when scanning the broad F&O universe
        if not explicit_mode and (rs_val is None or rs_val < rules.rs_min_pct):
            continue

        meta = mw_meta.get(sym, {})
        tval_cr = meta.get("traded_value_cr")
        if not explicit_mode and tval_cr is not None and tval_cr < rules.min_traded_value_cr:
            continue

        pdh = float(df1d_comp["high"].iloc[-1])
        pdc = float(df1d_comp["close"].iloc[-1])
        don20_hi = float(df1d_comp["high"].iloc[-rules.donchian_period:].max())
        low10 = float(df1d_comp["low"].iloc[-10:].min())

        df5: Optional[pd.DataFrame] = None
        try:
            df5 = st.ohlcv(f"{sym}.NS", "5m", use_cache=use_cache, source=source or "nse")
        except Exception as exc:  # noqa: BLE001
            log.debug("%s 5m fetch failed in high scan (%s)", sym, exc)

        as_of_ist = now.strftime("%H:%M")
        spot = meta.get("ltp") or float(df1d_full["close"].iloc[-1])
        rv20_pct = 25.0
        orb_break = False
        or_low: Optional[float] = None

        if df5 is not None and not df5.empty:
            idx_ist = df5.index.tz_convert(IST) if df5.index.tz is not None else df5.index
            latest_day = idx_ist.normalize().max()
            dft = df5[idx_ist.normalize() == latest_day]
            if not dft.empty:
                spot = float(dft["close"].iloc[-1])
                as_of_ist = idx_ist[idx_ist.normalize() == latest_day][-1].strftime("%H:%M")
            try:
                rv_arr = causal_session_rv(df5, window_sessions=20)
                if len(rv_arr) and np.isfinite(rv_arr[-1]) and rv_arr[-1] > 0:
                    rv20_pct = float(rv_arr[-1] * 100.0)
            except Exception:  # noqa: BLE001
                pass
            if len(dft) >= 4:
                try:
                    sig_df = strat_orb.signals(df5, df1d_comp)
                    today_sig = sig_df[idx_ist.normalize() == latest_day]
                    if (today_sig["signal"] > 0).any() and spot > float(dft["high"].iloc[:3].max()):
                        orb_break = True
                        or_low = round(float(dft["low"].iloc[:3].min()), 2)
                except Exception:  # noqa: BLE001
                    pass
        else:
            rets = np.log(df1d_comp["close"] / df1d_comp["close"].shift(1)).dropna()
            if len(rets) >= 20:
                rv20_pct = float(rets.iloc[-20:].std() * np.sqrt(252.0) * 100.0)

        don_break = spot >= don20_hi
        pdh_break = spot > pdh and spot > pdc
        tags: List[str] = []
        if don_break:
            tags.append("DONCHIAN_20")
        if pdh_break:
            tags.append("PDH_BREAK")
        if orb_break:
            tags.append("ORB")
        trigger = "+".join(tags) if tags else "-"

        if not explicit_mode and trigger == "-":
            continue

        base_stop = max(low10, round(pdc * 0.96, 2))
        spot_stop = max(base_stop, or_low) if (orb_break and or_low is not None and 0 < or_low < spot) else base_stop

        survivors.append({
            "symbol": sym,
            "as_of_ist": as_of_ist,
            "spot": spot,
            "prev_close": pdc,
            "pdh": pdh,
            "traded_value_cr": tval_cr,
            "rs_pct": rs_val,
            "mom_125_5_pct": mom_val,
            "trigger": trigger,
            "donchian_20_high": don20_hi,
            "spot_stop": spot_stop,
            "rv20_pct": rv20_pct,
        })

    if not survivors:
        return [], errors

    # Optional sector context on survivors
    sec_ctx: Mapping[str, Mapping[str, Any]] = sector_context or {}
    if not sec_ctx and rules.include_sector_rs:
        try:
            from .sector import build_symbol_sector_context  # noqa: PLC0415

            nse_src = nse_source if nse_source is not None else (st.source("nse") if hasattr(st, "source") else None)
            sec_ctx, _ = build_symbol_sector_context(
                [s["symbol"] for s in survivors], st, nse_source=nse_src, use_cache=use_cache,
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("high scan sector context skipped (%s)", exc)

    # Stage 2: Fetch option chains & pick convex liquid Call contracts
    candidates: List[HighScanCandidate] = []
    for sv in survivors:
        sym = sv["symbol"]
        sec_info = sec_ctx.get(sym) or sec_ctx.get(sym.upper()) or {}
        expiry: Optional[str] = None
        dte: Optional[int] = None
        rec: Optional[Dict[str, Any]] = None
        try:
            expiry, dte, rec = _fetch_chain_with_fallback(
                sym, as_of_date=as_of_date, min_dte=rules.min_dte,
                http=http, dhan_client=dhan, chain_source=chain_source,
            )
        except Exception as exc:  # noqa: BLE001
            errors[sym] = f"chain: {exc}"

        ltp_ctx = ltp_features(rec) if rec else None
        feed_state = assess_chain_health(rec).state.value if rec else None
        opt_pick = (
            pick_convex_liquid_call(
                rec, sv["spot"], dte or rules.min_dte, sv["rv20_pct"] / 100.0,
                rules, symbol=sym, lot_map=lot_map,
            )
            if rec else None
        )

        cand = evaluate_high_candidate(
            symbol=sym,
            as_of_ist=sv["as_of_ist"],
            spot=sv["spot"],
            prev_close=sv["prev_close"],
            pdh=sv["pdh"],
            traded_value_cr=sv["traded_value_cr"],
            rs_pct=sv["rs_pct"],
            mom_125_5_pct=sv["mom_125_5_pct"],
            trigger=sv["trigger"],
            donchian_20_high=sv["donchian_20_high"],
            spot_stop=sv["spot_stop"],
            rv20_pct=sv["rv20_pct"],
            expiry=expiry,
            dte=dte,
            option=opt_pick,
            ltp=ltp_ctx,
            rules=rules,
            feed_health=feed_state,
            sector=sec_info.get("sector"),
            sector_status=sec_info.get("sector_status"),
            sector_rs_1d=sec_info.get("sector_rs_1d"),
            sector_rs_1w=sec_info.get("sector_rs_1w"),
            index_intraday_side=eff_idx_side,
            index_net_writer_bias=index_net_writer_bias,
        )
        if rules.include_news and (cand.approved or cand.wall_flow == "CALL_SHORT_COVERING"):
            try:
                from ..data.news import fetch_stock_news, summarize_news_catalysts  # noqa: PLC0415

                hl = fetch_stock_news(sym, days=7, limit=5, http=news_http)
                summ = summarize_news_catalysts(hl)
                if summ.top_tag or summ.alert:
                    cand = replace(cand, news_tag=summ.top_tag, news_alert=summ.alert)
            except Exception as exc:  # noqa: BLE001
                log.debug("%s news fetch failed in high scan (%s)", sym, exc)

        candidates.append(cand)

    return rank_high_candidates(candidates), errors
