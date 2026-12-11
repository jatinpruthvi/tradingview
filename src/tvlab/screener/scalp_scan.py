"""Phase-2/3 thin adapter & paper-testing scorecard for 30-min NSE option scalping.

Reuses ``options_scan.py`` (``_fetch_chain_with_fallback``, ``pick_option_contract``,
``evaluate_option_candidate`` with ``OptionFilterConfig.weak()``) and
``scalp_tradability.py`` (``estimate_30m_cost_hurdle``) instead of duplicating gates,
while adding closed-bar-only evaluation, per-(symbol, signal_bar) deduplication,
60-90s chain caching, NSE F&O ban + earnings blackout checks, and Phase-3 paper
readiness reporting.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

from ..backtest.option_costs import ChargesConfig
from ..config import REPO_ROOT, AppConfig
from ..data.dhan_chain import DhanChainAdapter
from ..data.fundamentals import fetch_fundamentals
from ..data.nse import NseSource
from ..data.option_chain import ChainHttp, features, load_panel, ltp_features
from ..data.store import DataStore
from ..execution.exit_manager import ExitPolicyConfig
from ..indicators.technical import atr, realised_vol, resample_ohlc
from ..strategy import get
from ..strategy.scalp import ScalpLifecycleConfig, session_vwap_or_twap
from .options_scan import (
    INDEX_YF_MAP,
    OptionFilterConfig,
    OptionScanCandidate,
    _fetch_chain_with_fallback,
    evaluate_option_candidate,
    pick_option_contract,
    select_active_fo_symbols,
)
from .scan_log import DEFAULT_SCAN_LOG
from .scalp_tradability import ScalpTradabilityConfig, estimate_30m_cost_hurdle

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

DEFAULT_INDEX_SCALP_PRESET = REPO_ROOT / "config" / "presets" / "indian_index_scalp_30m.yaml"
DEFAULT_STOCKS_SCALP_PRESET = REPO_ROOT / "config" / "presets" / "indian_stocks_scalp_30m.yaml"

_STRAT_PRIO: Dict[str, int] = {
    "scalp_bb_squeeze": 0,
    "scalp_vwap_pullback": 1,
    "scalp_orb_30m": 2,
    "scalp_sweep_reclaim": 3,
}


def exit_policy_from_scalp_preset(
    preset_path: Path = DEFAULT_STOCKS_SCALP_PRESET,
    *,
    mode_override: Optional[str] = None,
) -> ExitPolicyConfig:
    """Build ``ExitPolicyConfig`` guaranteeing the 30-min hard cap in live/paper."""
    raw = yaml.safe_load(Path(preset_path).read_text(encoding="utf-8")) or {}
    lc = ScalpLifecycleConfig.from_yaml(preset_path)
    ep = dict(raw.get("exit_policy") or {})
    mode = str(mode_override or ep.get("mode") or lc.mode or "dynamic")
    return ExitPolicyConfig(
        mode=mode,
        time_stop_min=float(ep.get("time_stop_min", lc.max_position_age_min)),
        orb_time_stop_min=float(ep.get("orb_time_stop_min", lc.max_position_age_min)),
        hard_time_stop=bool(ep.get("hard_time_stop", lc.hard_time_stop)),
        max_total_idea_age_min=float(ep.get("max_total_idea_age_min", lc.max_total_idea_age_min)),
        soft_time_stop_min=float(ep.get("soft_time_stop_min", lc.soft_time_stop_min or 15.0)),
        keep_hard_target_in_dynamic=bool(ep.get("keep_hard_target_in_dynamic", True)),
        failed_breakout_stop=bool(ep.get("failed_breakout_stop", False)),
        breakeven_at_gain_pct=float(ep.get("breakeven_at_gain_pct", 0.12)),
        breakeven_buffer_pct=float(ep.get("breakeven_buffer_pct", 0.02)),
        trail_after_gain_pct=float(ep.get("trail_after_gain_pct", 0.18)),
        trail_drawdown_pct=float(ep.get("trail_drawdown_pct", 0.08)),
        partial_tp_gain_pct=float(ep.get("partial_tp_gain_pct", 0.0)),
        partial_tp_fraction=float(ep.get("partial_tp_fraction", 0.50)),
        entry_timeout_min=float(ep.get("entry_timeout_min", lc.entry_timeout_min)),
        time_stop_min_gain_pct=0.0,
    )


@dataclass
class ScalpScanState:
    """Cross-poll state: per-(symbol, bar, strategy) dedup & short chain cache."""

    seen_signals: Set[Tuple[str, str, str]] = field(default_factory=set)
    chain_cache: Dict[Tuple[str, int], Tuple[float, Optional[str], Optional[int], Optional[Dict[str, Any]]]] = field(
        default_factory=dict
    )
    chain_cache_ttl_sec: float = 75.0
    ban_set: Optional[Set[str]] = None
    ban_status: str = "unchecked"
    ban_fetched_at: float = 0.0
    earnings_map: Dict[str, Optional[int]] = field(default_factory=dict)
    events_status: str = "unchecked"
    events_date: Optional[date] = None

    def get_chain(
        self, sym: str, min_dte: int, now_mono: Optional[float] = None
    ) -> Optional[Tuple[Optional[str], Optional[int], Optional[Dict[str, Any]]]]:
        ts = time.monotonic() if now_mono is None else now_mono
        rec = self.chain_cache.get((sym, int(min_dte)))
        if rec is None:
            return None
        cached_at, exp, dte, payload = rec
        if (ts - cached_at) > max(1.0, float(self.chain_cache_ttl_sec)):
            return None
        return exp, dte, payload

    def put_chain(
        self,
        sym: str,
        min_dte: int,
        exp: Optional[str],
        dte: Optional[int],
        payload: Optional[Dict[str, Any]],
        now_mono: Optional[float] = None,
    ) -> None:
        ts = time.monotonic() if now_mono is None else now_mono
        self.chain_cache[(sym, int(min_dte))] = (ts, exp, dte, payload)


@dataclass(frozen=True)
class ScalpScanConfig:
    """Configuration for ``scan_live_scalp``."""

    profile: str = "all"  # "index" | "stocks" | "all"
    top_fo: int = 100
    bar_minutes: int = 5
    closed_bars_only: bool = True
    deduplicate: bool = True
    min_edge_cost_mult: float = 2.0
    include_events: bool = True
    earnings_blackout_days: int = 2
    max_iv_pctile: Optional[float] = None
    tradable_whitelist: Optional[Set[str]] = None
    index_preset_path: Path = DEFAULT_INDEX_SCALP_PRESET
    stocks_preset_path: Path = DEFAULT_STOCKS_SCALP_PRESET


@dataclass(frozen=True)
class ScalpScanResult:
    """Consolidated live scalp scan response with extra analytics metadata."""

    candidates: Tuple[OptionScanCandidate, ...]
    meta_by_key: Dict[Tuple[str, str, str], Dict[str, Any]]
    errors: Dict[str, str]
    ban_status: str
    events_status: str
    symbols_scanned: int
    as_of_ist: str


def fetch_nse_fo_ban_set(http: Optional[ChainHttp] = None) -> Tuple[Set[str], str]:
    """Fetch current NSE F&O ban-period symbols; fail open visibly if unavailable."""
    client = http or ChainHttp(timeout=10.0)
    try:
        payload = client.get_json("https://www.nseindia.com/api/fo-secban", timeout=10.0)
        syms: Set[str] = set()
        if isinstance(payload, dict):
            raw_list = payload.get("securities") or payload.get("data") or payload.get("symbols") or []
        elif isinstance(payload, list):
            raw_list = payload
        else:
            raw_list = []
        for item in raw_list:
            if isinstance(item, str):
                s = item.replace(".NS", "").upper().strip()
                if s:
                    syms.add(s)
            elif isinstance(item, Mapping):
                s = str(item.get("symbol") or item.get("SYMBOL") or "").replace(".NS", "").upper().strip()
                if s:
                    syms.add(s)
        return syms, "ok"
    except Exception as exc:  # noqa: BLE001
        log.debug("NSE F&O ban fetch unavailable (%s)", exc)
        return set(), "unavailable"


def fetch_earnings_blackout_map(
    symbols: Sequence[str],
    *,
    as_of_date: date,
    blackout_days: int = 2,
    nse_source: Optional[NseSource] = None,
) -> Tuple[Dict[str, Optional[int]], str]:
    """Map NSE symbols to days-until-earnings using ``fetch_fundamentals``."""
    stock_syms = [f"{s.upper()}.NS" for s in symbols if s.upper() not in INDEX_YF_MAP]
    if not stock_syms:
        return {}, "ok"
    try:
        snaps = fetch_fundamentals(
            stock_syms,
            market="indian_equities",
            max_symbols=max(len(stock_syms), 50),
            nse_fallback=True,
            nse_source=nse_source,
        )
        out: Dict[str, Optional[int]] = {}
        for raw_sym, snap in (snaps or {}).items():
            clean = str(getattr(snap, "symbol", raw_sym)).replace(".NS", "").upper().strip()
            ne = getattr(snap, "next_earnings", None)
            if ne is not None:
                try:
                    d_ne = ne.date() if isinstance(ne, datetime) else pd.Timestamp(ne).date()
                    out[clean] = int((d_ne - as_of_date).days)
                except Exception:
                    out[clean] = None
            else:
                out[clean] = None
        return out, "ok"
    except Exception as exc:  # noqa: BLE001
        log.debug("earnings blackout lookup unavailable (%s)", exc)
        return {}, "unavailable"


def _closed_bars_slice(df: pd.DataFrame, now_ist: datetime, bar_minutes: int) -> pd.DataFrame:
    if df.empty:
        return df
    idx = df.index.tz_convert(IST) if df.index.tz is not None else df.index.tz_localize(IST)
    bar_closes = idx + pd.Timedelta(minutes=max(1, int(bar_minutes)))
    mask = bar_closes <= pd.Timestamp(now_ist)
    return df.loc[mask]


def _strategy_params_for(strat_cls: Any, s_name: str, cfg_map: Mapping[str, Any]) -> Dict[str, Any]:
    valid = set(getattr(strat_cls, "defaults", {}).keys())
    out: Dict[str, Any] = {
        k: v for k, v in cfg_map.items() if (not isinstance(v, Mapping)) and k in valid
    }
    sub = cfg_map.get(s_name)
    if isinstance(sub, Mapping):
        for k, v in sub.items():
            if k in valid:
                out[k] = v
    return out


def scan_live_scalp(
    cfg: AppConfig,
    symbols: Optional[Sequence[str]] = None,
    *,
    scan_cfg: Optional[ScalpScanConfig] = None,
    store: Optional[DataStore] = None,
    http: Optional[ChainHttp] = None,
    dhan_client: Optional[DhanChainAdapter] = None,
    nse_source: Optional[NseSource] = None,
    state: Optional[ScalpScanState] = None,
    chain_source: str = "auto",
    use_cache: bool = False,
    now_ist: Optional[datetime] = None,
    capital: float = 200_000.0,
    max_workers: int = 8,
    chain_panel: Optional[pd.DataFrame] = None,
    ban_fetcher: Optional[Callable[[], Tuple[Set[str], str]]] = None,
    earnings_fetcher: Optional[Callable[[Sequence[str], date], Tuple[Dict[str, Optional[int]], str]]] = None,
) -> ScalpScanResult:
    """Run closed-bar 30m scalp evaluation + ``options_scan`` veto stack across F&O/indices."""
    scfg = scan_cfg or ScalpScanConfig()
    st = store or DataStore(cfg)
    c_http = http or ChainHttp()
    dhan = dhan_client if dhan_client is not None else (
        DhanChainAdapter() if chain_source.lower() in ("dhan", "auto") else None
    )
    now_dt = now_ist or datetime.now(IST)
    today_ist = now_dt.date()
    stamp_ist = now_dt.strftime("%Y-%m-%d %H:%M IST")
    run_state = state or ScalpScanState()

    idx_raw = yaml.safe_load(scfg.index_preset_path.read_text(encoding="utf-8")) or {}
    stk_raw = yaml.safe_load(scfg.stocks_preset_path.read_text(encoding="utf-8")) or {}
    idx_lc = ScalpLifecycleConfig.from_yaml(scfg.index_preset_path)
    stk_lc = ScalpLifecycleConfig.from_yaml(scfg.stocks_preset_path)

    profile = scfg.profile.lower().strip()
    if symbols is not None:
        sym_list = [str(s).replace(".NS", "").upper().strip() for s in symbols if str(s).strip()]
    else:
        idx_syms: Tuple[str, ...] = ("NIFTY", "BANKNIFTY") if profile in ("index", "all") else ()
        fo_n = scfg.top_fo if profile in ("stocks", "all") else 0
        sym_list = select_active_fo_symbols(cfg, top_n=fo_n, store=st, nse_source=nse_source, indices=idx_syms)
        if profile == "index":
            sym_list = list(idx_syms)

    if scfg.tradable_whitelist is not None:
        wl = {s.upper() for s in scfg.tradable_whitelist}
        sym_list = [s for s in sym_list if s in wl]

    if scfg.max_iv_pctile is not None and chain_panel is None:
        try:
            chain_panel = load_panel(REPO_ROOT / "data" / "option_chain" / "chain_features.parquet")
        except Exception:
            chain_panel = None

    # Refresh F&O ban & earnings once per poll/day cleanly
    if run_state.ban_set is None or (time.monotonic() - run_state.ban_fetched_at) > 900.0:
        b_set, b_stat = ban_fetcher() if ban_fetcher is not None else fetch_nse_fo_ban_set(c_http)
        run_state.ban_set = b_set
        run_state.ban_status = b_stat
        run_state.ban_fetched_at = time.monotonic()

    if scfg.include_events and (run_state.events_date != today_ist):
        e_map, e_stat = (
            earnings_fetcher(sym_list, today_ist)
            if earnings_fetcher is not None
            else fetch_earnings_blackout_map(
                sym_list, as_of_date=today_ist, blackout_days=scfg.earnings_blackout_days, nse_source=nse_source,
            )
        )
        run_state.earnings_map = e_map
        run_state.events_status = e_stat
        run_state.events_date = today_ist

    # Stage 1: fetch 5m bars & evaluate closed-bar scalp triggers
    errors: Dict[str, str] = {}
    stage1_hits: List[Dict[str, Any]] = []
    idx_intraday_side = 0

    def _stage1_one(sym: str) -> Tuple[Optional[List[Dict[str, Any]]], Optional[int], Optional[str]]:
        is_idx = sym in INDEX_YF_MAP
        yf_sym = INDEX_YF_MAP.get(sym, f"{sym}.NS")
        bar_src = "yahoo_chart" if is_idx else "nse"
        try:
            raw_df5 = st.ohlcv(yf_sym, "5m", use_cache=use_cache, source=bar_src)
        except Exception as exc:  # noqa: BLE001
            return None, None, f"{sym}: {type(exc).__name__}: {exc}"
        if raw_df5 is None or raw_df5.empty or len(raw_df5) < 35:
            return None, None, f"{sym}: insufficient 5m bars"

        df5 = _closed_bars_slice(raw_df5, now_dt, scfg.bar_minutes) if scfg.closed_bars_only else raw_df5
        if len(df5) < 35:
            return None, None, f"{sym}: insufficient closed bars"

        idx_ist = df5.index.tz_convert(IST) if df5.index.tz is not None else df5.index.tz_localize(IST)
        if idx_ist[-1].date() != today_ist:
            return [], 0, None

        df1h = resample_ohlc(df5, "1h")
        rv_s = realised_vol(df1h, 20) if len(df1h) >= 22 else pd.Series(dtype=float)
        rv20_pct = float(rv_s.iloc[-1] * 100.0) if (not rv_s.empty and np.isfinite(rv_s.iloc[-1])) else 18.0
        atr_s = atr(df5, 14)
        atr_val = float(atr_s.iloc[-1]) if np.isfinite(atr_s.iloc[-1]) else 0.0
        spot_last = float(df5["close"].iloc[-1])
        _, mode_s = session_vwap_or_twap(df5)
        vwap_mode = str(mode_s.iloc[-1]) if not mode_s.empty else "twap"

        # Compute opening range of today strictly for OptionScanCandidate fields
        today_df = df5[idx_ist.date == today_ist]
        or_lo = float(today_df["low"].iloc[:3].min()) if len(today_df) >= 3 else float(df5["low"].iloc[-1])
        or_hi = float(today_df["high"].iloc[:3].max()) if len(today_df) >= 3 else float(df5["high"].iloc[-1])
        nifty_dir = (1 if spot_last > or_hi else (-1 if spot_last < or_lo else 0)) if sym == "NIFTY" else None

        p_raw = idx_raw if is_idx else stk_raw
        lc = idx_lc if is_idx else stk_lc
        strat_names = list((p_raw.get("tournament") or {}).get("strategies") or [])
        s_params_cfg = dict(p_raw.get("strategy_params") or {})
        entry_styles = dict((p_raw.get("tournament") or {}).get("entry_styles") or {})

        ttl_bars = max(1, int(lc.signal_ttl_bars))
        tail_n = min(ttl_bars, len(df5))
        hits: List[Dict[str, Any]] = []
        for s_name in strat_names:
            strat_cls = get(s_name)
            kwargs = _strategy_params_for(strat_cls, s_name, s_params_cfg)
            sig_df = strat_cls(kwargs or None).signals(df5, df1h)
            sig_tail = sig_df.iloc[-tail_n:]
            idx_tail = idx_ist[-tail_n:]
            nz_pos = np.flatnonzero(sig_tail["signal"].fillna(0.0).to_numpy() != 0.0)
            if len(nz_pos) == 0:
                continue
            pos_i = int(nz_pos[-1])
            sig_ts = idx_tail[pos_i]
            # Wall-clock staleness guard: never emit signals from stale cached bars
            bar_close_dt = sig_ts.to_pydatetime() + timedelta(minutes=max(1, int(scfg.bar_minutes)))
            close_age_min = (now_dt - bar_close_dt).total_seconds() / 60.0
            max_sig_age = float(lc.signal_ttl_bars) * float(scfg.bar_minutes)
            if close_age_min > max_sig_age:
                continue
            sig_bar_hhmm = sig_ts.strftime("%H:%M")
            row = sig_tail.iloc[pos_i]
            side = int(row["signal"])
            dedup_key = (sym, sig_bar_hhmm, s_name)
            if scfg.deduplicate and dedup_key in run_state.seen_signals:
                continue
            hits.append({
                "symbol": sym,
                "is_idx": is_idx,
                "strategy": s_name,
                "entry_style": entry_styles.get(s_name, "market"),
                "tag": str(row.get("tag") or s_name.upper()),
                "side": side,
                "sig_hhmm": sig_bar_hhmm,
                "sig_ts_iso": sig_ts.isoformat(),
                "as_of_ist": idx_ist[-1].strftime("%H:%M"),
                "spot": spot_last,
                "or_low": or_lo,
                "or_high": or_hi,
                "breakout_level": float(df5["close"].iloc[-tail_n + pos_i]),
                "underlying_stop": float(row["stop"]),
                "rv20_pct": rv20_pct,
                "atr_5m": atr_val,
                "atr_pct": (atr_val / spot_last * 100.0) if spot_last > 0 else 0.0,
                "vwap_mode": vwap_mode,
                "lifecycle": lc,
                "preset_raw": p_raw,
            })
        return hits, nifty_dir, None

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futs = {pool.submit(_stage1_one, s): s for s in sym_list}
        for fut in as_completed(futs):
            sym = futs[fut]
            hits, nifty_d, err = fut.result()
            if err:
                errors[sym] = err
                continue
            if nifty_d is not None:
                idx_intraday_side = nifty_d
            if hits:
                stage1_hits.extend(hits)

    # Fetch live NIFTY index writer bias once if any equity hits exist
    idx_net_writer_bias: Optional[int] = None
    if any(not h["is_idx"] for h in stage1_hits):
        try:
            cached_n = run_state.get_chain("NIFTY", 1)
            if cached_n is None:
                exp_n, dte_n, rec_n = _fetch_chain_with_fallback(
                    "NIFTY", as_of_date=today_ist, min_dte=1,
                    http=c_http, dhan_client=dhan, chain_source=chain_source,
                )
                run_state.put_chain("NIFTY", 1, exp_n, dte_n, rec_n)
            else:
                _, _, rec_n = cached_n
            if rec_n:
                idx_net_writer_bias = ltp_features(rec_n).get("net_writer_bias")
        except Exception:
            idx_net_writer_bias = None

    # Deduplicate chain fetches by unique (symbol, min_dte) across hits
    weak_base = OptionFilterConfig.weak(capital=capital)
    need_chains = list({(h["symbol"], 1 if h["is_idx"] else weak_base.min_dte_stock) for h in stage1_hits})
    chain_map: Dict[Tuple[str, int], Tuple[Optional[str], Optional[int], Optional[Dict[str, Any]]]] = {}

    def _fetch_hit_chain(pair: Tuple[str, int]):
        sym, md = pair
        c_hit = run_state.get_chain(sym, md)
        if c_hit is not None:
            return pair, c_hit
        exp, dte, rec = _fetch_chain_with_fallback(
            sym, as_of_date=today_ist, min_dte=md, http=c_http, dhan_client=dhan, chain_source=chain_source,
        )
        run_state.put_chain(sym, md, exp, dte, rec)
        return pair, (exp, dte, rec)

    if need_chains:
        with ThreadPoolExecutor(max_workers=min(6, len(need_chains))) as pool:
            for pair, res_c in pool.map(_fetch_hit_chain, need_chains):
                chain_map[pair] = res_c

    # Stage 2: reuse evaluate_option_candidate + Phase-0 cost hurdle + ban/earnings gates
    candidates: List[OptionScanCandidate] = []
    meta_by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    charges = ChargesConfig()

    for h in stage1_hits:
        sym = h["symbol"]
        is_idx = h["is_idx"]
        md = 1 if is_idx else weak_base.min_dte_stock
        exp, dte, rec = chain_map.get((sym, md), (None, None, None))
        lc: ScalpLifecycleConfig = h["lifecycle"]
        p_raw = h["preset_raw"]
        ep = dict(p_raw.get("exit_policy") or {})
        t_cfg = dict(p_raw.get("tournament") or {})

        # Resolve target_delta, SL, TP from preset cleanly
        td = float((t_cfg.get("target_deltas") or [0.60])[-1])
        sl_frac = float((t_cfg.get("sl_grid") or [0.20])[0])
        tp_list = [x for x in (t_cfg.get("tp_grid") or [1.25]) if x is not None]
        tp_mult = float(tp_list[0]) if tp_list else 1.25

        rules = OptionFilterConfig.weak(
            capital=capital,
            risk_per_trade=float((p_raw.get("risk") or {}).get("risk_per_trade", 0.02)),
            max_premium_pct=float((p_raw.get("risk") or {}).get("max_premium_pct", 0.25)),
            max_scan_tod=lc.no_entry_after_ist,
            max_entry_tod=lc.no_entry_after_ist,
            min_rv20_pct=None,
            max_rv20_pct_index=None,
            require_htf_alignment=False,
            include_delivery=False,
            include_sector_rs=False,
            include_news=False,
            min_dte_index=1,
            min_dte_stock=weak_base.min_dte_stock,
            max_iv_rv_ratio=float(t_cfg.get("iv_rv_markup", 1.05)),
            max_iv_pctile=scfg.max_iv_pctile,
            target_delta=td,
            premium_stop_pct=sl_frac,
            premium_target_mult=tp_mult,
            block_opposing_coa=True,
            block_counter_index_tape=True,
        )

        opt_picked = None
        ltp_f: Dict[str, Any] = {}
        eff_spot = h["spot"]
        if rec:
            feats = features(rec)
            ltp_f = ltp_features(rec)
            eff_spot = float(feats.get("spot") or h["spot"])
            min_vol, min_oi, max_spr = rules.effective_liquidity_floors(is_idx)
            opt_picked = pick_option_contract(
                rec,
                eff_spot,
                int(dte or md),
                h["rv20_pct"] / 100.0,
                h["side"],
                target_delta=td,
                symbol=sym,
                prefer_liquid=True,
                min_volume=min_vol,
                min_oi=min_oi,
                max_spread_pct=max_spr,
            )

        setup_lbl = f"SCALP_{h['tag']}"
        cand = evaluate_option_candidate(
            symbol=sym,
            as_of_ist=h["as_of_ist"],
            spot=eff_spot,
            or_low=h["or_low"],
            or_high=h["or_high"],
            side=h["side"],
            orb_time=h["sig_hhmm"],
            breakout_level=h["breakout_level"],
            underlying_stop=h["underlying_stop"],
            cur_r=None,
            stopped=False,
            htf_trend=h["side"],
            index_htf_trend=0,
            rv20_pct=h["rv20_pct"],
            expiry=exp,
            dte=dte,
            option=opt_picked,
            ltp=ltp_f,
            rules=rules,
            setup=setup_lbl,
            index_net_writer_bias=idx_net_writer_bias,
            index_intraday_side=idx_intraday_side,
            chain_panel=chain_panel,
            as_of=today_ist,
            sector=(p_raw.get("sector_map") or {}).get(sym),
        )

        extra_vetoes = list(cand.vetoes)
        if run_state.ban_set and sym in run_state.ban_set:
            extra_vetoes.append("nse_fo_ban")
        dte_earn = run_state.earnings_map.get(sym)
        if scfg.include_events and dte_earn is not None and -1 <= int(dte_earn) <= scfg.earnings_blackout_days:
            extra_vetoes.append(f"earnings_blackout({dte_earn}d)")

        hurdle_info: Dict[str, float] = {"hurdle_ratio": 0.0, "exp_prem_move": 0.0, "rt_cost_unit": 0.0}
        if opt_picked and opt_picked.get("ltp") and opt_picked.get("strike"):
            spr_val = float(opt_picked.get("spread_pct") or 0.0)
            iv_f = float(opt_picked.get("strike_iv") or opt_picked.get("atm_iv") or h["rv20_pct"]) / 100.0
            hurdle_info = estimate_30m_cost_hurdle(
                spot=eff_spot,
                atr_5m=h["atr_5m"],
                option_ltp=float(opt_picked["ltp"]),
                strike=float(opt_picked["strike"]),
                dte=float(dte or md),
                iv_frac=iv_f,
                delta=abs(float(opt_picked.get("delta") or td)),
                spread_pct=spr_val,
                lot_size=opt_picked.get("lot_size"),
                hold_min=float(lc.max_position_age_min),
                bar_minutes=float(scfg.bar_minutes),
                side=h["side"],
                charges=charges,
            )
            if hurdle_info["hurdle_ratio"] < scfg.min_edge_cost_mult:
                extra_vetoes.append(
                    f"low_cost_hurdle({hurdle_info['hurdle_ratio']:.2f}<{scfg.min_edge_cost_mult:.1f})"
                )

        if len(extra_vetoes) != len(cand.vetoes):
            cand = OptionScanCandidate(**{
                **asdict(cand),
                "approved": False,
                "vetoes": tuple(extra_vetoes),
                "score": round(-float(len(extra_vetoes)), 3),
            })

        candidates.append(cand)
        meta_by_key[(sym, setup_lbl, h["sig_hhmm"])] = {
            "strategy": h["strategy"],
            "entry_style": h["entry_style"],
            "vwap_mode": h["vwap_mode"],
            "atr_pct": round(h["atr_pct"], 4),
            "sig_ts_iso": h["sig_ts_iso"],
            "hurdle_ratio": hurdle_info["hurdle_ratio"],
            "exp_prem_move": hurdle_info["exp_prem_move"],
            "rt_cost_unit": hurdle_info["rt_cost_unit"],
            "exit_policy": {
                "mode": ep.get("mode", "dynamic"),
                "time_stop_min": lc.max_position_age_min,
                "hard_time_stop": lc.hard_time_stop,
                "max_total_idea_age_min": lc.max_total_idea_age_min,
                "entry_timeout_min": lc.entry_timeout_min,
            },
        }
        if scfg.deduplicate:
            run_state.seen_signals.add((sym, h["sig_hhmm"], h["strategy"]))

    candidates.sort(
        key=lambda c: (
            0 if c.approved else 1,
            _STRAT_PRIO.get(meta_by_key.get((c.symbol, c.setup, c.orb_time or ""), {}).get("strategy", ""), 9),
            -float(c.score),
            c.symbol,
        )
    )
    return ScalpScanResult(
        candidates=tuple(candidates),
        meta_by_key=meta_by_key,
        errors=errors,
        ban_status=run_state.ban_status,
        events_status=run_state.events_status,
        symbols_scanned=len(sym_list),
        as_of_ist=stamp_ist,
    )


def summarize_scalp_paper_readiness(
    *,
    scan_log_path: Path = DEFAULT_SCAN_LOG,
    sandbox_db_path: Optional[Path] = None,
    live_trades_path: Optional[Path] = None,
    strategy_prefix: Optional[str] = None,
    min_sessions: int = 10,
    min_trades: int = 20,
) -> Dict[str, Any]:
    """Summarize Phase-3 paper-test logs & trades for ``SCALP`` readiness."""
    from ..execution.report import _parse_ts, build_scanner_report

    rows: List[Dict[str, Any]] = []
    if Path(scan_log_path).exists():
        for line in Path(scan_log_path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            tier = str(rec.get("tier") or "").upper()
            setup = str(rec.get("setup") or "").upper()
            if tier == "SCALP" or setup.startswith("SCALP_"):
                rows.append(rec)

    veto_counts: Dict[str, int] = {}
    setup_counts: Dict[str, Dict[str, int]] = {}
    coa_counts: Dict[str, int] = {}
    scan_sessions: Set[str] = set()
    for r in rows:
        sess = str(r.get("session") or "")
        if sess:
            scan_sessions.add(sess)
        stp = str(r.get("setup") or "UNKNOWN")
        sc = setup_counts.setdefault(stp, {"total": 0, "approved": 0, "vetoed": 0})
        sc["total"] += 1
        if r.get("approved"):
            sc["approved"] += 1
        else:
            sc["vetoed"] += 1
        coa = str(r.get("coa_regime") or "UNKNOWN")
        coa_counts[coa] = coa_counts.get(coa, 0) + 1
        for v in (r.get("vetoes") or []):
            key = str(v).split("(", 1)[0]
            veto_counts[key] = veto_counts.get(key, 0) + 1

    # Pull closed paper trades from OpenAlgo sandbox + archive filtered to SCALP tier
    rep = build_scanner_report(
        db_path=sandbox_db_path,
        live_trades_path=live_trades_path,
        scan_log_path=scan_log_path,
        strategy_prefix=strategy_prefix,
    )
    scalp_closed = [
        ct for ct in rep.closed_trades
        if "SCALP" in str(ct.tier).upper() or "SCALP" in str(ct.strategy).upper()
    ]
    trade_sessions: Set[str] = set()
    hold_mins: List[float] = []
    pnls: List[float] = []
    for ct in scalp_closed:
        pnls.append(float(ct.net_pnl))
        t_in = _parse_ts(ct.entry_ts)
        t_out = _parse_ts(ct.exit_ts)
        if t_in is not None and t_out is not None:
            hold_mins.append(max(0.0, (t_out - t_in).total_seconds() / 60.0))
        if t_out is not None:
            trade_sessions.add(t_out.date().isoformat())
        elif ct.exit_ts:
            trade_sessions.add(str(ct.exit_ts)[:10])

    all_sessions = scan_sessions | trade_sessions
    n_trades = len(scalp_closed)
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    pf = (sum(wins) / abs(sum(losses))) if losses else (99.0 if wins else 0.0)
    win_rate = (len(wins) / n_trades * 100.0) if n_trades else 0.0
    med_hold = float(np.median(hold_mins)) if hold_mins else 0.0
    max_hold = float(max(hold_mins)) if hold_mins else 0.0
    within_30m_pct = (
        float(sum(1 for h in hold_mins if h <= 35.0) / len(hold_mins) * 100.0)
        if hold_mins else 0.0
    )

    ready = bool(
        len(all_sessions) >= int(min_sessions)
        and n_trades >= int(min_trades)
        and pf >= 1.15
        and sum(pnls) > 0.0
        and med_hold <= 30.0
    )

    return {
        "phase3_ready": ready,
        "sessions_observed": len(all_sessions),
        "min_sessions_required": int(min_sessions),
        "logged_signals": len(rows),
        "approved_signals": sum(1 for r in rows if r.get("approved")),
        "closed_trades": n_trades,
        "min_trades_required": int(min_trades),
        "win_rate": round(win_rate, 2),
        "profit_factor": round(float(pf), 3),
        "net_pnl_inr": round(float(sum(pnls)), 2),
        "median_hold_min": round(med_hold, 1),
        "max_hold_min": round(max_hold, 1),
        "within_35m_cap_pct": round(within_30m_pct, 1),
        "setup_breakdown": setup_counts,
        "coa_distribution": coa_counts,
        "top_vetoes": dict(sorted(veto_counts.items(), key=lambda kv: -kv[1])[:10]),
    }
