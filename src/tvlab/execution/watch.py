"""Rate-safe continuous paper-trading watcher loop (09:15-15:30 IST).

Why this exists
---------------
Running a fresh one-shot ``tvlab paper scan-trade --top-fo 100`` every 60
seconds hits Yahoo ``v8/finance/chart`` ~210 times per minute (~78,750/day) plus
sector charts and NSE endpoints, quickly triggering HTTP ``429``/``403`` blocks.

:class:`PaperWatchSession` eliminates >95% of those calls inside one long-lived
process:

1. **Daily / 15-min caching:** Resolves the active F&O list, NSE holidays,
   daily ``1d`` bars (HTF / RV20 / RS / PDH), and Sector RS once per session
   (refreshed every ``sector_refresh_sec``), never every 60s.
2. **Batch Stage-1 pre-screen:** Polls live prices once per cycle using batch
   Fyers quotes (50 symbols/call) or Yahoo ``v7/finance/spark`` (20 symbols/call).
   Full ``5m`` bars and option chains are fetched *only* for symbols crossing
   their Opening Range or PDH trigger (plus indices), or on initial warmup.
3. **Session & Analyzer safety:** Waits for the 09:15-09:30 IST opening range
   before entering, respects ``last_entry_hhmm`` (15:00 IST), optionally closes
   open MIS Analyzer positions at ``squareoff_hhmm`` (15:15 IST), caps daily
   orders, and keeps duplicate-order protection enabled.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time as dtime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd

from ..config import AppConfig
from ..data.dhan_chain import DhanChainAdapter
from ..data.nse import IST, NseSource, YahooChartSource
from ..data.option_chain import ChainHttp
from ..data.store import DataStore
from ..screener.global_scan import _CachedChainHttp, _SharedBarStore, _SharedNseSource
from ..screener.options_scan import (
    DEFAULT_INDEX_SCAN_SYMBOLS,
    INDEX_YF_MAP,
    OptionFilterConfig,
    scan_live_options,
    select_active_fo_symbols,
)
from ..screener.scan_log import append_scan_log
from .exit_manager import (
    ExitPolicyConfig,
    PositionExitManager,
    parse_exit_modes,
)
from .openalgo import (
    OpenAlgoClient,
    OpenAlgoError,
    OpenAlgoOrderRequest,
    execute_paper_orders,
    order_from_option_candidate,
)

log = logging.getLogger(__name__)


def _parse_hhmm(hhmm: str) -> dtime:
    hh, mm = str(hhmm).strip().split(":", 1)
    return dtime(int(hh), int(mm))


class _DailyCachedStore:
    """Proxy over ``DataStore`` returning in-memory cached ``1d`` bars in 0 HTTP calls."""

    def __init__(self, inner: Any, daily_cache: Dict[str, pd.DataFrame]) -> None:
        self._inner = inner
        self._daily_cache = daily_cache

    def ohlcv(self, symbol: str, timeframe: str = "1d", **kwargs: Any) -> pd.DataFrame:
        if timeframe == "1d" and symbol in self._daily_cache:
            return self._daily_cache[symbol]
        df = self._inner.ohlcv(symbol, timeframe, **kwargs)
        if timeframe == "1d" and df is not None and not df.empty:
            self._daily_cache[symbol] = df
        return df

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@dataclass(frozen=True)
class WatchConfig:
    """Configuration for ``PaperWatchSession`` / ``tvlab paper watch``."""

    interval_sec: int = 60
    top_fo: int = 100
    tier: str = "weak"                 # "strong" | "weak" | "high" | "both" | "all"
    product: str = "MIS"               # "MIS" | "NRML"
    pricetype: str = "LIMIT"           # "LIMIT" | "MARKET"
    capital: float = 100_000.0
    max_orders_per_day: int = 5
    max_orders_per_cycle: int = 2
    chain_source: str = "auto"         # "auto" | "nse" | "dhan"
    session_start_hhmm: str = "09:30"  # wait for 3x5m opening range to close
    last_entry_hhmm: str = "15:00"
    squareoff_hhmm: str = "15:15"
    market_close_hhmm: str = "15:30"
    auto_execute: bool = False         # dry-run suggestions unless True (--execute)
    auto_close_eod: bool = True
    force_global_squareoff: bool = False  # allow OpenAlgo /closeposition (whole account)
    enable_analyzer: bool = False
    allow_duplicate: bool = False
    include_sector_rs: bool = True
    include_news: bool = True
    include_delivery: bool = True
    use_batch_prefilter: bool = True
    sector_refresh_sec: int = 900
    or_margin_pct: float = 0.0015      # probe 5m chart within 0.15% of OR/PDH trigger
    scan_log_path: Optional[str | Path] = None
    exit_mode: str = "dynamic"         # "dynamic" | "static" | "off" | "ab" | "dynamic,static,off"
    tag_exit_mode: Optional[bool] = None
    exit_policy: Optional[ExitPolicyConfig] = None
    exit_state_path: Optional[str | Path] = None
    live_trades_path: Optional[str | Path] = None


@dataclass(frozen=True)
class WatchCycleResult:
    """Summary of one watcher iteration."""

    timestamp_ist: str
    state: str                         # "WAIT_OR" | "SCANNED" | "NO_NEW_ENTRIES" | "EOD_CLOSED" | "MARKET_CLOSED" | "DAILY_CAP_REACHED"
    triggered_symbols: Tuple[str, ...] = ()
    approved_symbols: Tuple[str, ...] = ()
    orders: Tuple[Dict[str, Any], ...] = ()
    skipped: Tuple[str, ...] = ()
    errors: Dict[str, str] = field(default_factory=dict)
    orders_submitted_today: int = 0
    prefilter_source: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["triggered_symbols"] = list(self.triggered_symbols)
        d["approved_symbols"] = list(self.approved_symbols)
        d["orders"] = list(self.orders)
        d["skipped"] = list(self.skipped)
        return d


class PaperWatchSession:
    """Long-lived session keeping daily/OR/sector caches across 1-min scans."""

    def __init__(
        self,
        cfg_intraday: AppConfig,
        watch_cfg: Optional[WatchConfig] = None,
        *,
        client: Optional[OpenAlgoClient] = None,
        symbols: Optional[Sequence[str]] = None,
        store: Optional[Any] = None,
        http: Optional[ChainHttp] = None,
        dhan_client: Optional[DhanChainAdapter] = None,
        nse_source: Optional[NseSource] = None,
        spark_source: Optional[YahooChartSource] = None,
        quote_feed: Optional[Any] = None,
        news_http: Optional[Any] = None,
        now_fn: Optional[Callable[[], datetime]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.cfg = cfg_intraday
        self.wcfg = watch_cfg or WatchConfig()
        self.client = client
        self.explicit_symbols = [str(s).replace(".NS", "").upper() for s in symbols] if symbols else None
        self.raw_store = store or DataStore(cfg_intraday)
        self.http = http or ChainHttp()
        self.dhan = dhan_client
        self.nse_source = nse_source
        self.spark_source = spark_source
        self.quote_feed = quote_feed
        self.news_http = news_http
        self.now_fn = now_fn or (lambda: datetime.now(IST))
        self.sleep_fn = sleep_fn or time.sleep

        # Session caches (reset automatically when IST date rolls over)
        self._session_date: Optional[date] = None
        self._holidays: Set[date] = set()
        self._symbols: List[str] = []
        self._daily_cache: Dict[str, pd.DataFrame] = {}
        self._or_bounds: Dict[str, Tuple[float, float]] = {}   # sym -> (or_low, or_high)
        self._pdh: Dict[str, float] = {}
        self._sector_ctx: Dict[str, Dict[str, Any]] = {}
        self._sector_fetched_at: float = 0.0
        self._orders_submitted_today: int = 0
        self._submitted_strategies: Set[str] = set()
        self._eod_closed_done: bool = False
        self._scalp_state: Optional[Any] = None
        self._proxy_store = _DailyCachedStore(self.raw_store, self._daily_cache)
        self._exit_modes: Tuple[str, ...] = parse_exit_modes(self.wcfg.exit_mode)
        self._tag_exit_mode: bool = (
            bool(self.wcfg.tag_exit_mode)
            if self.wcfg.tag_exit_mode is not None
            else (len(self._exit_modes) > 1)
        )
        policy = self.wcfg.exit_policy
        if policy is None:
            if str(self.wcfg.tier).lower() == "scalp":
                from ..screener.scalp_scan import exit_policy_from_scalp_preset  # noqa: PLC0415

                policy = exit_policy_from_scalp_preset(mode_override=self._exit_modes[0])
            else:
                policy = ExitPolicyConfig(mode=self._exit_modes[0])
        self.exit_manager = PositionExitManager(policy, state_path=self.wcfg.exit_state_path)

    def _reset_for_day(self, today: date) -> None:
        self._session_date = today
        self._symbols = []
        self._daily_cache.clear()
        self._or_bounds.clear()
        self._pdh.clear()
        self._sector_ctx = {}
        self._sector_fetched_at = 0.0
        self._orders_submitted_today = 0
        self._submitted_strategies.clear()
        self._eod_closed_done = False
        if self.wcfg.product == "MIS":
            self.exit_manager.purge_stale_mis(today)

        try:
            nse = self.nse_source or self.raw_store.source("nse")
            self._holidays = set(nse.trading_holidays())
        except Exception as exc:  # noqa: BLE001
            log.debug("watch holiday lookup skipped (%s)", exc)
            self._holidays = set()

        if self.explicit_symbols:
            self._symbols = list(self.explicit_symbols)
        else:
            self._symbols = select_active_fo_symbols(
                self.cfg,
                top_n=self.wcfg.top_fo,
                store=self.raw_store,
                nse_source=self.nse_source,
                indices=DEFAULT_INDEX_SCAN_SYMBOLS,
            )

    def _refresh_sector_if_stale(self) -> None:
        if not self.wcfg.include_sector_rs or not self._symbols:
            return
        now_m = time.monotonic()
        if self._sector_ctx and (now_m - self._sector_fetched_at) < max(60, self.wcfg.sector_refresh_sec):
            return
        try:
            from ..screener.sector import build_symbol_sector_context  # noqa: PLC0415

            nse_src = self.nse_source
            if nse_src is None and hasattr(self.raw_store, "source"):
                try:
                    nse_src = self.raw_store.source("nse")
                except Exception:  # noqa: BLE001
                    nse_src = None
            ctx, _ = build_symbol_sector_context(
                self._symbols, self._proxy_store, nse_source=nse_src, use_cache=True,
            )
            self._sector_ctx = ctx
            self._sector_fetched_at = now_m
        except Exception as exc:  # noqa: BLE001
            log.debug("watch sector RS refresh skipped (%s)", exc)

    def _warm_or_and_pdh_for_symbol(self, sym: str, today: date) -> None:
        yf_sym = INDEX_YF_MAP.get(sym, f"{sym}.NS")
        is_idx = sym in INDEX_YF_MAP
        bar_src = "yahoo_chart" if is_idx else "nse"
        try:
            df1d = self._proxy_store.ohlcv(yf_sym, "1d", use_cache=True, source=bar_src)
            if df1d is not None and not df1d.empty:
                idx_d = df1d.index.tz_convert(IST) if df1d.index.tz is not None else df1d.index
                prior = df1d[idx_d.date < today]
                if not prior.empty:
                    self._pdh[sym] = float(prior["high"].iloc[-1])
        except Exception:  # noqa: BLE001
            pass

        if sym not in self._or_bounds:
            try:
                df5 = self.raw_store.ohlcv(yf_sym, "5m", use_cache=False, source=bar_src)
                if df5 is not None and not df5.empty:
                    idx5 = df5.index.tz_convert(IST) if df5.index.tz is not None else df5.index
                    dft = df5[idx5.date == today]
                    if len(dft) >= 3:
                        self._or_bounds[sym] = (
                            float(dft["low"].iloc[:3].min()),
                            float(dft["high"].iloc[:3].max()),
                        )
            except Exception:  # noqa: BLE001
                pass

    def _batch_live_prices(self) -> Tuple[Dict[str, float], Optional[str]]:
        """Pull current prices across ``self._symbols`` (plus tracked open underlyings)."""
        if not self.wcfg.use_batch_prefilter:
            return {}, None

        tracked_und = [
            p.underlying
            for p in self.exit_manager.positions.values()
            if getattr(p, "underlying", "") and p.underlying not in self._symbols
        ]
        quote_syms = list(dict.fromkeys([*self._symbols, *tracked_und]))

        # 1. Live Fyers quote feed (50 symbols/call) when active
        if self.quote_feed is not None:
            try:
                equities = [s for s in quote_syms if s not in INDEX_YF_MAP]
                if equities:
                    quotes = self.quote_feed.quotes(equities)
                    out = {q.short_name: float(q.ltp) for q in quotes.values() if getattr(q, "ltp", 0) > 0}
                    if out:
                        return out, "fyers_quotes"
            except Exception as exc:  # noqa: BLE001
                log.debug("watch Fyers prefilter fell back (%s)", exc)

        # 2. Yahoo batch spark endpoint (20 symbols/call)
        ysrc = self.spark_source
        if ysrc is None and hasattr(self.raw_store, "source"):
            try:
                ysrc = self.raw_store.source("yahoo_chart")
            except Exception:  # noqa: BLE001
                ysrc = None
        if ysrc is not None and hasattr(ysrc, "fetch_spark"):
            try:
                sp = ysrc.fetch_spark(quote_syms, interval="1m", range_str="1d", chunk_size=20)
                out = {
                    sym: float(rec["ltp"])
                    for sym, rec in sp.items()
                    if rec.get("ltp") is not None and float(rec["ltp"]) > 0
                }
                if out:
                    return out, "yahoo_spark"
            except Exception as exc:  # noqa: BLE001
                log.debug("watch Yahoo spark prefilter skipped (%s)", exc)
        return {}, None

    def _select_triggered_symbols(self, live_prices: Mapping[str, float], today: date) -> List[str]:
        """Filter to symbols near/breaking Opening Range or PDH (plus uncached names)."""
        if str(self.wcfg.tier).lower() == "scalp":
            return list(self._symbols)
        if not live_prices:
            return list(self._symbols)

        triggered: List[str] = []
        margin = float(self.wcfg.or_margin_pct)
        check_pdh = self.wcfg.tier in ("high", "all")

        for sym in self._symbols:
            if sym in INDEX_YF_MAP:
                # Indices are only 5 tickers and anchor NIFTY writer bias
                triggered.append(sym)
                continue
            bounds = self._or_bounds.get(sym)
            if bounds is None:
                # Seed Opening Range baseline once per session
                self._warm_or_and_pdh_for_symbol(sym, today)
                bounds = self._or_bounds.get(sym)
            ltp = live_prices.get(sym)
            if ltp is None or bounds is None:
                triggered.append(sym)
                continue

            or_lo, or_hi = bounds
            in_or_break = (ltp >= or_hi * (1.0 - margin)) or (ltp <= or_lo * (1.0 + margin))
            pdh_px = self._pdh.get(sym)
            in_pdh_break = bool(check_pdh and pdh_px and ltp >= pdh_px * (1.0 - margin))
            if in_or_break or in_pdh_break:
                triggered.append(sym)
        return triggered

    def run_once(self) -> WatchCycleResult:
        """Execute one rate-safe scan + optional Analyzer order submission cycle."""
        now = self.now_fn()
        if now.tzinfo is None:
            now = now.replace(tzinfo=IST)
        else:
            now = now.astimezone(IST)
        today = now.date()
        stamp = now.strftime("%Y-%m-%d %H:%M:%S")

        if self._session_date != today:
            self._reset_for_day(today)

        if now.weekday() >= 5 or today in self._holidays:
            return WatchCycleResult(
                timestamp_ist=stamp, state="MARKET_CLOSED",
                orders_submitted_today=self._orders_submitted_today,
            )

        t_now = now.time()
        is_scalp_tier = str(self.wcfg.tier).lower() == "scalp"
        eff_last = "14:40" if (is_scalp_tier and self.wcfg.last_entry_hhmm == "15:00") else self.wcfg.last_entry_hhmm
        eff_sqoff = "15:10" if (is_scalp_tier and self.wcfg.squareoff_hhmm == "15:15") else self.wcfg.squareoff_hhmm
        t_start = _parse_hhmm(self.wcfg.session_start_hhmm)
        t_last = _parse_hhmm(eff_last)
        t_sqoff = _parse_hhmm(eff_sqoff)
        t_close = _parse_hhmm(self.wcfg.market_close_hhmm)

        if t_now >= t_close:
            return WatchCycleResult(
                timestamp_ist=stamp, state="MARKET_CLOSED",
                orders_submitted_today=self._orders_submitted_today,
            )

        if t_now >= t_sqoff:
            eod_orders: List[Dict[str, Any]] = []
            errors: Dict[str, str] = {}
            if (
                self.wcfg.auto_execute
                and self.wcfg.auto_close_eod
                and self.wcfg.product == "MIS"
                and not self._eod_closed_done
                and self.client is not None
            ):
                tagged_eod: List[Dict[str, Any]] = []
                try:
                    tagged_eod = self.exit_manager.close_all_eod(
                        self.client,
                        product=self.wcfg.product,
                        auto_enable_analyzer=self.wcfg.enable_analyzer,
                    )
                    eod_orders.extend(tagged_eod)
                except Exception as exc:  # noqa: BLE001
                    errors["eod_close_tagged"] = f"{type(exc).__name__}: {exc}"

                base_strategy = self.client.config.strategy or "tvlab"
                if self.wcfg.force_global_squareoff:
                    # Explicit opt-in only: OpenAlgo's /closeposition ignores the
                    # strategy argument and flattens every position in the account.
                    # Runs after tagged exits too, so it really leaves the account flat.
                    try:
                        resp = self.client.close_position(
                            strategy=base_strategy,
                            auto_enable_analyzer=self.wcfg.enable_analyzer,
                        )
                        eod_orders.append(
                            {"action": "GLOBAL_SQUAREOFF", "strategy": base_strategy,
                             "execution_status": "EOD_EXIT_EXECUTED", "response": resp}
                        )
                    except Exception as exc:  # noqa: BLE001
                        errors["eod_close:global"] = f"{type(exc).__name__}: {exc}"
                else:
                    already_closed = {
                        (
                            str(o.get("strategy") or "").strip().lower(),
                            str(o.get("symbol") or "").upper(),
                            str(o.get("exchange") or "").upper(),
                        )
                        for o in tagged_eod
                        if o.get("symbol") and o.get("strategy")
                    }
                    try:
                        scoped = self.client.close_strategy_positions(
                            strategy_prefix=base_strategy,
                            product=self.wcfg.product,
                            auto_enable_analyzer=self.wcfg.enable_analyzer,
                            exclude_positions=already_closed,
                        )
                        eod_orders.extend(scoped["executed"])
                        errors.update(scoped["errors"])
                        left_no_tag = scoped.get("truly_unattributed", scoped["unattributed"])
                        if left_no_tag:
                            errors["eod_close_unattributed"] = (
                                f"{left_no_tag} unit(s) left open: no strategy tag "
                                "attributed them (use --force-global-close to flatten the account)"
                            )
                    except Exception as exc:  # noqa: BLE001
                        errors["eod_close:scoped"] = f"{type(exc).__name__}: {exc}"
                if not errors:
                    self._eod_closed_done = True
                    if self.wcfg.product == "MIS":
                        self.exit_manager.reset()
                if self.wcfg.live_trades_path is not None:
                    try:
                        from .report import archive_live_trades  # noqa: PLC0415

                        st_info = self.client.analyzer_status() if hasattr(self.client, "analyzer_status") else {}
                        if st_info and not st_info.get("analyze_mode", True):
                            archive_live_trades(self.client, archive_path=self.wcfg.live_trades_path)
                    except Exception:  # noqa: BLE001
                        pass
            return WatchCycleResult(
                timestamp_ist=stamp,
                state="EOD_CLOSED",
                orders=tuple(eod_orders),
                errors=errors,
                orders_submitted_today=self._orders_submitted_today,
            )

        if t_now < t_start:
            return WatchCycleResult(
                timestamp_ist=stamp, state="WAIT_OR",
                orders_submitted_today=self._orders_submitted_today,
            )

        def _check_open_exits(
            live_map: Optional[Dict[str, float]] = None,
        ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
            if not self.exit_manager.positions:
                return [], None
            has_pending = any(p.entry_status == "PENDING" for p in self.exit_manager.positions.values())
            has_active = any((p.exit_mode or self._exit_modes[0]) != "off" for p in self.exit_manager.positions.values())
            if not has_active and not has_pending:
                return [], None
            src: Optional[str] = None
            if live_map is None:
                live_map, src = self._batch_live_prices()
            evs = self.exit_manager.sync_and_evaluate(
                self.client,
                spot_prices=live_map,
                now_ist=now,
                dry_run=not self.wcfg.auto_execute,
                auto_enable_analyzer=self.wcfg.enable_analyzer,
            )
            return evs, src

        if t_now >= t_last:
            exit_evs, p_src = _check_open_exits()
            return WatchCycleResult(
                timestamp_ist=stamp, state="NO_NEW_ENTRIES",
                orders=tuple(exit_evs),
                orders_submitted_today=self._orders_submitted_today,
                prefilter_source=p_src,
            )

        n_arms = max(1, len(self._exit_modes))
        daily_order_limit = int(self.wcfg.max_orders_per_day) * n_arms
        if self.wcfg.auto_execute and self._orders_submitted_today >= daily_order_limit:
            exit_evs, p_src = _check_open_exits()
            return WatchCycleResult(
                timestamp_ist=stamp, state="DAILY_CAP_REACHED",
                orders=tuple(exit_evs),
                orders_submitted_today=self._orders_submitted_today,
                prefilter_source=p_src,
            )

        self._refresh_sector_if_stale()
        live_prices, prefilter_src = self._batch_live_prices()
        exit_events, _ = _check_open_exits(live_prices)
        triggered = self._select_triggered_symbols(live_prices, today)

        errors: Dict[str, str] = {}
        orders: List[OpenAlgoOrderRequest] = []
        skipped: List[str] = []
        approved_syms: List[str] = []

        if triggered:
            tier = self.wcfg.tier
            strategy_name = self.client.config.strategy if self.client else "tvlab"
            # Share one cycle's 5m OHLCV, chain, and NSE quote lookups across tiers
            cycle_store = _SharedBarStore(self._proxy_store)
            cycle_http = _CachedChainHttp(self.http)
            cycle_nse = _SharedNseSource(self.nse_source) if self.nse_source is not None else None

            def _collect(cands: Sequence[Any], lbl: str, seen: Set[str]) -> None:
                if self.wcfg.scan_log_path is not None and cands:
                    try:
                        append_scan_log(
                            self.wcfg.scan_log_path,
                            cands,
                            session="intraday",
                            tier=lbl,
                        )
                    except Exception as exc:  # noqa: BLE001
                        log.debug("watch scan_log append skipped (%s)", exc)
                for c in cands:
                    if not getattr(c, "approved", False):
                        continue
                    sym = str(getattr(c, "symbol", "")).upper()
                    approved_syms.append(sym)
                    added_sym: Optional[str] = None
                    for em in self._exit_modes:
                        try:
                            req = order_from_option_candidate(
                                c,
                                strategy=strategy_name,
                                product=self.wcfg.product,
                                pricetype=self.wcfg.pricetype,
                                tier=lbl,
                                exit_mode=(em if self._tag_exit_mode else None),
                            )
                            if req.symbol in seen:
                                break
                            orders.append(req)
                            added_sym = req.symbol
                        except OpenAlgoError as exc:
                            skipped.append(str(exc))
                    if added_sym is not None:
                        seen.add(added_sym)

            seen_nfo: Set[str] = set()
            if tier == "scalp":
                try:
                    from ..screener.scalp_scan import (  # noqa: PLC0415
                        ScalpScanConfig,
                        ScalpScanState,
                        scan_live_scalp,
                    )

                    if self._scalp_state is None:
                        self._scalp_state = ScalpScanState()
                    res_sc = scan_live_scalp(
                        self.cfg,
                        triggered,
                        scan_cfg=ScalpScanConfig(
                            profile="all",
                            top_fo=self.wcfg.top_fo,
                            closed_bars_only=True,
                            deduplicate=True,
                            include_events=self.wcfg.include_news,
                        ),
                        store=cycle_store,
                        http=cycle_http,
                        dhan_client=self.dhan,
                        nse_source=cycle_nse,
                        state=self._scalp_state,
                        chain_source=self.wcfg.chain_source,
                        use_cache=False,
                        now_ist=now,
                        capital=self.wcfg.capital,
                    )
                    errors.update(res_sc.errors)
                    _collect(res_sc.candidates, "SCALP", seen_nfo)
                except Exception as exc:  # noqa: BLE001
                    errors["scalp"] = f"{type(exc).__name__}: {exc}"

            if tier in ("strong", "both", "all"):
                try:
                    sc, errs = scan_live_options(
                        self.cfg, triggered, store=cycle_store, http=cycle_http,
                        dhan_client=self.dhan, chain_source=self.wcfg.chain_source,
                        rules=OptionFilterConfig(
                            capital=self.wcfg.capital,
                            include_delivery=self.wcfg.include_delivery,
                            include_sector_rs=self.wcfg.include_sector_rs,
                            include_news=self.wcfg.include_news,
                        ),
                        today=today, use_cache=False, signal_engine="both",
                        top_fo=0, nse_source=cycle_nse,
                        sector_context=self._sector_ctx or None,
                        news_http=self.news_http,
                    )
                    errors.update(errs)
                    _collect(sc, "STRONG", seen_nfo)
                except Exception as exc:  # noqa: BLE001
                    errors["strong"] = f"{type(exc).__name__}: {exc}"

            if tier in ("weak", "both", "all"):
                try:
                    wc, errs = scan_live_options(
                        self.cfg, triggered, store=cycle_store, http=cycle_http,
                        dhan_client=self.dhan, chain_source=self.wcfg.chain_source,
                        rules=OptionFilterConfig.weak(
                            capital=self.wcfg.capital,
                            include_delivery=self.wcfg.include_delivery,
                            include_sector_rs=self.wcfg.include_sector_rs,
                            include_news=self.wcfg.include_news,
                        ),
                        today=today,
                        use_cache=(tier in ("both", "all")),
                        signal_engine="both",
                        top_fo=0, nse_source=cycle_nse,
                        sector_context=self._sector_ctx or None,
                        news_http=self.news_http,
                    )
                    errors.update(errs)
                    _collect(wc, "WEAK", seen_nfo)
                except Exception as exc:  # noqa: BLE001
                    errors["weak"] = f"{type(exc).__name__}: {exc}"

            if tier in ("high", "all"):
                try:
                    from ..screener.high_scan import HighFilterConfig, scan_high_momentum  # noqa: PLC0415

                    eq_trig = [s for s in triggered if s not in INDEX_YF_MAP]
                    if eq_trig:
                        hc, errs = scan_high_momentum(
                            self.cfg, eq_trig, store=cycle_store, http=cycle_http,
                            dhan_client=self.dhan, chain_source=self.wcfg.chain_source,
                            rules=HighFilterConfig(
                                top_fo=0, capital=self.wcfg.capital,
                                include_sector_rs=self.wcfg.include_sector_rs,
                                include_news=self.wcfg.include_news,
                            ),
                            today=today, now_ist=now, use_cache=False,
                            nse_source=cycle_nse,
                            sector_context=self._sector_ctx or None,
                            news_http=self.news_http,
                        )
                        errors.update(errs)
                        _collect(hc, "HIGH", seen_nfo)
                except Exception as exc:  # noqa: BLE001
                    errors["high"] = f"{type(exc).__name__}: {exc}"

        rem_daily = max(0, daily_order_limit - self._orders_submitted_today)
        cap = min(max(1, int(self.wcfg.max_orders_per_cycle)) * n_arms, rem_daily) if self.wcfg.auto_execute else len(orders)
        orders = orders[:cap]

        exec_rows: List[Dict[str, Any]] = list(exit_events)
        if orders:
            if self.wcfg.auto_execute:
                if self.client is None:
                    raise OpenAlgoError("OpenAlgoClient is required when auto_execute=True")
                entry_rows = execute_paper_orders(
                    self.client,
                    orders,
                    dry_run=False,
                    skip_duplicates=not self.wcfg.allow_duplicate,
                    auto_enable_analyzer=self.wcfg.enable_analyzer,
                )
                for req, r in zip(orders, entry_rows):
                    if r.get("execution_status") == "SUBMITTED_ANALYZER":
                        self._orders_submitted_today += 1
                        strat = str(r.get("strategy") or "").strip()
                        if strat:
                            self._submitted_strategies.add(strat)
                        und_key = (req.underlying or req.symbol).upper()
                        self.exit_manager.register_order(
                            req,
                            spot_entry=live_prices.get(und_key),
                            opened_at=now,
                            exit_mode=(None if self._tag_exit_mode else self._exit_modes[0]),
                            entry_orderid=r.get("orderid"),
                            entry_pricetype=req.pricetype,
                        )
                exec_rows.extend(entry_rows)
            else:
                exec_rows.extend(
                    {**o.summary_dict(), "execution_status": "SUGGESTION", "orderid": None}
                    for o in orders
                )

        return WatchCycleResult(
            timestamp_ist=stamp,
            state="SCANNED",
            triggered_symbols=tuple(triggered),
            approved_symbols=tuple(dict.fromkeys(approved_syms)),
            orders=tuple(exec_rows),
            skipped=tuple(skipped),
            errors=errors,
            orders_submitted_today=self._orders_submitted_today,
            prefilter_source=prefilter_src,
        )

    def run_loop(
        self,
        *,
        max_cycles: int = 0,
        on_cycle: Optional[Callable[[WatchCycleResult], None]] = None,
    ) -> List[WatchCycleResult]:
        """Run ``run_once()`` repeatedly every ``interval_sec`` until EOD or ``max_cycles``."""
        history: List[WatchCycleResult] = []
        cycles = 0
        interval = max(1, int(self.wcfg.interval_sec))
        while True:
            try:
                res = self.run_once()
            except Exception as exc:  # noqa: BLE001
                # A single failed cycle (broker hiccup, one bad symbol) must not
                # end an all-day watcher; surface it and keep polling.
                log.exception("watch cycle failed")
                res = WatchCycleResult(
                    timestamp_ist=self.now_fn().strftime("%Y-%m-%d %H:%M:%S"),
                    state="CYCLE_ERROR",
                    errors={"cycle": f"{type(exc).__name__}: {exc}"},
                    orders_submitted_today=self._orders_submitted_today,
                )
            history.append(res)
            if on_cycle is not None:
                on_cycle(res)
            cycles += 1
            if max_cycles > 0 and cycles >= max_cycles:
                break
            if res.state in ("EOD_CLOSED", "MARKET_CLOSED"):
                break
            self.sleep_fn(float(interval))
        return history
