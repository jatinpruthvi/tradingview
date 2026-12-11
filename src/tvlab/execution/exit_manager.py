"""Live/paper open-position exit manager supporting Static & Dynamic SL/TP.

Why this exists
---------------
``OpenAlgoOrderRequest`` carries ``option_stop``, ``option_target``, and
``spot_stop`` as advisory risk levels, while OpenAlgo's ``/api/v1/placeorder``
only places the entry order itself.  Previously ``PaperWatchSession`` only
closed ``MIS`` positions at ``15:15 IST``.

:class:`PositionExitManager` monitors every open paper position on each watch
cycle using OpenAlgo ``positionbook`` LTP + spot pre-filter quotes and manages:

- **Static exits (``mode="static"``):** Fixed ``option_stop``, ``spot_stop``,
  and ``option_target``.
- **Dynamic exits (``mode="dynamic"``):**
  1. Initial dual stop (spot stop OR initial option stop).
  2. Breakeven shift once option gain crosses ``breakeven_at_gain_pct`` (+35% default).
  3. High-water trailing stop below peak LTP (tightening at +100% and after 14:30 IST).
  4. Partial scale-out at ``partial_tp_gain_pct`` when ``lots >= 2`` (remainder rides trail).
  5. Optional theta/time stop when still flat/negative after ``time_stop_min`` minutes.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields, replace
from datetime import date, datetime, time as dtime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
from zoneinfo import ZoneInfo

from ..backtest.option_costs import resolve_lot_size
from .openalgo import OpenAlgoClient, OpenAlgoOrderRequest

log = logging.getLogger(__name__)
_IST = ZoneInfo("Asia/Kolkata")

VALID_EXIT_MODES: Tuple[str, ...] = ("dynamic", "static", "off")


def parse_exit_modes(spec: Optional[str]) -> Tuple[str, ...]:
    """Parse ``--exit-mode`` (``dynamic``, ``static``, ``off``, ``ab``, ``all``, or CSV)."""
    raw = str(spec or "dynamic").strip().lower()
    if not raw:
        return ("dynamic",)
    if raw in ("ab", "all", "a/b"):
        return VALID_EXIT_MODES
    modes: List[str] = []
    for tok in raw.split(","):
        m = tok.strip().lower()
        if not m:
            continue
        if m not in VALID_EXIT_MODES:
            raise ValueError(
                f"Invalid exit mode {tok!r}; expected one of dynamic, static, off, ab, or comma list"
            )
        if m not in modes:
            modes.append(m)
    return tuple(modes) if modes else ("dynamic",)


def infer_exit_mode_from_strategy(strategy: str, *, fallback: str = "dynamic") -> str:
    """Extract A/B arm mode from tagged strategy such as ``tvlab_weak__static``."""
    low = str(strategy or "").strip().lower()
    for mode in VALID_EXIT_MODES:
        if low.endswith(f"__{mode}"):
            return mode
    return fallback


def _parse_hhmm(hhmm: str) -> dtime:
    hh, mm = str(hhmm).strip().split(":", 1)
    return dtime(int(hh), int(mm))


@dataclass(frozen=True)
class ExitPolicyConfig:
    """Exit and trailing rules for open paper positions."""

    mode: str = "dynamic"                    # "off" | "static" | "dynamic"
    breakeven_at_gain_pct: float = 0.35      # move SL -> entry + buffer after +35%
    breakeven_buffer_pct: float = 0.02       # +2% buffer to clear brokerage/spread
    trail_after_gain_pct: float = 0.50       # start trailing peak LTP after +50%
    trail_drawdown_pct: float = 0.20         # 20% pullback off peak option LTP
    trail_tight_after_gain_pct: float = 1.00 # tighten trail above +100%
    trail_tight_drawdown_pct: float = 0.15   # 15% pullback off peak above +100%
    late_tighten_hhmm: str = "14:30"         # tighten trail near MIS close
    late_trail_drawdown_pct: float = 0.12
    partial_tp_gain_pct: float = 0.50        # sell partial_tp_fraction when lots >= 2
    partial_tp_fraction: float = 0.50
    keep_hard_target_in_dynamic: bool = False
    time_stop_min: float = 90.0              # exit flat/losing positions after N mins (0 disables)
    orb_time_stop_min: float = 45.0          # tighter time stop for ORB setups when losing/flat
    time_stop_min_gain_pct: float = 0.0
    hard_time_stop: bool = False             # unconditional TIME_STOP at eff_time_stop (incl. winners)
    max_total_idea_age_min: Optional[float] = None  # cap (now - opened_at) across pending + open
    soft_time_stop_min: Optional[float] = None      # early exit if losing after N mins from fill
    failed_breakout_stop: bool = True        # exit losing breakouts if spot closes back inside OR/level
    failed_breakout_buffer_pct: float = 0.0015
    default_sl_pct: float = 0.40
    default_tp_mult: float = 2.00
    exit_pricetype: str = "MARKET"           # "MARKET" | "LIMIT"
    entry_timeout_min: float = 10.0          # auto-cancel unfilled LIMIT entries after N mins (0 disables)
    protect_broker_sl: bool = False          # place/modify resting SELL SL/SL-M order after BUY fills
    broker_sl_pricetype: str = "SL-M"        # "SL-M" | "SL"
    broker_sl_buffer_pct: float = 0.03       # limit offset below trigger_price when using "SL"


@dataclass(frozen=True)
class ExitDecision:
    """Exit order recommended by :meth:`TrackedPosition.evaluate`."""

    symbol: str
    exchange: str
    product: str
    strategy: str
    tier: Optional[str]
    action: str
    qty: int
    reason: str
    opt_ltp: float
    spot_px: Optional[float]
    active_stop: Optional[float]
    target: Optional[float]
    best_opt_ltp: float
    gain_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrackedPosition:
    """Mutable live risk state for an open OpenAlgo paper position."""

    symbol: str
    exchange: str
    product: str
    strategy: str
    tier: Optional[str]
    underlying: str
    lot_size: int
    entry_price: float
    qty_initial: int
    qty_remaining: int
    opened_at_iso: str
    spot_entry: Optional[float] = None
    spot_stop: Optional[float] = None
    breakout_level: Optional[float] = None
    setup: Optional[str] = None
    initial_option_stop: Optional[float] = None
    active_option_stop: Optional[float] = None
    option_target: Optional[float] = None
    best_option_ltp: float = 0.0
    best_spot: Optional[float] = None
    partial_taken: bool = False
    seen_open_in_book: bool = False
    last_ltp: Optional[float] = None
    last_spot: Optional[float] = None
    exit_mode: Optional[str] = None
    entry_orderid: Optional[str] = None
    entry_status: str = "FILLED"             # "PENDING" | "FILLED"
    filled_at_iso: Optional[str] = None
    sl_orderid: Optional[str] = None
    sl_order_trigger: Optional[float] = None

    @property
    def key(self) -> Tuple[str, str, str, str]:
        return (self.symbol, self.exchange, self.product, self.strategy)

    @property
    def is_put(self) -> bool:
        if self.symbol.upper().endswith("PE"):
            return True
        if self.spot_stop is not None and self.spot_entry is not None:
            return self.spot_stop > self.spot_entry
        return False

    def _compute_ratcheted_stop(
        self,
        now_ist: datetime,
        cfg: ExitPolicyConfig,
    ) -> Optional[float]:
        floor = self.active_option_stop
        if floor is None:
            floor = self.initial_option_stop
        if cfg.mode != "dynamic" or self.entry_price <= 0:
            return floor

        peak = max(self.best_option_ltp, self.entry_price)
        gain = (peak - self.entry_price) / self.entry_price

        if cfg.breakeven_at_gain_pct > 0 and gain >= cfg.breakeven_at_gain_pct:
            be_px = round(self.entry_price * (1.0 + cfg.breakeven_buffer_pct), 2)
            floor = be_px if floor is None else max(floor, be_px)

        if cfg.trail_after_gain_pct > 0 and gain >= cfg.trail_after_gain_pct:
            dd = cfg.trail_drawdown_pct
            if cfg.trail_tight_after_gain_pct > 0 and gain >= cfg.trail_tight_after_gain_pct:
                dd = min(dd, cfg.trail_tight_drawdown_pct)
            if cfg.late_tighten_hhmm:
                t_now = now_ist.astimezone(_IST).time() if now_ist.tzinfo else now_ist.time()
                if t_now >= _parse_hhmm(cfg.late_tighten_hhmm):
                    dd = min(dd, cfg.late_trail_drawdown_pct)
            trail_px = round(peak * (1.0 - max(0.01, dd)), 2)
            floor = trail_px if floor is None else max(floor, trail_px)

        return floor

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

    def _classify_stop_reason(self) -> str:
        if self.active_option_stop is None or self.initial_option_stop is None:
            return "STOP_LOSS"
        if self.active_option_stop > self.entry_price * 1.05:
            return "STOP_TRAILING"
        if self.active_option_stop > self.initial_option_stop + 1e-6 and self.active_option_stop >= self.entry_price:
            return "STOP_BREAKEVEN"
        return "STOP_LOSS"

    def evaluate(
        self,
        now_ist: datetime,
        opt_ltp: float,
        spot_px: Optional[float],
        cfg: ExitPolicyConfig,
    ) -> Optional[ExitDecision]:
        """Update high-water marks / trailing stop and return an exit if triggered."""
        arm_mode = self.exit_mode or cfg.mode
        eff_cfg = cfg if arm_mode == cfg.mode else replace(cfg, mode=arm_mode)
        if arm_mode == "off" or self.qty_remaining <= 0 or opt_ltp <= 0:
            return None

        self.last_ltp = float(opt_ltp)
        if spot_px is not None and spot_px > 0:
            self.last_spot = float(spot_px)

        gain_now = ((opt_ltp - self.entry_price) / self.entry_price) if self.entry_price > 0 else 0.0

        # 1. Spot structural invalidation (CE: spot <= spot_stop; PE: spot >= spot_stop)
        if spot_px is not None and spot_px > 0 and self.spot_stop is not None and self.spot_stop > 0:
            spot_breached = (spot_px >= self.spot_stop) if self.is_put else (spot_px <= self.spot_stop)
            if spot_breached:
                return ExitDecision(
                    symbol=self.symbol, exchange=self.exchange, product=self.product,
                    strategy=self.strategy, tier=self.tier, action="SELL",
                    qty=int(self.qty_remaining), reason="STOP_SPOT",
                    opt_ltp=round(float(opt_ltp), 2), spot_px=round(float(spot_px), 2),
                    active_stop=self.active_option_stop, target=self.option_target,
                    best_opt_ltp=round(max(self.best_option_ltp, opt_ltp), 2),
                    gain_pct=round(gain_now * 100.0, 2),
                )

        # 1b. Failed-breakout invalidation when a breakout entry falls back below breakout_level while red
        if (
            eff_cfg.mode == "dynamic"
            and eff_cfg.failed_breakout_stop
            and self.breakout_level is not None
            and self.breakout_level > 0
            and spot_px is not None
            and spot_px > 0
            and gain_now < 0.0
        ):
            ref_best = self.best_spot if self.best_spot is not None else self.spot_entry
            buf = max(0.0, float(eff_cfg.failed_breakout_buffer_pct))
            if self.is_put:
                armed = ref_best is not None and ref_best <= self.breakout_level
                failed_brk = spot_px > self.breakout_level * (1.0 + buf)
            else:
                armed = ref_best is not None and ref_best >= self.breakout_level
                failed_brk = spot_px < self.breakout_level * (1.0 - buf)
            if armed and failed_brk:
                return ExitDecision(
                    symbol=self.symbol, exchange=self.exchange, product=self.product,
                    strategy=self.strategy, tier=self.tier, action="SELL",
                    qty=int(self.qty_remaining), reason="FAILED_BREAKOUT",
                    opt_ltp=round(float(opt_ltp), 2), spot_px=round(float(spot_px), 2),
                    active_stop=self.active_option_stop, target=self.option_target,
                    best_opt_ltp=round(max(self.best_option_ltp, opt_ltp), 2),
                    gain_pct=round(gain_now * 100.0, 2),
                )

        # Update high-water marks & ratchet stop BEFORE checking premium floor
        # (trail floor is strictly <= peak * (1 - dd), so a new high never triggers its own stop)
        self.best_option_ltp = max(self.best_option_ltp, float(opt_ltp), self.entry_price)
        if spot_px is not None and spot_px > 0:
            if self.best_spot is None:
                self.best_spot = float(spot_px)
            else:
                self.best_spot = min(self.best_spot, float(spot_px)) if self.is_put else max(self.best_spot, float(spot_px))

        self.active_option_stop = self._compute_ratcheted_stop(now_ist, eff_cfg)

        # 2. Option stop (initial SL, breakeven SL, or high-water trailing SL)
        if self.active_option_stop is not None and opt_ltp <= self.active_option_stop:
            return ExitDecision(
                symbol=self.symbol, exchange=self.exchange, product=self.product,
                strategy=self.strategy, tier=self.tier, action="SELL",
                qty=int(self.qty_remaining), reason=self._classify_stop_reason(),
                opt_ltp=round(float(opt_ltp), 2),
                spot_px=round(float(spot_px), 2) if spot_px else None,
                active_stop=self.active_option_stop, target=self.option_target,
                best_opt_ltp=round(self.best_option_ltp, 2),
                gain_pct=round(gain_now * 100.0, 2),
            )

        # 3. Dynamic Partial Profit Scale-Out when >= 2 lots are open
        lot = max(1, int(self.lot_size))
        open_lots = self.qty_remaining // lot
        if (
            eff_cfg.mode == "dynamic"
            and not self.partial_taken
            and eff_cfg.partial_tp_gain_pct > 0
            and eff_cfg.partial_tp_fraction > 0
            and open_lots >= 2
            and self.entry_price > 0
            and gain_now >= eff_cfg.partial_tp_gain_pct
        ):
            sell_lots = max(1, int(open_lots * eff_cfg.partial_tp_fraction))
            if 1 <= sell_lots < open_lots:
                be_px = round(self.entry_price * (1.0 + eff_cfg.breakeven_buffer_pct), 2)
                self.active_option_stop = be_px if self.active_option_stop is None else max(self.active_option_stop, be_px)
                return ExitDecision(
                    symbol=self.symbol, exchange=self.exchange, product=self.product,
                    strategy=self.strategy, tier=self.tier, action="SELL",
                    qty=int(sell_lots * lot), reason="PARTIAL_TP",
                    opt_ltp=round(float(opt_ltp), 2),
                    spot_px=round(float(spot_px), 2) if spot_px else None,
                    active_stop=self.active_option_stop, target=self.option_target,
                    best_opt_ltp=round(self.best_option_ltp, 2),
                    gain_pct=round(gain_now * 100.0, 2),
                )

        # 4. Hard target (always enforced in static mode; optional in dynamic mode)
        check_target = (eff_cfg.mode == "static") or (eff_cfg.mode == "dynamic" and eff_cfg.keep_hard_target_in_dynamic)
        if check_target and self.option_target is not None and self.option_target > 0 and opt_ltp >= self.option_target:
            return ExitDecision(
                symbol=self.symbol, exchange=self.exchange, product=self.product,
                strategy=self.strategy, tier=self.tier, action="SELL",
                qty=int(self.qty_remaining), reason="TARGET_HIT",
                opt_ltp=round(float(opt_ltp), 2),
                spot_px=round(float(spot_px), 2) if spot_px else None,
                active_stop=self.active_option_stop, target=self.option_target,
                best_opt_ltp=round(self.best_option_ltp, 2),
                gain_pct=round(gain_now * 100.0, 2),
            )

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

        return None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TrackedPosition":
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in dict(raw).items() if k in valid}
        return cls(**filtered)


class PositionExitManager:
    """Monitors open OpenAlgo paper positions and manages static/dynamic exits."""

    def __init__(
        self,
        cfg: Optional[ExitPolicyConfig] = None,
        *,
        state_path: Optional[str | Path] = None,
    ) -> None:
        self.cfg = cfg or ExitPolicyConfig()
        self.state_path = Path(state_path) if state_path is not None else None
        self.positions: Dict[Tuple[str, str, str, str], TrackedPosition] = {}
        self._load_state()

    def _load_state(self) -> None:
        if self.state_path is None or not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            for row in data if isinstance(data, list) else []:
                tp = TrackedPosition.from_dict(row)
                if tp.qty_remaining > 0:
                    self.positions[tp.key] = tp
        except (OSError, json.JSONDecodeError, TypeError, KeyError) as exc:
            log.debug("exit_manager state load skipped (%s)", exc)

    def _save_state(self) -> None:
        if self.state_path is None:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            rows = [p.to_dict() for p in self.positions.values() if p.qty_remaining > 0]
            self.state_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        except OSError as exc:
            log.debug("exit_manager state save skipped (%s)", exc)

    def reset(self) -> None:
        self.positions.clear()
        self._save_state()

    def purge_stale_mis(self, today: date) -> int:
        """Drop ``MIS`` positions opened before ``today``; preserve today's live state."""
        stale: List[Tuple[str, str, str, str]] = []
        for k, pos in self.positions.items():
            if pos.product.upper() != "MIS":
                continue
            try:
                opened_dt = datetime.fromisoformat(pos.opened_at_iso)
                opened_d = opened_dt.astimezone(_IST).date() if opened_dt.tzinfo else opened_dt.date()
                if opened_d < today:
                    stale.append(k)
            except (TypeError, ValueError):
                stale.append(k)
        for k in stale:
            self.positions.pop(k, None)
        if stale:
            self._save_state()
        return len(stale)

    def register_order(
        self,
        req: OpenAlgoOrderRequest,
        *,
        fill_price: Optional[float] = None,
        spot_entry: Optional[float] = None,
        opened_at: Optional[datetime] = None,
        lot_size: Optional[int] = None,
        exit_mode: Optional[str] = None,
        entry_orderid: Optional[str] = None,
        entry_pricetype: Optional[str] = None,
    ) -> Optional[TrackedPosition]:
        """Track a newly submitted BUY order for mid-day SL/TP monitoring."""
        if req.action.upper() != "BUY" or req.quantity <= 0:
            return None
        entry_px = float(fill_price if (fill_price and fill_price > 0) else (req.price or 0.0))
        sl_px = req.option_stop
        if sl_px is None and entry_px > 0:
            sl_px = round(entry_px * (1.0 - self.cfg.default_sl_pct), 2)
        tp_px = req.option_target
        if tp_px is None and entry_px > 0:
            tp_px = round(entry_px * self.cfg.default_tp_mult, 2)

        inferred_lot = (
            lot_size
            or getattr(req, "lot_size", None)
            or (resolve_lot_size(req.underlying) if req.underlying else None)
            or int(req.quantity)
        )
        ts = (opened_at or datetime.now(_IST)).isoformat(timespec="seconds")

        key = (req.symbol, req.exchange, req.product, req.strategy)
        existing = self.positions.get(key)
        if existing is not None:
            total_qty = existing.qty_remaining + int(req.quantity)
            if entry_px > 0 and existing.entry_price > 0 and total_qty > 0:
                existing.entry_price = round(
                    (existing.entry_price * existing.qty_remaining + entry_px * req.quantity) / total_qty,
                    4,
                )
            existing.qty_initial += int(req.quantity)
            existing.qty_remaining = total_qty
            self._save_state()
            return existing

        arm_mode = exit_mode or infer_exit_mode_from_strategy(req.strategy, fallback=self.cfg.mode)
        pt_eff = (entry_pricetype or req.pricetype or "").upper().strip()
        is_pending = bool(entry_orderid) and pt_eff in ("LIMIT", "SL", "SL-M")
        tp = TrackedPosition(
            symbol=req.symbol,
            exchange=req.exchange,
            product=req.product,
            strategy=req.strategy,
            tier=req.tier,
            underlying=(req.underlying or req.symbol).upper(),
            lot_size=max(1, int(inferred_lot)),
            entry_price=entry_px,
            qty_initial=int(req.quantity),
            qty_remaining=int(req.quantity),
            opened_at_iso=ts,
            spot_entry=float(spot_entry) if spot_entry else None,
            spot_stop=float(req.spot_stop) if req.spot_stop else None,
            breakout_level=float(req.breakout_level) if req.breakout_level else None,
            setup=req.setup,
            initial_option_stop=float(sl_px) if sl_px else None,
            active_option_stop=float(sl_px) if sl_px else None,
            option_target=float(tp_px) if tp_px else None,
            best_option_ltp=entry_px,
            best_spot=float(spot_entry) if spot_entry else None,
            exit_mode=arm_mode,
            entry_orderid=str(entry_orderid) if entry_orderid else None,
            entry_status="PENDING" if is_pending else "FILLED",
            filled_at_iso=None if is_pending else ts,
        )
        self.positions[key] = tp
        self._save_state()
        return tp

    def _make_broker_sl_req(self, pos: TrackedPosition, qty: int, trigger_px: float) -> OpenAlgoOrderRequest:
        sl_pt = self.cfg.broker_sl_pricetype.upper().strip()
        if sl_pt not in ("SL", "SL-M"):
            sl_pt = "SL-M"
        trig = round(max(0.05, float(trigger_px)), 2)
        lim = max(0.05, round(trig * (1.0 - max(0.0, self.cfg.broker_sl_buffer_pct)), 2)) if sl_pt == "SL" else 0.0
        return OpenAlgoOrderRequest(
            symbol=pos.symbol,
            exchange=pos.exchange,
            action="SELL",
            quantity=int(qty),
            pricetype=sl_pt,
            product=pos.product,
            price=lim,
            trigger_price=trig,
            strategy=pos.strategy,
            underlying=pos.underlying,
            setup="BROKER_SL_CHILD",
            tier=pos.tier,
            option_stop=trig,
            option_target=pos.option_target,
        )

    def _safe_cancel_order(
        self,
        client: Optional[OpenAlgoClient],
        order_id: Optional[str],
        strategy: str,
        *,
        dry_run: bool,
        auto_enable_analyzer: bool,
    ) -> bool:
        if dry_run or client is None or not order_id:
            return True
        try:
            client.cancel_order(order_id, strategy=strategy, auto_enable_analyzer=auto_enable_analyzer)
            return True
        except Exception as exc:  # noqa: BLE001
            log.debug("exit_manager cancel_order(%s) skipped (%s)", order_id, exc)
            return False

    def _check_sl_filled_on_cancel_failure(
        self,
        client: OpenAlgoClient,
        pos: TrackedPosition,
    ) -> Optional[Dict[str, Any]]:
        """Check ``orderbook`` if cancelling child SL failed (guards against double-sell)."""
        if not pos.sl_orderid:
            return None
        try:
            ob = client.orderbook()
            for o in ob.get("orders") or []:
                if str(o.get("orderid") or "").strip() == str(pos.sl_orderid):
                    if str(o.get("order_status") or "").strip().lower() == "complete":
                        return {
                            "symbol": pos.symbol,
                            "exchange": pos.exchange,
                            "strategy": pos.strategy,
                            "action": "SELL",
                            "quantity": int(o.get("filled_quantity") or o.get("quantity") or pos.qty_remaining),
                            "price": float(o.get("average_price") or o.get("price") or pos.sl_order_trigger or 0.0),
                            "execution_status": "EXIT_FILLED_BY_BROKER_SL",
                            "orderid": pos.sl_orderid,
                            "reason": "BROKER_SL_HIT",
                        }
                    break
        except Exception:  # noqa: BLE001
            pass
        return None

    def sync_and_evaluate(
        self,
        client: Optional[OpenAlgoClient],
        *,
        spot_prices: Optional[Mapping[str, float]] = None,
        option_ltps: Optional[Mapping[str, float]] = None,
        now_ist: Optional[datetime] = None,
        dry_run: bool = False,
        auto_enable_analyzer: bool = False,
    ) -> List[Dict[str, Any]]:
        """Sync open orders/positions against OpenAlgo and execute exits or SL ratchets."""
        if not self.positions:
            return []
        has_active_arm = any(
            (p.exit_mode or self.cfg.mode) != "off" for p in self.positions.values()
        )
        has_pending_entry = any(p.entry_status == "PENDING" for p in self.positions.values())
        if not has_active_arm and not has_pending_entry:
            return []

        now = now_ist or datetime.now(_IST)
        spots = {str(k).upper(): float(v) for k, v in (spot_prices or {}).items() if v is not None}
        explicit_ltps = {str(k).upper(): float(v) for k, v in (option_ltps or {}).items() if v is not None}

        ob_map: Dict[str, Dict[str, Any]] = {}
        needs_ob = any(p.entry_orderid or p.sl_orderid for p in self.positions.values())
        if client is not None and needs_ob:
            try:
                ob = client.orderbook()
                for o in ob.get("orders") or []:
                    oid = str(o.get("orderid") or "").strip()
                    if oid:
                        ob_map[oid] = o
            except Exception as exc:  # noqa: BLE001
                log.debug("exit_manager orderbook skipped (%s)", exc)

        book_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        book_ok = False
        if client is not None:
            try:
                for p in client.positionbook():
                    sym = str(p.get("symbol") or "").strip().upper()
                    exch = str(p.get("exchange") or "").strip().upper()
                    prod = str(p.get("product") or "").strip().upper()
                    if sym:
                        book_map[(sym, exch, prod)] = p
                book_ok = True
            except Exception as exc:  # noqa: BLE001
                log.debug("exit_manager positionbook skipped (%s)", exc)

        group_counts: Dict[Tuple[str, str, str], int] = {}
        for p in self.positions.values():
            if p.qty_remaining > 0:
                gk = (p.symbol, p.exchange, p.product)
                group_counts[gk] = group_counts.get(gk, 0) + 1

        events: List[Dict[str, Any]] = []
        to_remove: List[Tuple[str, str, str, str]] = []

        for key, pos in list(self.positions.items()):
            # 0a. Pending LIMIT entry lifecycle (confirm fill vs timeout/spot-stop cancel)
            if pos.entry_status == "PENDING" and pos.entry_orderid:
                ob_entry = ob_map.get(str(pos.entry_orderid))
                st = str(ob_entry.get("order_status") or "").strip().lower() if ob_entry else ""
                if st in ("rejected", "cancelled"):
                    events.append(
                        {
                            "symbol": pos.symbol,
                            "exchange": pos.exchange,
                            "strategy": pos.strategy,
                            "action": "ENTRY_CANCELLED",
                            "execution_status": f"ENTRY_{st.upper()}",
                            "orderid": pos.entry_orderid,
                            "reason": ob_entry.get("rejection_reason") if ob_entry else st,
                        }
                    )
                    to_remove.append(key)
                    continue
                if st == "complete":
                    pos.entry_status = "FILLED"
                    pos.filled_at_iso = now.isoformat(timespec="seconds")
                    fill_avg = float(ob_entry.get("average_price") or ob_entry.get("price") or 0.0)
                    if fill_avg > 0:
                        pos.entry_price = fill_avg
                        # The pre-fill peak was the LIMIT price, not a traded
                        # price. Reset it to the actual fill so a favorable fill
                        # cannot look like an instant +X% run-up (and trigger a
                        # trailing stop above the market).
                        pos.best_option_ltp = fill_avg
                        if pos.initial_option_stop is None:
                            pos.initial_option_stop = round(fill_avg * (1.0 - self.cfg.default_sl_pct), 2)
                            pos.active_option_stop = pos.initial_option_stop
                        if pos.option_target is None:
                            pos.option_target = round(fill_avg * self.cfg.default_tp_mult, 2)
                elif ob_entry is None and book_map.get((pos.symbol, pos.exchange, pos.product)) is not None:
                    # Orderbook mock/window didn't expose entry_orderid, but positionbook already holds it
                    pos.entry_status = "FILLED"
                    pos.filled_at_iso = now.isoformat(timespec="seconds")
                else:
                    # Still unfilled: cancel if spot breached spot_stop or entry_timeout_min elapsed
                    cancel_reason: Optional[str] = None
                    sp = spots.get(pos.underlying)
                    if sp is not None and sp > 0 and pos.spot_stop is not None and pos.spot_stop > 0:
                        if (sp >= pos.spot_stop) if pos.is_put else (sp <= pos.spot_stop):
                            cancel_reason = "ENTRY_SPOT_INVALIDATED"
                    if cancel_reason is None and self.cfg.entry_timeout_min > 0 and pos.opened_at_iso:
                        try:
                            o_dt = datetime.fromisoformat(pos.opened_at_iso)
                            r_dt = now.astimezone(_IST) if (o_dt.tzinfo and now.tzinfo) else now.replace(tzinfo=None)
                            if o_dt.tzinfo:
                                o_dt = o_dt.astimezone(_IST)
                            else:
                                r_dt = r_dt.replace(tzinfo=None)
                            if (r_dt - o_dt).total_seconds() / 60.0 >= self.cfg.entry_timeout_min:
                                cancel_reason = "ENTRY_TIMEOUT"
                        except ValueError:
                            pass
                    if cancel_reason:
                        self._safe_cancel_order(
                            client, pos.entry_orderid, pos.strategy,
                            dry_run=dry_run, auto_enable_analyzer=auto_enable_analyzer,
                        )
                        events.append(
                            {
                                "symbol": pos.symbol,
                                "exchange": pos.exchange,
                                "strategy": pos.strategy,
                                "action": "CANCEL_ENTRY",
                                "execution_status": "ENTRY_CANCELLED" if not dry_run else "CANCEL_SUGGESTION",
                                "orderid": pos.entry_orderid,
                                "reason": cancel_reason,
                            }
                        )
                        if not dry_run:
                            to_remove.append(key)
                        continue
                    # Do not evaluate exit SL/TP while entry order is still unfilled unless positionbook already shows it open
                    if book_map.get((pos.symbol, pos.exchange, pos.product)) is None:
                        continue
                    pos.entry_status = "FILLED"
                    pos.filled_at_iso = now.isoformat(timespec="seconds")

            # 0b. Check if resting broker SL child order already filled on exchange/OpenAlgo
            if pos.sl_orderid and pos.sl_orderid in ob_map:
                ob_sl = ob_map[pos.sl_orderid]
                sl_st = str(ob_sl.get("order_status") or "").strip().lower()
                if sl_st == "complete":
                    events.append(
                        {
                            "symbol": pos.symbol,
                            "exchange": pos.exchange,
                            "strategy": pos.strategy,
                            "action": "SELL",
                            "quantity": int(ob_sl.get("filled_quantity") or ob_sl.get("quantity") or pos.qty_remaining),
                            "price": float(ob_sl.get("average_price") or ob_sl.get("price") or pos.sl_order_trigger or 0.0),
                            "execution_status": "EXIT_FILLED_BY_BROKER_SL",
                            "orderid": pos.sl_orderid,
                            "reason": "BROKER_SL_HIT",
                        }
                    )
                    to_remove.append(key)
                    continue
                if sl_st in ("cancelled", "rejected"):
                    pos.sl_orderid = None
                    pos.sl_order_trigger = None

            b_row = book_map.get((pos.symbol, pos.exchange, pos.product))
            if b_row is not None:
                net_qty = abs(float(b_row.get("quantity") or b_row.get("netqty") or 0.0))
                if net_qty <= 0:
                    if pos.seen_open_in_book:
                        self._safe_cancel_order(
                            client, pos.sl_orderid, pos.strategy,
                            dry_run=dry_run, auto_enable_analyzer=auto_enable_analyzer,
                        )
                        to_remove.append(key)
                    continue
                pos.seen_open_in_book = True
                # Only sync net_qty when a single strategy owns that contract in OpenAlgo;
                # concurrent A/B arms sum together in sandbox_positions.
                if group_counts.get((pos.symbol, pos.exchange, pos.product), 1) <= 1:
                    pos.qty_remaining = int(round(net_qty))
                avg_px = float(b_row.get("average_price") or b_row.get("netprice") or 0.0)
                if avg_px > 0 and pos.entry_price <= 0:
                    pos.entry_price = avg_px
                    if pos.initial_option_stop is None:
                        pos.initial_option_stop = round(avg_px * (1.0 - self.cfg.default_sl_pct), 2)
                        pos.active_option_stop = pos.initial_option_stop
                    if pos.option_target is None:
                        pos.option_target = round(avg_px * self.cfg.default_tp_mult, 2)
            elif book_ok and pos.seen_open_in_book:
                self._safe_cancel_order(
                    client, pos.sl_orderid, pos.strategy,
                    dry_run=dry_run, auto_enable_analyzer=auto_enable_analyzer,
                )
                to_remove.append(key)
                continue

            opt_ltp = explicit_ltps.get(pos.symbol, 0.0)
            if opt_ltp <= 0 and b_row is not None:
                opt_ltp = float(b_row.get("ltp") or 0.0)
            if opt_ltp <= 0 and b_row is not None and client is not None:
                try:
                    q = client.quotes(pos.symbol, pos.exchange)
                    opt_ltp = float(q.get("ltp") or 0.0)
                except Exception:  # noqa: BLE001
                    opt_ltp = 0.0
            if opt_ltp <= 0:
                continue

            prev_sl = pos.active_option_stop
            spot_px = spots.get(pos.underlying)
            dec = pos.evaluate(now, opt_ltp, spot_px, self.cfg)
            if dec is None:
                if pos.active_option_stop != prev_sl:
                    events.append(
                        {
                            "symbol": pos.symbol,
                            "exchange": pos.exchange,
                            "strategy": pos.strategy,
                            "action": "TRAIL_UPDATE",
                            "execution_status": "SL_UPDATED",
                            "prev_stop": prev_sl,
                            "active_stop": pos.active_option_stop,
                            "ltp": round(opt_ltp, 2),
                            "best_opt_ltp": round(pos.best_option_ltp, 2),
                        }
                    )
                # Place or ratchet protective child SL/SL-M order on OpenAlgo/broker when enabled (single-arm)
                arm_mode = pos.exit_mode or self.cfg.mode
                if (
                    self.cfg.protect_broker_sl
                    and not dry_run
                    and client is not None
                    and pos.entry_status == "FILLED"
                    and arm_mode != "off"
                    and group_counts.get((pos.symbol, pos.exchange, pos.product), 1) <= 1
                    and pos.active_option_stop is not None
                    and pos.active_option_stop > 0
                ):
                    trig_target = round(float(pos.active_option_stop), 2)
                    sl_req = self._make_broker_sl_req(pos, pos.qty_remaining, trig_target)
                    if pos.sl_orderid is None:
                        try:
                            resp = client.place_order(sl_req, auto_enable_analyzer=auto_enable_analyzer)
                            pos.sl_orderid = str(resp.get("orderid") or (resp.get("data") or {}).get("orderid") or "")
                            pos.sl_order_trigger = trig_target
                            events.append(
                                {
                                    **sl_req.summary_dict(),
                                    "execution_status": "BROKER_SL_PLACED",
                                    "orderid": pos.sl_orderid or None,
                                    "active_stop": trig_target,
                                }
                            )
                        except Exception as exc:  # noqa: BLE001
                            events.append(
                                {
                                    "symbol": pos.symbol,
                                    "strategy": pos.strategy,
                                    "execution_status": "BROKER_SL_ERROR",
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
                    elif pos.sl_order_trigger is None or trig_target > pos.sl_order_trigger + 0.01:
                        try:
                            resp = client.modify_order(
                                pos.sl_orderid, sl_req, auto_enable_analyzer=auto_enable_analyzer,
                            )
                            old_trig = pos.sl_order_trigger
                            pos.sl_order_trigger = trig_target
                            events.append(
                                {
                                    **sl_req.summary_dict(),
                                    "execution_status": "BROKER_SL_MODIFIED",
                                    "orderid": pos.sl_orderid,
                                    "prev_stop": old_trig,
                                    "active_stop": trig_target,
                                }
                            )
                        except Exception as exc:  # noqa: BLE001
                            events.append(
                                {
                                    "symbol": pos.symbol,
                                    "strategy": pos.strategy,
                                    "execution_status": "BROKER_SL_MODIFY_ERROR",
                                    "orderid": pos.sl_orderid,
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
                continue

            pt = self.cfg.exit_pricetype.upper().strip()
            sell_req = OpenAlgoOrderRequest(
                symbol=pos.symbol,
                exchange=pos.exchange,
                action="SELL",
                quantity=dec.qty,
                pricetype=pt,
                product=pos.product,
                price=round(opt_ltp, 2) if pt == "LIMIT" else 0.0,
                strategy=pos.strategy,
                underlying=pos.underlying,
                setup=dec.reason,
                tier=pos.tier,
                option_stop=pos.active_option_stop,
                option_target=pos.option_target,
            )

            ev: Dict[str, Any] = {
                **sell_req.summary_dict(),
                "reason": dec.reason,
                "ltp": dec.opt_ltp,
                "spot_px": dec.spot_px,
                "gain_pct": dec.gain_pct,
                "best_opt_ltp": dec.best_opt_ltp,
                "active_stop": dec.active_stop,
            }
            if dry_run or client is None:
                ev["execution_status"] = "EXIT_SUGGESTION"
                ev["orderid"] = None
            else:
                try:
                    # Cancel resting protective SL child before full exit so there is never an orphan SL
                    if dec.reason != "PARTIAL_TP" and pos.sl_orderid:
                        cancelled = self._safe_cancel_order(
                            client, pos.sl_orderid, pos.strategy,
                            dry_run=False, auto_enable_analyzer=auto_enable_analyzer,
                        )
                        if not cancelled:
                            filled_ev = self._check_sl_filled_on_cancel_failure(client, pos)
                            if filled_ev is not None:
                                events.append(filled_ev)
                                pos.sl_orderid = None
                                pos.sl_order_trigger = None
                                to_remove.append(key)
                                continue
                        pos.sl_orderid = None
                        pos.sl_order_trigger = None

                    resp = client.place_order(sell_req, auto_enable_analyzer=auto_enable_analyzer)
                    ev["execution_status"] = "EXIT_EXECUTED"
                    ev["orderid"] = resp.get("orderid")
                    ev["response"] = resp
                    if dec.reason == "PARTIAL_TP":
                        pos.partial_taken = True
                        pos.qty_remaining = max(0, pos.qty_remaining - dec.qty)
                        if pos.qty_remaining <= 0:
                            to_remove.append(key)
                        elif pos.sl_orderid and pos.active_option_stop:
                            # Shrink protective SL qty & move trigger to breakeven
                            rem_sl = self._make_broker_sl_req(pos, pos.qty_remaining, pos.active_option_stop)
                            try:
                                client.modify_order(pos.sl_orderid, rem_sl, auto_enable_analyzer=auto_enable_analyzer)
                                pos.sl_order_trigger = pos.active_option_stop
                            except Exception:  # noqa: BLE001
                                pass
                    else:
                        to_remove.append(key)
                except Exception as exc:  # noqa: BLE001
                    ev["execution_status"] = "EXIT_ERROR"
                    ev["error"] = f"{type(exc).__name__}: {exc}"
            events.append(ev)

        for k in to_remove:
            self.positions.pop(k, None)
        self._save_state()
        return events

    def close_all_eod(
        self,
        client: OpenAlgoClient,
        *,
        product: Optional[str] = "MIS",
        strategy: Optional[str] = None,
        auto_enable_analyzer: bool = False,
    ) -> List[Dict[str, Any]]:
        """Close open tracked positions individually so each arm keeps its strategy tag.

        OpenAlgo's ``/closeposition`` stamps ``strategy='AUTO_SQUARE_OFF'`` across all
        merged positions; placing per-position ``SELL MARKET`` exits preserves
        ``tvlab_weak__dynamic``, ``tvlab_weak__static``, ``tvlab_weak__off`` in ``sandbox_trades``.

        ``strategy`` limits exits to that tag (including its ``__<exit_mode>`` A/B
        variants); omit it to close every tracked position.
        """
        if not self.positions:
            return []

        wanted = (strategy or "").strip().lower()

        book_map: Dict[Tuple[str, str, str], float] = {}
        try:
            for p in client.positionbook():
                sym = str(p.get("symbol") or "").strip().upper()
                exch = str(p.get("exchange") or "").strip().upper()
                prod = str(p.get("product") or "").strip().upper()
                qty = abs(float(p.get("quantity") or p.get("netqty") or 0.0))
                if sym and qty > 0:
                    book_map[(sym, exch, prod)] = qty
        except Exception:  # noqa: BLE001
            return []

        events: List[Dict[str, Any]] = []
        to_remove: List[Tuple[str, str, str, str]] = []
        for key, pos in list(self.positions.items()):
            if product and pos.product.upper() != product.upper():
                continue
            if wanted:
                tag = pos.strategy.strip().lower()
                if tag != wanted and not tag.startswith(wanted + "__"):
                    continue
            if pos.qty_remaining <= 0:
                to_remove.append(key)
                continue
            open_qty = book_map.get((pos.symbol, pos.exchange, pos.product), 0.0)
            if open_qty <= 0:
                continue
            sell_qty = min(int(pos.qty_remaining), int(round(open_qty)))
            if sell_qty <= 0:
                continue
            if pos.sl_orderid:
                cancelled = self._safe_cancel_order(
                    client, pos.sl_orderid, pos.strategy,
                    dry_run=False, auto_enable_analyzer=auto_enable_analyzer,
                )
                if not cancelled:
                    filled_ev = self._check_sl_filled_on_cancel_failure(client, pos)
                    if filled_ev is not None:
                        events.append(filled_ev)
                        to_remove.append(key)
                        continue
            sell_req = OpenAlgoOrderRequest(
                symbol=pos.symbol,
                exchange=pos.exchange,
                action="SELL",
                quantity=sell_qty,
                pricetype="MARKET",
                product=pos.product,
                price=0.0,
                strategy=pos.strategy,
                underlying=pos.underlying,
                setup="EOD_SQUAREOFF",
                tier=pos.tier,
            )
            resp = client.place_order(sell_req, auto_enable_analyzer=auto_enable_analyzer)
            book_map[(pos.symbol, pos.exchange, pos.product)] = max(0.0, open_qty - sell_qty)
            events.append(
                {
                    **sell_req.summary_dict(),
                    "action": "CLOSE_EOD_TAGGED",
                    "execution_status": "EOD_EXIT_EXECUTED",
                    "orderid": resp.get("orderid"),
                    "response": resp,
                }
            )
            to_remove.append(key)

        for k in to_remove:
            self.positions.pop(k, None)
        self._save_state()
        return events
