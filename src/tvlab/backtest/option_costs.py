"""Indian F&O statutory charges, discrete lot sizing, and stop-viability helpers.

Extracted cleanly from live execution rules so both the option-buying
simulator (:mod:`tvlab.backtest.options_sim`) and the live scanner
(:mod:`tvlab.screener.options_scan`) account for flat per-order brokerage,
GST, STT, exchange transaction charges, SEBI fees, stamp duty, IPFT,
discrete lot multiples, and bid-ask noise around option stops.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple


@dataclass(frozen=True)
class ChargesConfig:
    """Per-order statutory and brokerage charge schedule for Indian options."""

    brokerage_per_order_rupees: float = 20.0
    gst_rate_pct: float = 18.0
    stt_sell_rate_pct: float = 0.0625
    exchange_transaction_charge_rate_pct: float = 0.053
    sebi_turnover_fee_rate_pct: float = 0.0001
    stamp_duty_buy_rate_pct: float = 0.003
    ipft_rate_pct: float = 0.0005

    @classmethod
    def from_file(cls, path: str | Path) -> "ChargesConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            brokerage_per_order_rupees=float(raw.get("brokerage_per_order_rupees", 20.0)),
            gst_rate_pct=float(raw.get("gst_rate_pct", 18.0)),
            stt_sell_rate_pct=float(raw.get("stt_sell_rate_pct", 0.0625)),
            exchange_transaction_charge_rate_pct=float(
                raw.get("exchange_transaction_charge_rate_pct", 0.053)
            ),
            sebi_turnover_fee_rate_pct=float(raw.get("sebi_turnover_fee_rate_pct", 0.0001)),
            stamp_duty_buy_rate_pct=float(raw.get("stamp_duty_buy_rate_pct", 0.003)),
            ipft_rate_pct=float(raw.get("ipft_rate_pct", 0.0005)),
        )


@dataclass(frozen=True)
class CostBreakdown:
    """Itemised round-trip or single-leg rupee charges."""

    brokerage: float
    gst: float
    stt: float
    exchange_transaction_charges: float
    sebi_charges: float
    stamp_duty: float
    ipft: float
    total: float


class CostCalculator:
    """Exact rupee brokerage + statutory tax model for long options."""

    def __init__(self, charges: Optional[ChargesConfig] = None) -> None:
        self.charges = charges or ChargesConfig()

    def buy_cost(self, buy_value: float) -> CostBreakdown:
        """Charges incurred on the buy entry leg (1 order + stamp + turnover)."""
        v = max(0.0, float(buy_value))
        c = self.charges
        brokerage = c.brokerage_per_order_rupees if v > 0 else 0.0
        gst = brokerage * c.gst_rate_pct / 100.0
        exch = v * c.exchange_transaction_charge_rate_pct / 100.0
        sebi = v * c.sebi_turnover_fee_rate_pct / 100.0
        stamp = v * c.stamp_duty_buy_rate_pct / 100.0
        ipft = v * c.ipft_rate_pct / 100.0
        total = brokerage + gst + exch + sebi + stamp + ipft
        return CostBreakdown(brokerage, gst, 0.0, exch, sebi, stamp, ipft, total)

    def sell_cost(self, sell_value: float) -> CostBreakdown:
        """Charges incurred on the sell exit leg (1 order + STT + turnover)."""
        v = max(0.0, float(sell_value))
        c = self.charges
        brokerage = c.brokerage_per_order_rupees if v > 0 else 0.0
        gst = brokerage * c.gst_rate_pct / 100.0
        stt = v * c.stt_sell_rate_pct / 100.0
        exch = v * c.exchange_transaction_charge_rate_pct / 100.0
        sebi = v * c.sebi_turnover_fee_rate_pct / 100.0
        ipft = v * c.ipft_rate_pct / 100.0
        total = brokerage + gst + stt + exch + sebi + 0.0 + ipft
        return CostBreakdown(brokerage, gst, stt, exch, sebi, 0.0, ipft, total)

    def round_trip_cost(self, buy_value: float, sell_value: float) -> CostBreakdown:
        """Combined buy + sell statutory and brokerage cost in rupees."""
        b = self.buy_cost(buy_value)
        s = self.sell_cost(sell_value)
        return CostBreakdown(
            brokerage=b.brokerage + s.brokerage,
            gst=b.gst + s.gst,
            stt=s.stt,
            exchange_transaction_charges=b.exchange_transaction_charges + s.exchange_transaction_charges,
            sebi_charges=b.sebi_charges + s.sebi_charges,
            stamp_duty=b.stamp_duty,
            ipft=b.ipft + s.ipft,
            total=b.total + s.total,
        )


@dataclass(frozen=True)
class LotSizingResult:
    """Discrete integer-lot sizing and round-trip cost impact for one option trade."""

    lots: int
    quantity: int
    lot_size: int
    notional_inr: float
    planned_risk_inr: float
    est_rt_cost_inr: float
    cost_pct_of_prem: float
    viable: bool
    reason: str = ""


def minimum_viable_stop(spread_points: float, tick_size: float = 0.05) -> float:
    """Minimum stop distance so bid-ask bounce alone does not trigger the stop.

    Enforces ``stop >= 2 * spread + 2 * tick_size``.
    """
    return max(2.0 * max(float(spread_points), 0.0) + 2.0 * max(float(tick_size), 0.0), 0.0)


def premium_stop_pct_for_delta(
    delta: float,
    base_pct: float = 0.40,
    ref_delta: float = 0.65,
    min_pct: float = 0.10,
    max_pct: float = 0.80,
) -> float:
    """Moneyness-aware premium stop loss fraction for a long option.

    A flat fraction of premium is delta-blind. Losing 40% of premium means a very
    different *spot* move for a low-delta (OTM) option - small premium, highly
    nonlinear gamma - than for an ITM one. Rescaling the base fraction by
    ``ref_delta / delta`` expresses the stop in spot-equivalent terms across
    moneynesses, clamped to ``[min_pct, max_pct]``.

    ``ref_delta`` is the strategy's target delta (the strike chosen for it); the
    fraction the position gives up before stopping scales inversely with delta.
    """
    d = abs(float(delta or 0.0))
    if d <= 0:
        return float(base_pct)
    pct = float(base_pct) * (float(ref_delta) / d)
    return float(min(max(pct, float(min_pct)), float(max_pct)))


def resolve_lot_size(
    symbol: str,
    record: Optional[Mapping[str, Any]] = None,
    leg: Optional[Mapping[str, Any]] = None,
    lot_map: Optional[Mapping[str, int]] = None,
) -> Optional[int]:
    """Resolve contract lot size from live leg/record fields or caller map.

    Checks the option leg first, then the outer chain record, then an
    explicit caller mapping (e.g. loaded from broker instrument master).
    Returns ``None`` rather than guessing if no authoritative source carried it.
    """
    for src in (leg, record):
        if not isinstance(src, Mapping):
            continue
        for key in ("marketLot", "lotSize", "lot_size", "LOT_SIZE"):
            val = src.get(key)
            try:
                iv = int(float(val))
            except (TypeError, ValueError):
                iv = 0
            if iv > 0:
                return iv
    if lot_map:
        key = str(symbol).replace(".NS", "").upper().strip()
        try:
            iv = int(lot_map.get(key) or 0)
        except (TypeError, ValueError):
            iv = 0
        if iv > 0:
            return iv
    return None


def estimate_option_rt_cost(
    entry_premium: float,
    exit_premium: float,
    quantity: int,
    charges: Optional[ChargesConfig] = None,
) -> Tuple[CostBreakdown, float]:
    """Compute rupee round-trip cost and % of entry option premium value."""
    buy_val = max(0.0, float(entry_premium)) * max(int(quantity), 0)
    sell_val = max(0.0, float(exit_premium)) * max(int(quantity), 0)
    bd = CostCalculator(charges).round_trip_cost(buy_val, sell_val)
    pct = (bd.total / buy_val * 100.0) if buy_val > 0 else 0.0
    return bd, pct


def size_option_lots(
    *,
    equity: float,
    entry_premium: float,
    premium_stop_pct: float,
    max_premium_pct: float,
    risk_per_trade: float,
    lot_size: int,
    spread_points: float = 0.0,
    tick_size: float = 0.05,
    charges: Optional[ChargesConfig] = None,
) -> LotSizingResult:
    """Size an option purchase into integer lots obeying risk, budget, and spread floor."""
    ls = max(int(lot_size), 1)
    if equity <= 0 or entry_premium <= 0:
        return LotSizingResult(0, 0, ls, 0.0, 0.0, 0.0, 0.0, False, "invalid_inputs")

    stop_pts = entry_premium * max(float(premium_stop_pct), 0.01)
    min_stop = minimum_viable_stop(spread_points, tick_size)
    bd1, pct1 = estimate_option_rt_cost(entry_premium, entry_premium, ls, charges=charges)
    lot_notional = entry_premium * ls
    if stop_pts < min_stop:
        return LotSizingResult(
            0, ls, ls, round(lot_notional, 2), round(stop_pts * ls, 2),
            round(bd1.total, 2), round(pct1, 2), False,
            f"stop_inside_spread({stop_pts:.2f}<{min_stop:.2f})",
        )

    risk_budget = float(equity) * max(float(risk_per_trade), 0.0)
    prem_cap = float(equity) * max(float(max_premium_pct), 0.0)
    allowed_notional = min(risk_budget / max(float(premium_stop_pct), 0.05), prem_cap)
    lots = int(math.floor(allowed_notional / lot_notional)) if lot_notional > 0 else 0
    if lots < 1:
        return LotSizingResult(
            0, ls, ls, round(lot_notional, 2), round(stop_pts * ls, 2),
            round(bd1.total, 2), round(pct1, 2), False,
            "below_one_lot",
        )

    qty = lots * ls
    notional = entry_premium * qty
    planned_risk = stop_pts * qty
    bd, pct = estimate_option_rt_cost(entry_premium, entry_premium, qty, charges=charges)
    return LotSizingResult(
        lots=lots,
        quantity=qty,
        lot_size=ls,
        notional_inr=round(notional, 2),
        planned_risk_inr=round(planned_risk, 2),
        est_rt_cost_inr=round(bd.total, 2),
        cost_pct_of_prem=round(pct, 2),
        viable=True,
        reason="",
    )


def vol_regime_size_multiplier(
    score: Optional[float],
    *,
    cheap_at: float = 0.0,
    rich_at: float = 1.0,
    min_mult: float = 0.5,
    max_mult: float = 1.5,
) -> float:
    """Position-size multiplier from a vol-richness score.

    ``score`` is any monotone richness measure on a known scale: the simulator
    passes an RV percentile rank (0..1), the live scan passes its IV/RV ratio.
    Cheap vol (``score <= cheap_at``) gets ``max_mult``; rich vol
    (``score >= rich_at``) gets ``min_mult``; the range in between is linear.

    A missing/non-finite score (warmup, no IV quote) is neutral (1.0): sizing is
    never changed on absent data. The multiplier scales the risk budget only -
    the premium cap in :func:`size_option_lots` (and in the simulator's
    ``max_premium_pct``) still binds, so a mis-set multiplier cannot breach the
    premium mandate.
    """
    if score is None:
        return 1.0
    s = float(score)
    if not math.isfinite(s):
        return 1.0
    lo, hi = float(cheap_at), float(rich_at)
    if hi <= lo:
        return 1.0
    t = min(max((s - lo) / (hi - lo), 0.0), 1.0)
    return float(max_mult) + t * (float(min_mult) - float(max_mult))
