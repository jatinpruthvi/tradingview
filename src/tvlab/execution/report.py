"""Multi-scanner paper-trading performance scorecard from OpenAlgo ``sandbox.db``.

OpenAlgo stores every Analyzer Mode execution historically in SQLite tables
(``sandbox_trades``, ``sandbox_orders``, ``sandbox_positions``) tagged by
``strategy`` (for example ``tvlab_strong``, ``tvlab_weak``, ``tvlab_high``,
``tvlab_delivery``, ``tvlab_swing_opt``).  Unlike ``/api/v1/tradebook``, which
only returns today's fills, querying ``sandbox.db`` lets us evaluate months of
paper-trading runs side by side across all scanners.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

_IST = ZoneInfo("Asia/Kolkata")

CANONICAL_TIERS: Tuple[str, ...] = (
    "STRONG",
    "WEAK",
    "HIGH",
    "DELIVERY",
    "SWING_OPT",
)

_TIER_SUFFIXES: Dict[str, str] = {
    "_strong": "STRONG",
    "_weak": "WEAK",
    "_high": "HIGH",
    "_delivery": "DELIVERY",
    "_swing_opt": "SWING_OPT",
}


def resolve_default_sandbox_db() -> Path:
    """Locate OpenAlgo's ``sandbox.db`` (env override -> repo vendor -> cwd)."""
    env_path = os.environ.get("OPENALGO_SANDBOX_DB", "").strip()
    if env_path:
        return Path(env_path)
    repo_candidate = Path(__file__).resolve().parents[3] / "vendor" / "openalgo" / "db" / "sandbox.db"
    if repo_candidate.exists():
        return repo_candidate
    cwd_candidate = Path.cwd() / "vendor" / "openalgo" / "db" / "sandbox.db"
    if cwd_candidate.exists():
        return cwd_candidate
    return repo_candidate


DEFAULT_SANDBOX_DB_PATH = resolve_default_sandbox_db()


def resolve_default_live_trades_path() -> Path:
    """Locate local archived OpenAlgo live tradebook JSONL."""
    env_path = os.environ.get("TVLAB_LIVE_TRADES", "").strip()
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parents[3] / "data" / "cache" / "live_trades.jsonl"


DEFAULT_LIVE_TRADES_PATH = resolve_default_live_trades_path()


def _normalize_live_trade(
    row: Mapping[str, Any],
    *,
    default_strategy: str = "tvlab",
) -> Dict[str, Any]:
    """Normalize an OpenAlgo ``/api/v1/tradebook`` fill into ``sandbox_trades`` shape."""
    px = row.get("average_price")
    if px is None or float(px or 0) <= 0:
        px = row.get("price") or row.get("fill_price") or 0.0
    ts = str(row.get("trade_timestamp") or row.get("timestamp") or row.get("fill_timestamp") or "").strip()
    if not ts:
        ts = datetime.now(_IST).strftime("%Y-%m-%d %H:%M:%S")
    return {
        "id": row.get("id") or 0,
        "tradeid": str(row.get("tradeid") or row.get("trade_id") or "").strip(),
        "orderid": str(row.get("orderid") or row.get("order_id") or "").strip(),
        "symbol": str(row.get("symbol") or "").strip().upper(),
        "exchange": str(row.get("exchange") or "NFO").strip().upper(),
        "action": str(row.get("action") or row.get("transaction_type") or "").strip().upper(),
        "quantity": abs(float(row.get("quantity") or row.get("filled_quantity") or 0.0)),
        "price": float(px or 0.0),
        "product": str(row.get("product") or "MIS").strip().upper(),
        "strategy": str(row.get("strategy") or default_strategy).strip() or default_strategy,
        "trade_timestamp": ts,
        "total_charges": float(row.get("total_charges") or row.get("charges") or 0.0),
    }


def _live_trade_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    tid = str(row.get("tradeid") or "").strip()
    oid = str(row.get("orderid") or "").strip()
    return (
        tid,
        oid,
        str(row.get("trade_timestamp") or "").strip(),
        str(row.get("symbol") or "").strip().upper(),
        str(row.get("action") or "").strip().upper(),
        round(float(row.get("quantity") or 0.0), 4),
        round(float(row.get("price") or 0.0), 4),
        str(row.get("strategy") or "").strip(),
    )


def load_live_trade_archive(archive_path: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    """Read archived live broker fills from ``live_trades.jsonl``."""
    p = Path(archive_path) if archive_path is not None else resolve_default_live_trades_path()
    if not p.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if isinstance(rec, dict):
                rows.append(_normalize_live_trade(rec))
        except json.JSONDecodeError:
            continue
    return rows


def load_historical_trades_for_attribution(
    *,
    db_path: Optional[str | Path] = None,
    live_trades_path: Optional[str | Path] = None,
) -> List[Dict[str, Any]]:
    """Read local Sandbox + archived Live fills for prior-day ``NRML``/``CNC`` attribution."""
    out: List[Dict[str, Any]] = []
    resolved_db = Path(db_path) if db_path is not None else resolve_default_sandbox_db()
    if resolved_db.exists():
        try:
            trades, _, _ = _read_sqlite_tables(resolved_db)
            out.extend(trades)
        except Exception:  # noqa: BLE001
            pass
    lt_path = Path(live_trades_path) if live_trades_path is not None else resolve_default_live_trades_path()
    if lt_path.exists():
        try:
            out.extend(load_live_trade_archive(lt_path))
        except Exception:  # noqa: BLE001
            pass
    return out


def archive_live_trades(
    client: Any,
    *,
    archive_path: Optional[str | Path] = None,
    default_strategy: str = "tvlab",
) -> int:
    """Append today's OpenAlgo ``tradebook()`` fills to ``live_trades.jsonl`` deduplicated."""
    p = Path(archive_path) if archive_path is not None else resolve_default_live_trades_path()
    fills = client.tradebook()
    if not fills:
        return 0
    existing = load_live_trade_archive(p)
    seen = {_live_trade_key(r) for r in existing}
    to_add: List[Dict[str, Any]] = []
    for raw in fills:
        norm = _normalize_live_trade(raw, default_strategy=default_strategy)
        if not norm["symbol"] or norm["action"] not in ("BUY", "SELL") or norm["quantity"] <= 0:
            continue
        k = _live_trade_key(norm)
        if k not in seen:
            seen.add(k)
            to_add.append(norm)
    if not to_add:
        return 0
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        for row in to_add:
            fh.write(json.dumps(row, default=str) + "\n")
    return len(to_add)


def _split_strategy_exit_mode(strategy: str) -> Tuple[str, str]:
    raw = str(strategy or "").strip()
    low = raw.lower()
    for mode in ("dynamic", "static", "off"):
        sep = f"__{mode}"
        if low.endswith(sep):
            return raw[: -len(sep)], mode.upper()
    return raw, "DEFAULT"


def strategy_to_exit_mode(strategy: str) -> str:
    """Extract A/B exit mode tag (e.g. ``tvlab_weak__dynamic`` -> ``DYNAMIC``)."""
    _, mode = _split_strategy_exit_mode(strategy)
    return mode


def strategy_to_tier(strategy: str, *, base_strategy: str = "tvlab") -> str:
    """Map an OpenAlgo strategy tag such as ``tvlab_weak__dynamic`` to ``WEAK``."""
    stripped, _ = _split_strategy_exit_mode(strategy)
    if not stripped:
        return "UNKNOWN"
    low = stripped.lower()
    for suffix, tier in _TIER_SUFFIXES.items():
        if low.endswith(suffix):
            return tier
    if base_strategy and low == base_strategy.strip().lower():
        return "LEGACY"
    return stripped.upper()


def _parse_ts(value: Any) -> Optional[datetime]:
    """Parse OpenAlgo SQLite timestamp strings into naive IST datetimes."""
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
        return dt.astimezone(_IST).replace(tzinfo=None) if dt.tzinfo else dt
    s = str(value).strip()
    if not s:
        return None
    # Try standard OpenAlgo formats and ISO-8601 variants
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%d-%m-%Y %H:%M:%S",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.astimezone(_IST).replace(tzinfo=None) if dt.tzinfo else dt
    except ValueError:
        return None


@dataclass
class ClosedTrade:
    """One FIFO-matched round-trip paper trade."""

    strategy: str
    tier: str
    symbol: str
    exchange: str
    product: str
    side: str  # opening side: BUY (long) or SELL (short)
    qty: float
    entry_price: float
    exit_price: float
    entry_ts: str
    exit_ts: str
    gross_pnl: float
    charges: float
    net_pnl: float
    exit_mode: str = "DEFAULT"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OpenPositionInfo:
    """Snapshot of an open position in ``sandbox_positions`` or unmatched FIFO lot."""

    symbol: str
    exchange: str
    product: str
    quantity: float
    average_price: float
    ltp: float
    pnl: float
    accumulated_realized_pnl: float
    strategy: str = ""
    tier: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScannerMetrics:
    """Aggregated performance scorecard for one scanner tier / strategy."""

    tier: str
    strategy: str
    exit_mode: str = "DEFAULT"
    orders_total: int = 0
    orders_filled: int = 0
    orders_rejected: int = 0
    fills: int = 0
    round_trips: int = 0
    open_positions: int = 0
    wins: int = 0
    losses: int = 0
    breakeven: int = 0
    win_rate_pct: Optional[float] = None
    gross_pnl: float = 0.0
    charges: float = 0.0
    net_pnl: float = 0.0
    avg_win: Optional[float] = None
    avg_loss: Optional[float] = None
    profit_factor: Optional[float] = None
    expectancy: Optional[float] = None
    max_drawdown: float = 0.0
    signals_logged: int = 0
    signals_approved: int = 0
    approval_rate_pct: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScannerScorecard:
    """Full comparison report across all scanners."""

    db_path: str
    db_exists: bool
    days: Optional[int]
    strategy_prefix: Optional[str]
    generated_at_ist: str
    scanners: List[ScannerMetrics] = field(default_factory=list)
    closed_trades: List[ClosedTrade] = field(default_factory=list)
    open_positions: List[OpenPositionInfo] = field(default_factory=list)
    exit_mode_summary: List[Dict[str, Any]] = field(default_factory=list)
    scan_log_summary: List[Dict[str, Any]] = field(default_factory=list)
    best_scanner: Optional[str] = None
    best_exit_mode: Optional[str] = None
    totals: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "db_path": self.db_path,
            "db_exists": self.db_exists,
            "days": self.days,
            "strategy_prefix": self.strategy_prefix,
            "generated_at_ist": self.generated_at_ist,
            "best_scanner": self.best_scanner,
            "best_exit_mode": self.best_exit_mode,
            "totals": dict(self.totals),
            "scanners": [s.to_dict() for s in self.scanners],
            "exit_mode_summary": list(self.exit_mode_summary),
            "closed_trades": [t.to_dict() for t in self.closed_trades],
            "open_positions": [p.to_dict() for p in self.open_positions],
            "scan_log_summary": list(self.scan_log_summary),
        }


def _compute_max_drawdown(pnls: Iterable[float]) -> float:
    """Peak-to-trough maximum drawdown (positive magnitude) over realized PnLs."""
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for pnl in pnls:
        equity += float(pnl)
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > max_dd:
            max_dd = dd
    return round(max_dd, 2)


def match_fifo_round_trips(
    trades: Sequence[Mapping[str, Any]],
    *,
    base_strategy: str = "tvlab",
) -> Tuple[List[ClosedTrade], Dict[str, int]]:
    """Pair OpenAlgo fill rows into FIFO round-trip trades per strategy.

    Returns ``(closed_trades, open_position_count_by_strategy)``.
    """
    def _sort_key(row: Mapping[str, Any]) -> Tuple[datetime, str, int]:
        ts_raw = str(row.get("trade_timestamp") or "")
        dt = _parse_ts(ts_raw) or datetime.min
        try:
            row_id = int(row.get("id") or 0)
        except (TypeError, ValueError):
            row_id = 0
        return (dt, ts_raw, row_id)

    ordered = sorted(trades, key=_sort_key)
    lots: Dict[Tuple[str, str, str, str], Deque[Dict[str, Any]]] = defaultdict(deque)
    closed: List[ClosedTrade] = []

    for row in ordered:
        strategy = str(row.get("strategy") or base_strategy).strip() or base_strategy
        symbol = str(row.get("symbol") or "").strip().upper()
        exchange = str(row.get("exchange") or "").strip().upper()
        product = str(row.get("product") or "").strip().upper()
        action = str(row.get("action") or "").strip().upper()
        if not symbol or action not in ("BUY", "SELL"):
            continue
        try:
            qty = abs(float(row.get("quantity") or 0.0))
            price = float(row.get("price") or 0.0)
            charges = float(row.get("total_charges") or 0.0)
        except (TypeError, ValueError):
            continue
        if qty <= 0:
            continue

        ts_raw = str(row.get("trade_timestamp") or "")
        charge_per_unit = charges / qty if qty > 0 else 0.0
        book_key = (strategy, symbol, exchange, product)
        queue = lots[book_key]
        rem = qty
        tier = strategy_to_tier(strategy, base_strategy=base_strategy)
        exit_mode = strategy_to_exit_mode(strategy)

        while rem > 1e-9 and queue and queue[0]["side"] != action:
            lot = queue[0]
            matched = min(rem, lot["qty"])
            if lot["side"] == "BUY" and action == "SELL":
                gross = (price - lot["price"]) * matched
            else:
                gross = (lot["price"] - price) * matched
            matched_charges = (lot["charge_per_unit"] + charge_per_unit) * matched
            net = gross - matched_charges
            closed.append(
                ClosedTrade(
                    strategy=strategy,
                    tier=tier,
                    symbol=symbol,
                    exchange=exchange,
                    product=product,
                    side=lot["side"],
                    qty=round(matched, 6),
                    entry_price=round(lot["price"], 4),
                    exit_price=round(price, 4),
                    entry_ts=lot["ts"],
                    exit_ts=ts_raw,
                    gross_pnl=round(gross, 2),
                    charges=round(matched_charges, 2),
                    net_pnl=round(net, 2),
                    exit_mode=exit_mode,
                )
            )
            lot["qty"] -= matched
            rem -= matched
            if lot["qty"] <= 1e-9:
                queue.popleft()

        if rem > 1e-9:
            queue.append(
                {
                    "side": action,
                    "qty": rem,
                    "price": price,
                    "charge_per_unit": charge_per_unit,
                    "ts": ts_raw,
                }
            )

    open_counts: Dict[str, int] = defaultdict(int)
    for (strategy, _sym, _exch, _prod), queue in lots.items():
        net_open = sum(item["qty"] for item in queue)
        if net_open > 1e-9:
            open_counts[strategy] += 1

    return closed, dict(open_counts)


def summarize_scan_log_by_tier(
    log_path: Optional[str | Path],
    *,
    days: Optional[int] = None,
    now_ist: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Aggregate ``scan_log.jsonl`` rows per ``tier`` (approvals + forward bps)."""
    if log_path is None:
        return []
    p = Path(log_path)
    if not p.exists():
        return []

    from tvlab.screener.scan_log import load_scan_log

    df = load_scan_log(p)
    if df.empty:
        return []

    work = df.copy()
    if days is not None and days > 0:
        ref_now = (now_ist or datetime.now(_IST)).replace(tzinfo=None)
        cutoff = ref_now - timedelta(days=int(days))
        ts_col = "scanned_at" if "scanned_at" in work.columns else "as_of_ist"
        if ts_col in work.columns:
            parsed = work[ts_col].map(_parse_ts)
            mask = parsed.map(lambda dt: dt is None or dt >= cutoff)
            work = work[mask]
        if work.empty:
            return []

    if "tier" not in work.columns:
        work["tier"] = "STRONG"
    work["tier"] = work["tier"].fillna("STRONG").astype(str).str.strip().replace("", "STRONG").str.upper()

    fwd_cols = [c for c in work.columns if str(c).startswith("fwd_") and str(c).endswith("_bp")]
    out: List[Dict[str, Any]] = []
    for tier, grp in work.groupby("tier", sort=False):
        n_total = int(len(grp))
        if "approved" in grp.columns:
            n_approved = int(grp["approved"].fillna(False).astype(bool).sum())
        else:
            n_approved = 0
        if "weak_approved" in grp.columns:
            n_weak = int(grp["weak_approved"].fillna(False).astype(bool).sum())
        else:
            n_weak = 0
        row: Dict[str, Any] = {
            "tier": str(tier),
            "signals_logged": n_total,
            "signals_approved": n_approved,
            "signals_weak": n_weak,
            "approval_rate_pct": round((n_approved / n_total) * 100.0, 1) if n_total else None,
        }
        for fc in fwd_cols:
            vals = grp[fc].dropna()
            if len(vals) > 0:
                row[f"mean_{fc}"] = round(float(vals.astype(float).mean()), 1)
                row[f"hit_{fc}_pct"] = round(float((vals.astype(float) > 0).mean() * 100.0), 1)
        out.append(row)
    return out


def _strategy_matches(strategy: str, prefix: Optional[str]) -> bool:
    if not prefix:
        return True
    p = prefix.strip().lower()
    s = str(strategy or "").strip().lower()
    return s == p or s.startswith(f"{p}_")


def _read_sqlite_tables(
    db_path: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Read trades, orders, positions from OpenAlgo ``sandbox.db`` read-only."""
    if not db_path.exists():
        return [], [], []
    uri = f"file:{db_path.resolve()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    except sqlite3.Error:
        conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        tables = {
            str(r[0])
            for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        trades = (
            [dict(r) for r in cur.execute("SELECT * FROM sandbox_trades").fetchall()]
            if "sandbox_trades" in tables
            else []
        )
        orders = (
            [dict(r) for r in cur.execute("SELECT * FROM sandbox_orders").fetchall()]
            if "sandbox_orders" in tables
            else []
        )
        positions = (
            [dict(r) for r in cur.execute("SELECT * FROM sandbox_positions").fetchall()]
            if "sandbox_positions" in tables
            else []
        )
        return trades, orders, positions
    finally:
        conn.close()


def _tier_sort_rank(tier: str, strategy: str) -> Tuple[int, str]:
    try:
        return (CANONICAL_TIERS.index(tier), strategy)
    except ValueError:
        if tier == "LEGACY":
            return (len(CANONICAL_TIERS), strategy)
        return (len(CANONICAL_TIERS) + 1, strategy)


def _summarize_closed_trades(strat_closed: Sequence[ClosedTrade]) -> Dict[str, Any]:
    round_trips = len(strat_closed)
    wins_list = [c.net_pnl for c in strat_closed if c.net_pnl > 0]
    losses_list = [c.net_pnl for c in strat_closed if c.net_pnl < 0]
    breakeven = sum(1 for c in strat_closed if c.net_pnl == 0)

    wins = len(wins_list)
    losses = len(losses_list)
    win_rate = round((wins / round_trips) * 100.0, 1) if round_trips > 0 else None

    gross_pnl = round(sum(c.gross_pnl for c in strat_closed), 2)
    charges = round(sum(c.charges for c in strat_closed), 2)
    net_pnl = round(sum(c.net_pnl for c in strat_closed), 2)

    avg_win = round(sum(wins_list) / wins, 2) if wins > 0 else None
    avg_loss = round(sum(losses_list) / losses, 2) if losses > 0 else None
    total_loss_mag = abs(sum(losses_list))
    profit_factor = (
        round(sum(wins_list) / total_loss_mag, 2)
        if total_loss_mag > 1e-9
        else None
    )
    expectancy = round(net_pnl / round_trips, 2) if round_trips > 0 else None
    max_dd = _compute_max_drawdown(c.net_pnl for c in strat_closed)
    return {
        "round_trips": round_trips,
        "wins": wins,
        "losses": losses,
        "breakeven": breakeven,
        "win_rate_pct": win_rate,
        "gross_pnl": gross_pnl,
        "charges": charges,
        "net_pnl": net_pnl,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
        "max_drawdown": max_dd,
    }


def build_scanner_report(
    *,
    db_path: Optional[str | Path] = None,
    live_trades_path: Optional[str | Path] = None,
    source: str = "auto",
    days: Optional[int] = None,
    strategy_prefix: Optional[str] = "tvlab",
    scan_log_path: Optional[str | Path] = None,
    include_empty_tiers: bool = False,
    now_ist: Optional[datetime] = None,
) -> ScannerScorecard:
    """Build a multi-scanner performance scorecard from OpenAlgo ``sandbox.db`` and/or archived live trades.

    Parameters
    ----------
    db_path:
        Path to OpenAlgo's ``sandbox.db`` (defaults to ``vendor/openalgo/db/sandbox.db``).
    live_trades_path:
        Optional JSONL archive written by :func:`archive_live_trades` for Live Broker Mode.
    source:
        ``"sandbox"``, ``"live"``, ``"both"``, or ``"auto"`` (uses ``sandbox.db`` plus
        any archived live trades when present).
    days:
        Optional lookback window in calendar days relative to ``now_ist``.
    strategy_prefix:
        Filter to strategies matching ``<prefix>`` or ``<prefix>_<tier>`` (pass
        ``None`` or ``""`` to include every strategy in ``sandbox.db``).
    scan_log_path:
        Optional JSONL signal log to merge signal approval / forward-return stats.
    include_empty_tiers:
        When True and ``strategy_prefix`` is set, include canonical zero-trade tiers.
    """
    resolved_db = Path(db_path) if db_path is not None else resolve_default_sandbox_db()
    ref_now = (now_ist or datetime.now(_IST))
    ref_naive = ref_now.astimezone(_IST).replace(tzinfo=None) if ref_now.tzinfo else ref_now
    cutoff: Optional[datetime] = (
        ref_naive - timedelta(days=int(days)) if (days is not None and days > 0) else None
    )
    base_strategy = (strategy_prefix or "tvlab").strip() or "tvlab"
    src_mode = (source or "auto").strip().lower()

    if src_mode == "live":
        raw_trades, raw_orders, raw_positions = [], [], []
    else:
        raw_trades, raw_orders, raw_positions = _read_sqlite_tables(resolved_db)

    live_rows = (
        load_live_trade_archive(live_trades_path)
        if (src_mode in ("live", "both", "auto") and live_trades_path is not None)
        else []
    )
    combined_trades = list(raw_trades) + list(live_rows)

    def _keep_row(row: Mapping[str, Any], ts_col: str) -> bool:
        strat = str(row.get("strategy") or "").strip()
        if not _strategy_matches(strat, strategy_prefix):
            return False
        if cutoff is not None:
            dt = _parse_ts(row.get(ts_col))
            if dt is not None and dt < cutoff:
                return False
        return True

    trades = [r for r in combined_trades if _keep_row(r, "trade_timestamp")]
    orders = [r for r in raw_orders if _keep_row(r, "order_timestamp")]

    closed_trades, open_counts = match_fifo_round_trips(trades, base_strategy=base_strategy)

    # Collect known strategies
    strategies: set[str] = set()
    for r in trades:
        strategies.add(str(r.get("strategy") or base_strategy).strip() or base_strategy)
    for r in orders:
        strategies.add(str(r.get("strategy") or base_strategy).strip() or base_strategy)
    if include_empty_tiers:
        for tier in CANONICAL_TIERS:
            strategies.add(f"{base_strategy}_{tier.lower()}")

    log_summary = summarize_scan_log_by_tier(scan_log_path, days=days, now_ist=ref_now)
    log_by_tier = {row["tier"]: row for row in log_summary}
    if include_empty_tiers:
        for t in log_by_tier:
            if t in CANONICAL_TIERS:
                strategies.add(f"{base_strategy}_{t.lower()}")

    orders_by_strat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for o in orders:
        s = str(o.get("strategy") or base_strategy).strip() or base_strategy
        orders_by_strat[s].append(o)

    trades_by_strat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in trades:
        s = str(t.get("strategy") or base_strategy).strip() or base_strategy
        trades_by_strat[s].append(t)

    closed_by_strat: Dict[str, List[ClosedTrade]] = defaultdict(list)
    for ct in closed_trades:
        closed_by_strat[ct.strategy].append(ct)

    scanners: List[ScannerMetrics] = []
    for strat in sorted(
        strategies,
        key=lambda s: _tier_sort_rank(strategy_to_tier(s, base_strategy=base_strategy), s),
    ):
        tier = strategy_to_tier(strat, base_strategy=base_strategy)
        exit_mode = strategy_to_exit_mode(strat)
        strat_orders = orders_by_strat.get(strat, [])
        strat_fills = trades_by_strat.get(strat, [])
        strat_closed = closed_by_strat.get(strat, [])

        orders_total = len(strat_orders)
        orders_filled = sum(
            1 for o in strat_orders if str(o.get("order_status") or "").strip().lower() == "complete"
        )
        orders_rejected = sum(
            1 for o in strat_orders if str(o.get("order_status") or "").strip().lower() == "rejected"
        )

        st_stats = _summarize_closed_trades(strat_closed)
        sig_info = log_by_tier.get(tier, {})
        scanners.append(
            ScannerMetrics(
                tier=tier,
                strategy=strat,
                exit_mode=exit_mode,
                orders_total=orders_total,
                orders_filled=orders_filled,
                orders_rejected=orders_rejected,
                fills=len(strat_fills),
                open_positions=open_counts.get(strat, 0),
                signals_logged=int(sig_info.get("signals_logged") or 0),
                signals_approved=int(sig_info.get("signals_approved") or 0),
                approval_rate_pct=sig_info.get("approval_rate_pct"),
                **st_stats,
            )
        )

    open_pos_list: List[OpenPositionInfo] = []
    for p in raw_positions:
        try:
            qty = float(p.get("quantity") or 0.0)
        except (TypeError, ValueError):
            qty = 0.0
        if abs(qty) <= 1e-9:
            continue
        open_pos_list.append(
            OpenPositionInfo(
                symbol=str(p.get("symbol") or ""),
                exchange=str(p.get("exchange") or ""),
                product=str(p.get("product") or ""),
                quantity=qty,
                average_price=float(p.get("average_price") or 0.0),
                ltp=float(p.get("ltp") or 0.0),
                pnl=float(p.get("pnl") or 0.0),
                accumulated_realized_pnl=float(p.get("accumulated_realized_pnl") or 0.0),
            )
        )

    eligible = [s for s in scanners if s.round_trips > 0]
    best_scanner: Optional[str] = None
    if eligible:
        winner = max(
            eligible,
            key=lambda s: (
                s.net_pnl,
                s.profit_factor if s.profit_factor is not None else 0.0,
                s.win_rate_pct if s.win_rate_pct is not None else 0.0,
                s.round_trips,
            ),
        )
        best_scanner = f"{winner.tier} ({winner.strategy})"

    # Exit-mode A/B summary (DYNAMIC vs STATIC vs OFF vs DEFAULT)
    mode_order = ("DYNAMIC", "STATIC", "OFF", "DEFAULT")
    closed_by_mode: Dict[str, List[ClosedTrade]] = defaultdict(list)
    for ct in closed_trades:
        closed_by_mode[ct.exit_mode].append(ct)
    modes_present = set(closed_by_mode.keys()) | {s.exit_mode for s in scanners if s.orders_total > 0 or s.fills > 0}
    exit_mode_summary: List[Dict[str, Any]] = []
    for em in sorted(modes_present, key=lambda m: (mode_order.index(m) if m in mode_order else 99, m)):
        m_trades = sorted(closed_by_mode.get(em, []), key=lambda c: (_parse_ts(c.exit_ts) or datetime.min, c.exit_ts))
        m_stats = _summarize_closed_trades(m_trades)
        m_scanners = [s for s in scanners if s.exit_mode == em]
        exit_mode_summary.append(
            {
                "exit_mode": em,
                "orders_total": sum(s.orders_total for s in m_scanners),
                "open_positions": sum(s.open_positions for s in m_scanners),
                **m_stats,
            }
        )

    ab_candidates = [m for m in exit_mode_summary if m["exit_mode"] in ("DYNAMIC", "STATIC", "OFF") and m["round_trips"] > 0]
    best_exit_mode: Optional[str] = None
    if ab_candidates:
        best_em_row = max(
            ab_candidates,
            key=lambda m: (
                m["net_pnl"],
                m["profit_factor"] if m["profit_factor"] is not None else 0.0,
                m["win_rate_pct"] if m["win_rate_pct"] is not None else 0.0,
                m["round_trips"],
            ),
        )
        best_exit_mode = str(best_em_row["exit_mode"])

    total_rt = sum(s.round_trips for s in scanners)
    total_wins = sum(s.wins for s in scanners)
    totals = {
        "scanners_active": len([s for s in scanners if s.orders_total > 0 or s.fills > 0]),
        "orders_total": sum(s.orders_total for s in scanners),
        "fills": sum(s.fills for s in scanners),
        "round_trips": total_rt,
        "wins": total_wins,
        "losses": sum(s.losses for s in scanners),
        "win_rate_pct": round((total_wins / total_rt) * 100.0, 1) if total_rt > 0 else None,
        "gross_pnl": round(sum(s.gross_pnl for s in scanners), 2),
        "charges": round(sum(s.charges for s in scanners), 2),
        "net_pnl": round(sum(s.net_pnl for s in scanners), 2),
        "open_positions_db": len(open_pos_list),
        "unrealized_pnl_db": round(sum(p.pnl for p in open_pos_list), 2),
        "sandbox_trades_count": len(raw_trades),
        "live_trades_archived_count": len(live_rows),
        "source": (
            "sandbox+live"
            if (raw_trades and live_rows)
            else ("live" if live_rows else ("sandbox" if raw_trades else src_mode))
        ),
    }

    return ScannerScorecard(
        db_path=str(resolved_db),
        db_exists=resolved_db.exists(),
        days=days,
        strategy_prefix=strategy_prefix,
        generated_at_ist=ref_now.strftime("%Y-%m-%d %H:%M:%S IST"),
        scanners=scanners,
        closed_trades=closed_trades,
        open_positions=open_pos_list,
        exit_mode_summary=exit_mode_summary,
        scan_log_summary=log_summary,
        best_scanner=best_scanner,
        best_exit_mode=best_exit_mode,
        totals=totals,
    )
