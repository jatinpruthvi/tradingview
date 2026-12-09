"""Forward log of every scanned option candidate, approved or vetoed.

Why this exists
---------------
The live scan applies roughly ten vetoes - IV/RV richness, a STRONG option wall
too close to spot, thin top-of-book depth, cost drag, extension, HTF mismatch.
Every one of them was written from a plausible argument. **None has ever been
scored against what the underlying did next.** Without that, "the filter looks
sensible" is the only available sentence, and a filter that removes winners looks
exactly like a filter that removes losers.

One JSONL row per candidate, keyed by ``(session, symbol, setup, as_of_ist)`` so a
re-run of the same scan does not double-count. ``veto_audit`` then answers, per
veto: how many rows it removed, the keep rate, and the forward return of the rows
it removed versus the rows it let through. A veto whose removed rows outperformed
the kept rows is a veto that costs money - that is the number this file exists to
produce.

The audit needs a forward return, which this module does not invent: pass
``forward_bp`` as a Series indexed by ``(session, symbol)`` (session in
``YYYY-MM-DD``), built from the same bar data the scan used. Rows without a
forward return are counted but excluded from the means.

Nothing here writes from a GET. The dashboard's scan endpoint returns candidates
and does not append; appending is a deliberate opt-out-able side effect of the
CLI scan (``--log / --no-log``).
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..config import REPO_ROOT

#: Default location: gitignored scratch data, not the package. Resolved
#: against the repo root, so a cron job, a script started from another
#: directory and the CLI all read and write the same file.
DEFAULT_SCAN_LOG = REPO_ROOT / "data" / "scan_log.jsonl"

#: The scan runs on the exchange clock. ``datetime.now()`` is the machine's
#: local time, which is a different date west of Greenwich - and the session
#: is what ``veto_audit`` joins forward returns on.
IST = ZoneInfo("Asia/Kolkata")


def _now_ist() -> datetime:
    """Now on the exchange clock, not the machine's."""
    return datetime.now(IST)

#: The record shape. Adding a field is additive (old rows simply lack it); this
#: tuple exists so a missing column is visible rather than silently NaN-filled.
RECORD_COLUMNS: Tuple[str, ...] = (
    "session", "scanned_at", "tier", "symbol", "setup", "as_of_ist",
    "action", "approved", "vetoes", "score",
    "spot", "or_pct", "breakout_level", "underlying_stop", "cur_r",
    "htf_trend", "index_htf_trend", "index_intraday_side", "rv20", "coa_regime",
    "oi_pcr", "vol_pcr", "ce_oi_chg", "pe_oi_chg", "net_writer_bias", "index_net_writer_bias", "wall_flow",
    "eor", "eos",
    "sup_strike", "sup_state", "res_strike", "res_state", "strong_wall_dist_pct",
    "expiry", "dte", "strike", "option_type",
    "option_ltp", "bid", "ask", "spread_pct", "option_volume", "option_oi",
    "delta", "atm_iv", "iv_rv_ratio", "iv_pctile_rank",
    "opt_entry_limit", "opt_entry_low", "opt_entry_high", "opt_fill_status",
    "premium_stop", "premium_target", "lot_size", "recommended_lots",
    "est_rt_cost_inr", "cost_pct_of_prem", "feed_health",
)


def _plain(value: Any) -> Any:
    """JSON-safe scalar: numpy types out, NaN/inf to None."""
    if value is None:
        return None
    if isinstance(value, (str, bool)):
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def record_from_candidate(
    candidate: Any,
    *,
    session: Optional[str] = None,
    scanned_at: Optional[str] = None,
    tier: Optional[str] = None,
) -> Dict[str, Any]:
    """One flat record from ``OptionScanCandidate``, ``HighScanCandidate``, etc."""
    as_of = str(getattr(candidate, "as_of_ist", "") or "")
    now = _now_ist()
    # ``as_of_ist`` is HH:MM off the bar clock, so it carries no date. The
    # session comes from the IST clock: falling back to ``datetime.now()``
    # stamped the machine's local date, which is the previous day anywhere
    # west of IST and would score every row against the wrong session.
    sess = session or (as_of[:10] if len(as_of) >= 10 else now.strftime("%Y-%m-%d"))
    rec: Dict[str, Any] = {}
    for col in RECORD_COLUMNS:
        if col == "session":
            rec[col] = sess
        elif col == "scanned_at":
            rec[col] = scanned_at or now.isoformat(timespec="seconds")
        elif col == "tier":
            t_val = tier if tier is not None else getattr(candidate, "tier", None)
            rec[col] = str(t_val).upper() if t_val else None
        elif col == "vetoes":
            rec[col] = [str(v) for v in (getattr(candidate, "vetoes", ()) or ())]
        elif col == "setup":
            rec[col] = _plain(getattr(candidate, "setup", None) or getattr(candidate, "trigger", None))
        elif col == "underlying_stop":
            val = getattr(candidate, "underlying_stop", None)
            rec[col] = _plain(val if val is not None else getattr(candidate, "spot_stop", None))
        elif col == "premium_stop":
            val = getattr(candidate, "premium_stop", None)
            if val is None:
                val = getattr(candidate, "entry_prem_stop", None)
            if val is None:
                val = getattr(candidate, "prem_stop", None)
            rec[col] = _plain(val)
        elif col == "premium_target":
            val = getattr(candidate, "premium_target", None)
            if val is None:
                val = getattr(candidate, "entry_prem_target", None)
            if val is None:
                val = getattr(candidate, "prem_target2", None)
            if val is None:
                val = getattr(candidate, "prem_target1", None)
            rec[col] = _plain(val)
        else:
            rec[col] = _plain(getattr(candidate, col, None))
    return rec


def log_key(rec: Mapping[str, Any]) -> Tuple[str, str, str, str, str]:
    """Identity of a scan row: re-running the same scan must not append twice."""
    return (
        str(rec.get("session") or ""),
        str(rec.get("tier") or ""),
        str(rec.get("symbol") or ""),
        str(rec.get("setup") or ""),
        str(rec.get("as_of_ist") or ""),
    )


def append_scan_log(
    path: Optional[str | Path],
    candidates: Iterable[Any],
    *,
    session: Optional[str] = None,
    scanned_at: Optional[str] = None,
    tier: Optional[str] = None,
    dedupe: bool = True,
) -> int:
    """Append ``candidates`` to the JSONL log; return the number of new rows.

    ``path=None`` writes nothing and returns 0, which is how ``--no-log`` and the
    dashboard stay read-only.
    """
    if path is None:
        return 0
    p = Path(path)
    recs = [record_from_candidate(c, session=session, scanned_at=scanned_at, tier=tier)
            for c in candidates]
    if not recs:
        return 0

    seen: set = set()
    if dedupe and p.exists():
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    seen.add(log_key(json.loads(line)))
                except json.JSONDecodeError:
                    continue
        except OSError:
            seen = set()

    new: List[Dict[str, Any]] = []
    for rec in recs:
        k = log_key(rec)
        if dedupe and k in seen:
            continue
        seen.add(k)
        new.append(rec)
    if not new:
        return 0

    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        for rec in new:
            fh.write(json.dumps(rec, default=str) + "\n")
    return len(new)


def load_scan_log(path: Optional[str | Path] = None) -> pd.DataFrame:
    """Read the log as a DataFrame; empty (but shaped) when nothing is there."""
    p = Path(path) if path is not None else DEFAULT_SCAN_LOG
    rows: List[Dict[str, Any]] = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not rows:
        return pd.DataFrame(columns=list(RECORD_COLUMNS))
    df = pd.DataFrame(rows)
    for col in RECORD_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df


def _forward_lookup(forward_bp: Any) -> Dict[Tuple[str, str], float]:
    """Normalise a forward-return series into {(session, symbol): bp}."""
    if forward_bp is None:
        return {}
    if isinstance(forward_bp, pd.Series):
        out: Dict[Tuple[str, str], float] = {}
        mc = forward_bp.index
        if isinstance(mc, pd.MultiIndex):
            for key, val in forward_bp.items():
                try:
                    sess, sym = key[0], key[1]
                except (TypeError, IndexError):
                    continue
                if pd.notna(val) and np.isfinite(float(val)):
                    out[(str(sess)[:10], str(sym))] = float(val)
            return out
        raise TypeError("forward_bp must be indexed by (session, symbol) as a MultiIndex")
    if isinstance(forward_bp, Mapping):
        return {(str(k[0])[:10], str(k[1])): float(v)
                for k, v in forward_bp.items()
                if v is not None and np.isfinite(float(v))}
    raise TypeError("forward_bp must be a MultiIndexed Series or a {(session, symbol): bp} mapping")


def _tokens(vetoes: Any) -> List[str]:
    if vetoes is None or (isinstance(vetoes, float) and not np.isfinite(vetoes)):
        return []
    if isinstance(vetoes, str):
        vetoes = [vetoes]
    out = []
    for v in vetoes:
        s = str(v).strip()
        if not s:
            continue
        # "extended_entry(+0.61R>+0.35R)" -> "extended_entry"
        out.append(s.split("(")[0].strip())
    return out


def veto_audit(log: pd.DataFrame, forward_bp: Any) -> pd.DataFrame:
    """Per-veto: rows removed, keep rate, and the forward return on both sides.

    ``delta_bp`` is ``removed - passed``: positive means the veto removed rows
    that did *better* than the ones it kept, i.e. the veto cost money.
    """
    cols = ["veto", "n_vetoed", "keep_pct", "vetoed_mean_bp", "passed_mean_bp",
            "delta_bp", "t"]
    if log is None or log.empty:
        return pd.DataFrame(columns=cols)

    lookup = _forward_lookup(forward_bp)
    d = log.copy()
    d["_tokens"] = d["vetoes"].apply(_tokens)
    d["_fwd"] = [
        lookup.get((str(s)[:10], str(sym)), np.nan)
        for s, sym in zip(d["session"], d["symbol"])
    ]
    n_total = len(d)
    tokens = sorted({t for toks in d["_tokens"] for t in toks})

    rows: List[Dict[str, Any]] = []
    for tok in tokens:
        mask = d["_tokens"].apply(lambda toks: tok in toks)
        vetoed = d.loc[mask, "_fwd"].dropna().astype(float)
        passed = d.loc[~mask, "_fwd"].dropna().astype(float)
        if len(vetoed) == 0 and len(passed) == 0:
            continue
        v_mean = float(vetoed.mean()) if len(vetoed) else np.nan
        p_mean = float(passed.mean()) if len(passed) else np.nan
        se = np.nan
        t = np.nan
        if len(vetoed) > 1 and len(passed) > 1:
            va = float(vetoed.var(ddof=1)) / len(vetoed)
            vp = float(passed.var(ddof=1)) / len(passed)
            se = float(np.sqrt(va + vp))
            if se > 0:
                t = round((v_mean - p_mean) / se, 2)
        rows.append({
            "veto": tok,
            "n_vetoed": int(mask.sum()),
            "keep_pct": round(100.0 * (n_total - int(mask.sum())) / n_total, 1),
            "vetoed_mean_bp": round(v_mean, 1) if np.isfinite(v_mean) else np.nan,
            "passed_mean_bp": round(p_mean, 1) if np.isfinite(p_mean) else np.nan,
            "delta_bp": round(v_mean - p_mean, 1) if np.isfinite(v_mean) and np.isfinite(p_mean) else np.nan,
            "t": t,
        })
    return pd.DataFrame(rows, columns=cols).sort_values(
        "delta_bp", ascending=False, na_position="last").reset_index(drop=True)


def plan_fill_rate(log: pd.DataFrame) -> Dict[str, Any]:
    """Did the passive entry limit actually get paid?

    Consecutive scans of the same ``(session, symbol, contract)`` are compared: a
    passive limit from scan A is "filled" when scan B's option LTP - the same
    strike and side, not just the same symbol - has come down to it.
    This is an estimate from the tool's own snapshots, not a queue model - it
    cannot see an intrabar touch that reverted before the next scan.

    Both legs here are buys (BUY CE / BUY PE), so a fill is ``ltp <= limit``.
    """
    out: Dict[str, Any] = {
        "passive_plans": 0, "filled": 0, "fill_rate_pct": np.nan,
        "marketable_plans": 0, "sessions": 0,
    }
    if log is None or log.empty:
        return out
    d = log.copy()
    d["_limit"] = pd.to_numeric(d.get("opt_entry_limit"), errors="coerce")
    d["_ltp"] = pd.to_numeric(d.get("option_ltp"), errors="coerce")
    d = d.sort_values(["session", "symbol", "as_of_ist", "scanned_at"])

    out["marketable_plans"] = int((d.get("opt_fill_status") == "marketable").sum())
    out["sessions"] = int(d["session"].nunique())

    # A fill is only a fill on the *same contract*: after a signal flip the next
    # snapshot prices a different strike/side, and comparing its LTP with the old
    # limit counts an unrelated price move as a fill. These keys are absent from
    # older partial logs, which then fall back to grouping by symbol alone.
    keys = ["session", "symbol"] + [
        c for c in ("expiry", "strike", "option_type") if c in d.columns
    ]
    fills = 0
    checks = 0
    for _, grp in d.groupby(keys, sort=False, dropna=False):
        lim = grp["_limit"].to_numpy(dtype=float)
        ltp = grp["_ltp"].to_numpy(dtype=float)
        status = grp.get("opt_fill_status")
        for i in range(len(grp) - 1):
            if status is not None and str(status.iloc[i]) != "passive":
                continue
            if not np.isfinite(lim[i]) or not np.isfinite(ltp[i + 1]):
                continue
            checks += 1
            if ltp[i + 1] <= lim[i]:
                fills += 1
    out["passive_plans"] = int(checks)
    out["filled"] = int(fills)
    if checks:
        out["fill_rate_pct"] = round(100.0 * fills / checks, 1)
    return out


def forward_bp_from_bars(
    log: pd.DataFrame,
    bars_by_symbol: Mapping[str, pd.DataFrame],
) -> pd.Series:
    """Build directional session-close forward returns (bp) for ``veto_audit``.

    For each directional ``(session, symbol)`` row (``BUY CE`` = +1,
    ``BUY PE`` = -1), computes ``side * (session_close - entry_spot) /
    entry_spot * 10_000`` using the bar frame for that symbol on ``session``.
    Rows without a directional action or missing session bars are omitted so
    unscorable rows are excluded cleanly rather than treated as 0 bp.
    """
    empty = pd.Series(dtype=float, index=pd.MultiIndex.from_tuples([], names=["session", "symbol"]))
    if log is None or log.empty or not bars_by_symbol:
        return empty

    out: Dict[Tuple[str, str], float] = {}
    for _, row in log.iterrows():
        sess = str(row.get("session") or "")[:10]
        sym = str(row.get("symbol") or "").strip()
        if not sess or not sym or (sess, sym) in out:
            continue
        act = str(row.get("action") or "").upper()
        side = 1 if "CE" in act else (-1 if "PE" in act else 0)
        if side == 0:
            continue

        df = (
            bars_by_symbol.get(sym)
            if sym in bars_by_symbol
            else bars_by_symbol.get(f"{sym}.NS")
        )
        if df is None and sym == "NIFTY":
            df = bars_by_symbol.get("^NSEI")
        if df is None or df.empty or not isinstance(df.index, pd.DatetimeIndex):
            continue

        idx_ist = df.index.tz_convert(IST) if df.index.tz is not None else df.index
        sess_df = df[idx_ist.strftime("%Y-%m-%d") == sess]
        if sess_df.empty:
            continue

        ref_spot = pd.to_numeric(row.get("spot"), errors="coerce")
        if pd.notna(ref_spot) and float(ref_spot) > 0:
            entry_px = float(ref_spot)
        else:
            as_of = str(row.get("as_of_ist") or "").strip()
            sess_times = idx_ist[idx_ist.strftime("%Y-%m-%d") == sess].strftime("%H:%M")
            after = sess_df[sess_times >= as_of] if as_of else sess_df
            entry_px = float((after if not after.empty else sess_df)["close"].iloc[0])

        exit_px = float(sess_df["close"].iloc[-1])
        if entry_px > 0 and np.isfinite(exit_px):
            out[(sess, sym)] = round(side * (exit_px - entry_px) / entry_px * 10_000.0, 2)

    if not out:
        return empty
    idx = pd.MultiIndex.from_tuples(list(out.keys()), names=["session", "symbol"])
    return pd.Series(list(out.values()), index=idx, dtype=float)
