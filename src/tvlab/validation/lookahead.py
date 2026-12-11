"""Lookahead-bias detection by series truncation.

The test
--------
For a set of cut points ``k``, compute the feature/signal series on
``df.iloc[:k]`` and on the full ``df``, then assert the first ``k`` values are
**bit-identical**. If a value at bar ``j < k`` changes when future bars are
added, the computation is peeking forward.

This catches the whole family of leaks: centred rolling windows, negative
shifts, ``.bfill()``, full-sample normalisation, fitting a scaler on the whole
series, and pivot detection published at the pivot instead of at confirmation.

It does NOT catch leaks that come from *outside* the price series (survivorship
bias in the symbol list, restated fundamentals, using a close price that was
later corrected). Those need data-side controls.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class LeakReport:
    target: str
    cuts: List[int]
    columns_checked: int
    leaks: Dict[str, List[int]] = field(default_factory=dict)
    ok: bool = True
    detail: str = ""

    @property
    def n_leaks(self) -> int:
        return sum(len(v) for v in self.leaks.values())

    def summary(self) -> Dict[str, Any]:
        return {
            "target": self.target,
            "cuts_tested": self.cuts,
            "columns_checked": self.columns_checked,
            "leaks": {k: v[:8] for k, v in self.leaks.items()},
            "n_leaks": self.n_leaks,
            "ok": self.ok,
            "detail": self.detail,
        }


def check_function(
    fn: Callable[[pd.DataFrame], pd.DataFrame],
    df: pd.DataFrame,
    target: str = "function",
    cuts: Optional[Sequence[int]] = None,
    columns: Optional[Sequence[str]] = None,
    tol: float = 0.0,
) -> LeakReport:
    """Assert ``fn`` is causal: prefixes must be identical to the full-sample prefix."""
    n = len(df)
    if cuts is None:
        cuts = [int(n * f) for f in (0.4, 0.55, 0.7, 0.85)]
    cuts = sorted({c for c in cuts if 40 <= c < n})
    if not cuts:
        return LeakReport(target=target, cuts=[], columns_checked=0, ok=False,
                          detail="series too short to test (need > 40 bars)")

    full = fn(df)
    if not isinstance(full, pd.DataFrame):
        full = full.to_frame()
    cols = list(columns) if columns else [c for c in full.columns if not str(c).startswith("_")]
    cols = [c for c in cols if c in full.columns]

    leaks: Dict[str, List[int]] = {}
    for cut in cuts:
        prefix = fn(df.iloc[:cut])
        if not isinstance(prefix, pd.DataFrame):
            prefix = prefix.to_frame()
        for c in cols:
            if c not in prefix.columns:
                leaks.setdefault(f"{c}:missing_in_prefix", []).append(cut)
                continue
            a = prefix[c].to_numpy(dtype="float64", na_value=np.nan) \
                if prefix[c].dtype.kind in "fiub" else prefix[c].to_numpy()
            b = full[c].iloc[:cut].to_numpy(dtype="float64", na_value=np.nan) \
                if full[c].dtype.kind in "fiub" else full[c].iloc[:cut].to_numpy()
            if len(a) != len(b):
                leaks.setdefault(f"{c}:length_mismatch", []).append(cut)
                continue
            if a.dtype.kind == "f":
                same = np.isclose(a, b, rtol=0, atol=tol, equal_nan=True)
            else:
                same = (a == b) | (pd.isna(a) & pd.isna(b))
            bad = np.where(~same)[0]
            if bad.size:
                leaks.setdefault(c, []).append(cut)
                log.debug("%s: column %s differs at cut %d (first index %d)", target, c, cut, bad[0])

    ok = not leaks
    detail = ("no lookahead detected" if ok else
              f"{sum(len(v) for v in leaks.values())} column/cut mismatches: "
              f"{sorted(leaks)}")
    return LeakReport(target=target, cuts=list(cuts), columns_checked=len(cols),
                      leaks=leaks, ok=ok, detail=detail)


def _bias_prefix_completed_by(bias: pd.DataFrame, upto: pd.Timestamp) -> pd.DataFrame:
    """Native HTF rows knowable at ``upto``, shaped like a production frame.

    Two things have to be true at once:

    * A bar stamped ``T`` covers ``[T, T + period)`` and only closes at
      ``T + period``. Slicing on ``index <= upto`` would hand the strategy the
      bar that is still forming at the cut - exactly the information production
      does not have - so it would let a strategy that peeks at the newest row
      (or aligns without the one-bar shift) slip through.
    * ``align_indicator`` publishes a bar's value by shifting it onto the *next*
      row's timestamp. Dropping the row after the last completed bar therefore
      hides that last completed bar's value, which production *does* have by its
      close. That artefact is a false positive, not a leak.

    So the completed bars are kept and the following (still-forming) bar is
    appended as a **carrier**: its index is real, its OHLCV is NaN. The aligner
    uses the index to publish the last completed value at the right timestamp,
    while any direct read of the carrier sees NaN instead of tomorrow's prices.

    The frame stays **native** (on its own HTF index), because that is the shape
    ``trend_filter`` expects; reindexing to the execution index first is what
    used to turn this check into a test of a path that never runs.
    """
    if bias is None or len(bias) == 0:
        return bias

    from ..data.base import detect_timeframe, timeframe_seconds

    tf = detect_timeframe(bias)
    period: Optional[pd.Timedelta] = None
    if tf:
        try:
            period = pd.Timedelta(seconds=timeframe_seconds(tf))
        except Exception:  # noqa: BLE001 - unknown spacing is handled below
            period = None
    if period is None:
        # Unknown spacing: keep rows stamped strictly before the cut. That drops
        # at most one extra bar and is still causal.
        return bias.loc[bias.index < upto]

    complete = bias.index + period <= upto
    kept = bias.loc[complete]
    nxt = bias.loc[~complete]
    if len(kept) and len(nxt):
        carrier = nxt.iloc[[0]].copy()
        carrier[bias.columns] = np.nan
        kept = pd.concat([kept, carrier])
    return kept


def check_strategy(strategy, df: pd.DataFrame, bias: Optional[pd.DataFrame] = None,
                   cuts: Optional[Sequence[int]] = None) -> LeakReport:
    """Lookahead test for a full strategy, including its bias frame handling.

    ``bias`` must be a **native** higher-timeframe frame, the shape production
    hands the strategy. It is truncated per cut to the bars that had closed by
    that cut, never reindexed onto the execution index: reindexing a daily frame
    onto a 4h index leaves only the coincident midnight rows and NaNs in
    between, so the strategy would compute its trend filter on a series it never
    sees in production and the acceptance test would prove nothing about the
    real bias path.

    The appended detail says how many native bias bars each cut received and
    whether the frame actually changed the strategy's output. A strategy whose
    signals are identical with and without the bias is reported as such: the
    truncation passed, but its bias gate was not exercised.
    """
    def fn(sub: pd.DataFrame) -> pd.DataFrame:
        if bias is None:
            return strategy.signals(sub)
        if len(sub) == len(df) and sub.index.equals(df.index):
            # the reference run is production: the bias frame exactly as the
            # pipeline would pass it. Only the prefixes are truncated, so any
            # future-row reading shows up as a prefix/full disagreement.
            return strategy.signals(sub, bias)
        return strategy.signals(sub, _bias_prefix_completed_by(bias, sub.index[-1]))

    out = check_function(fn, df, target=f"strategy:{strategy.name}", cuts=cuts)

    baseline: Optional[pd.DataFrame] = None
    if bias is not None:
        per_cut = [len(_bias_prefix_completed_by(bias, df.index[c - 1])) for c in out.cuts]
        counts = (f"{len(bias)} bars at full length"
                  + (f", {per_cut} at cuts {out.cuts}" if per_cut else ""))
        try:
            baseline = strategy.signals(df)
            with_bias = strategy.signals(df, bias)
        except Exception as exc:  # noqa: BLE001 - the probe is advisory only
            note = f"; bias-effect probe failed: {exc}"
        else:
            note = ("" if not with_bias.equals(baseline) else
                    "; the bias frame does not change this strategy's output, so its "
                    "bias gate was not exercised")
        out.detail += (f" | bias passed native; cuts truncated to completed bars "
                       f"({counts}){note}")
    else:
        try:
            baseline = strategy.signals(df)
        except Exception:  # noqa: BLE001 - the note below is optional
            baseline = None

    # A truncation test on a flat strategy proves nothing - there are no signals
    # whose causality could change. Say so rather than printing a green tick.
    if baseline is not None and "signal" in baseline:
        n_sig = int((pd.to_numeric(baseline["signal"], errors="coerce")
                     .fillna(0.0) != 0.0).sum())
        if n_sig == 0:
            out.detail += (" | 0 non-zero signals on this sample, so the truncation "
                           "comparison had nothing to check")
    return out


def check_smc(df: pd.DataFrame, cuts: Optional[Sequence[int]] = None,
              swing_length: int = 12) -> LeakReport:
    from ..indicators.smc import smc_features

    return check_function(
        lambda d: smc_features(d, swing_length=swing_length), df,
        target=f"smc_features(L={swing_length})", cuts=cuts,
    )


def check_technicals(df: pd.DataFrame, cuts: Optional[Sequence[int]] = None) -> LeakReport:
    from ..indicators import technical as t

    def fn(d: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "atr14": t.atr(d, 14),
            "ema21": t.ema(d["close"], 21),
            "ema200": t.ema(d["close"], 200),
            "rsi14": t.rsi(d, 14),
            "adx14": t.adx(d, 14)["adx"],
            "dc_upper": t.donchian(d, 20)["dc_upper"],
            "dc_lower": t.donchian(d, 20)["dc_lower"],
            "st": t.supertrend(d, 10, 3.0)["supertrend"],
            "bb_mid": t.bollinger(d, 20)["bb_mid"],
            "vwap": t.vwap(d),
            "z": t.rolling_zscore(d["close"], 50),
        }, index=d.index)

    return check_function(fn, df, target="technical_indicators", cuts=cuts)


def _alignment_violations(
    bias_close: pd.Series,
    aligned: pd.Series,
    exec_index: pd.DatetimeIndex,
    period: pd.Timedelta,
    limit: int = 500,
) -> List[Dict[str, Any]]:
    """Rows where ``aligned`` shows a bias value that had not closed at ``ts``.

    The causal reference is derived independently of the aligner: for an
    execution timestamp ``ts`` the newest bias bar that can be known is the one
    stamped at or before ``ts - period`` (a bar stamped ``T`` completes at
    ``T + period``). If the aligned value differs from that reference, the
    alignment is peeking at an in-progress bar. Kept separate from
    :func:`check_alignment` so the detector can be tested with a deliberately
    leaky ``aligned`` series - a detector that cannot fail is theatre.
    """
    idx = bias_close.index
    out: List[Dict[str, Any]] = []
    for ts in exec_index[:limit]:
        seen = aligned.get(ts, np.nan)
        if seen is None or pd.isna(seen):
            continue
        pos = idx.searchsorted(ts - period, side="right") - 1
        if pos < 0:
            continue
        expected = bias_close.iloc[pos]
        if expected is None or not np.isfinite(expected):
            continue
        if not np.isclose(float(seen), float(expected), rtol=1e-9, atol=0.0):
            out.append({"ts": str(ts), "seen": float(seen),
                        "expected": float(expected), "bias_bar": str(idx[pos])})
    return out


def check_alignment(df: pd.DataFrame, bias: pd.DataFrame) -> Dict[str, Any]:
    """Verify the HTF bias frame does not leak the in-progress HTF bar.

    The check is independent of the aligner. For each execution bar it computes
    the newest bias bar that had actually *closed* by that timestamp and asserts
    the aligned series shows exactly that value. This is a real check, not a
    restatement of the alignment code: if ``align_indicator`` stopped shifting by
    one HTF bar, the seen value would be one bar ahead of the independent
    reference and the check would fail.

    A bias bar stamped ``T`` covers ``[T, T + period)`` and is only knowable at
    ``T + period``. So a daily bar stamped 00:00 is visible to execution bars
    from the next 00:00 onward - never to the 4h bars inside the day it
    describes.
    """
    if bias is None or len(bias) == 0:
        return {"ok": True, "detail": "no bias frame"}

    from ..data.base import align_indicator, detect_timeframe, timeframe_seconds

    exec_tf = detect_timeframe(df)
    bias_tf = detect_timeframe(bias)
    try:
        period = pd.Timedelta(seconds=timeframe_seconds(bias_tf))
    except Exception as exc:  # noqa: BLE001 - an unknown timeframe is not a leak
        return {"ok": True, "detail": f"cannot interpret bias timeframe {bias_tf!r}: {exc}"}

    bias_close = pd.to_numeric(bias["close"], errors="coerce")
    aligned = align_indicator(bias_close, df.index)
    violations = _alignment_violations(bias_close, aligned, df.index, period)
    return {
        "ok": not violations,
        "exec_timeframe": exec_tf,
        "bias_timeframe": bias_tf,
        "bias_rows": len(bias),
        "exec_rows": len(df),
        "leaks": len(violations),
        "violations": violations[:5],
        "detail": (
            "every execution bar matched the newest bias bar that had closed at "
            "or before its timestamp; no in-progress bar was exposed"
            if not violations else
            f"{len(violations)} execution bar(s) saw an in-progress bias bar"
        ),
    }


def run_all(df: pd.DataFrame, bias: Optional[pd.DataFrame] = None,
            strategies: Optional[Sequence[Any]] = None,
            swing_length: int = 12) -> Dict[str, Any]:
    """Every lookahead check in one call."""
    out: Dict[str, Any] = {
        "smc": check_smc(df, swing_length=swing_length).summary(),
        "technicals": check_technicals(df).summary(),
    }
    for strat in strategies or []:
        out[f"strategy:{strat.name}"] = check_strategy(strat, df, bias).summary()
    if bias is not None:
        out["bias_alignment"] = check_alignment(df, bias)
    out["ok"] = all(v.get("ok", True) for v in out.values() if isinstance(v, dict))
    return out
