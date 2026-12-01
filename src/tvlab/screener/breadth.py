"""Causal universe breadth - the regime input nothing in the repo was reading.

Why this exists
---------------
``tvlab nse breadth`` prints NSE's advances/declines and no strategy, screener or
ranking step consumed it: the largest unused signal in the repository. ORB is
direction-agnostic by construction and dies in broad chop (40 % green days, an
8-day losing run, measured), which is exactly what a breadth gate is for.

What this computes instead of NSE's number
------------------------------------------
NSE publishes advances/declines live and keeps no history, so a *backtestable*
breadth cannot come from there. This module builds the same idea from the bars a
run has already loaded: for each session, the share of names closing above their
own ``lookback``-session EMA. That is computable at any session's close, so it is
causal, and it is defined only relative to the universe under test - which is the
honest reading of "breadth" for a strategy that trades that universe.

Causality
---------
``breadth_by_session`` returns the value *of* each session, computed from that
session's closes. :func:`attach_breadth` is the only place that turns it into a
decision input, and it shifts by one session - a session's breadth is knowable
only after its close, so a bar on session D sees D-1's breadth and cannot see its
own. Getting this wrong is the classic way a regime filter turns into lookahead.

A one-name or two-name "breadth" is not breadth: fewer than ``min_names`` usable
names raises instead of returning a number that would gate everything.
"""
from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
import pandas as pd

from ..data.base import DataError, normalise_market
from ..indicators.technical import ema

#: Market class -> timezone whose midnight defines a session.
SESSION_TZ: dict = {"india": "Asia/Kolkata"}


def _session_index(df: pd.DataFrame, market: Optional[str] = None) -> pd.DatetimeIndex:
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        raise DataError("breadth needs frames indexed by datetime, not rows")
    tz = SESSION_TZ.get(normalise_market(market))
    if tz and idx.tz is not None:
        idx = idx.tz_convert(tz)
    return idx.normalize()


def session_closes(df: pd.DataFrame, market: Optional[str] = None) -> pd.Series:
    """Last close per session - one row per session for daily or intraday frames."""
    if df is None or df.empty or "close" not in df.columns:
        return pd.Series(dtype="float64")
    return df["close"].groupby(_session_index(df, market)).last().dropna()


def breadth_by_session(
    frames: Mapping[str, pd.DataFrame],
    lookback: int = 20,
    market: Optional[str] = None,
    min_names: int = 3,
) -> pd.Series:
    """Share of names above their own ``lookback``-session EMA, per session.

    Indexed by session date, **not shifted** - the value is the session's own
    close-based breadth. :func:`attach_breadth` shifts it for use as a signal.
    """
    above: dict = {}
    for sym, df in frames.items():
        per = session_closes(df, market)
        if len(per) < 2:
            continue
        trend = ema(per, max(int(lookback), 2))
        above[str(sym)] = (per > trend).astype(float).where(trend.notna())
    if not above:
        raise DataError(
            "breadth requested but no symbol had enough sessions to measure it; "
            "pass at least two symbols with history"
        )
    mat = pd.DataFrame(above).dropna(how="all")
    usable = int(mat.notna().any(axis=0).sum())
    if usable < int(min_names):
        raise DataError(
            f"breadth requested over {usable} usable name(s); a {usable}-name "
            f"breadth is not breadth (min_names={min_names})"
        )
    return mat.mean(axis=1, skipna=True).rename("breadth")


def attach_breadth(
    df: pd.DataFrame,
    breadth: Optional[pd.Series],
    market: Optional[str] = None,
) -> pd.DataFrame:
    """Add a ``_breadth`` column that a bar on session D fills from D-1's close.

    Returns the frame unchanged when there is nothing to attach, so callers can
    pass ``breadth=None`` unconditionally.
    """
    if breadth is None or len(breadth) == 0 or df is None or df.empty:
        return df
    prior = breadth.sort_index().shift(1)
    sessions = _session_index(df, market)
    values = pd.Series(sessions, index=df.index).map(prior)
    out = df.copy()
    out["_breadth"] = np.asarray(values, dtype="float64")
    return out
