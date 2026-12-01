"""Dhan v2 historical/intraday OHLCV source - the way out of Yahoo's 60-day cap.

Why this exists
---------------
Yahoo serves ~60 sessions of 5-minute NSE history, and the whole research loop is
limited by it: 60 sessions resolve about 8 bp/day at t = 2, while every filter
worth testing moves 1-5 bp. Dhan publishes intraday history back years (the v2
docs state 5 years for intraday, 12 years for daily), so the same data source that
already backs the option-chain fallback can lift the sample by ~20x.

Contract implemented (Dhan v2)
------------------------------
``POST /charts/intraday``
    ``{"securityId": "2885", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY",
       "interval": "5", "oi": false, "fromDate": "2022-01-01",
       "toDate": "2022-03-31", "start_Time": "09:15:00", "end_Time": "15:30:00"}``
``POST /charts/historical`` for daily bars (same body plus ``"expiryCode": 0``).

Both answer with parallel arrays: ``open``, ``high``, ``low``, ``close``,
``volume`` and ``timestamp`` (epoch seconds, IST wall clock). Intraday requests are
capped at 90 days each, so a multi-year pull is chunked rather than sent in one
call.

**Parked, behind a gate.** The transport is shared with
:class:`~tvlab.data.dhan_chain.DhanChainAdapter` (so credentials, rate limiting and
error mapping are the tested ones), and the parser is covered by tests against a
stubbed transport - but it has never seen a live response. Constructing the class
therefore raises unless ``TVLAB_DHAN_HISTORY_UNVERIFIED=1`` is set, and the refusal
prints the one command that would settle it::

    tvlab data --market indian_equities --style intraday --data-source dhan \\
        --symbols RELIANCE.NS --timeframe 5m

If that returns bars, delete the gate. If the payload shape differs,
:func:`_frame_from_arrays` is the only piece that needs changing.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .base import DataError, validate_ohlcv
from .dhan_chain import DHAN_BASE_URL, DhanAPIError, DhanChainAdapter, DhanCredentials

#: tvlab timeframe -> Dhan intraday interval string.
_INTRADAY_INTERVALS: Dict[str, str] = {
    "1m": "1", "3m": "3", "5m": "5", "15m": "15", "25m": "25", "60m": "60", "1h": "60",
}

#: tvlab timeframes served by the daily endpoint.
_DAILY_TIMEFRAMES = {"1d", "1D", "d", "day", "daily"}

#: Dhan's documented maximum span per intraday request.
MAX_INTRADAY_DAYS = 90

#: Yahoo-style index tickers -> the Dhan underlying name the scrip map knows.
_INDEX_ALIASES = {"^NSEI": "NIFTY", "^NSEBANK": "BANKNIFTY", "^CNXFIN": "FINNIFTY"}

_CHUNK_COLUMNS = ("open", "high", "low", "close", "volume", "timestamp")


def _frame_from_arrays(payload: Any, symbol: str = "?") -> pd.DataFrame:
    """Turn Dhan's parallel-array response into a UTC-indexed OHLCV frame."""
    if not isinstance(payload, Mapping):
        raise DataError(f"{symbol}: Dhan history payload was {type(payload).__name__}, not an object")
    missing = [c for c in _CHUNK_COLUMNS if c not in payload]
    if missing:
        raise DataError(
            f"{symbol}: Dhan history payload missing {missing} "
            f"(keys: {sorted(payload)[:8]})"
        )
    lengths = {c: len(payload[c] or []) for c in _CHUNK_COLUMNS}
    n = min(lengths.values()) if lengths else 0
    if n == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    ts = pd.to_datetime(
        np.asarray(payload["timestamp"][:n], dtype="int64"), unit="s", utc=True
    )
    df = pd.DataFrame(
        {
            "open": np.asarray(payload["open"][:n], dtype="float64"),
            "high": np.asarray(payload["high"][:n], dtype="float64"),
            "low": np.asarray(payload["low"][:n], dtype="float64"),
            "close": np.asarray(payload["close"][:n], dtype="float64"),
            "volume": np.asarray(payload["volume"][:n], dtype="float64"),
        },
        index=ts,
    )
    df.index.name = "timestamp"
    return df


def _as_date(value: Optional[str], default: date) -> date:
    if not value:
        return default
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    try:
        return pd.Timestamp(str(value)).date()
    except (ValueError, TypeError):
        return default


def _chunks(start: date, end: date, days: int) -> List[tuple]:
    """Half-open date windows of at most ``days`` each."""
    out = []
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=days - 1), end)
        out.append((cur, nxt))
        cur = nxt + timedelta(days=1)
    return out


class DhanHistorySource:
    """Historical OHLCV from Dhan v2, with the option-chain adapter as transport."""

    name = "dhan"

    #: Set this to construct the source at all; see the module docstring.
    UNVERIFIED_ENV = "TVLAB_DHAN_HISTORY_UNVERIFIED"

    def __init__(
        self,
        adapter: Optional[DhanChainAdapter] = None,
        *,
        credentials: Optional[DhanCredentials] = None,
        base_url: str = DHAN_BASE_URL,
        timeout: float = 20.0,
        request_fn: Optional[Any] = None,
        max_intraday_days: int = MAX_INTRADAY_DAYS,
    ) -> None:
        if os.getenv(self.UNVERIFIED_ENV, "").strip().lower() not in ("1", "true", "yes", "on"):
            raise DataError(
                # The hint leads because `tvlab data` truncates a failed symbol's
                # error to 60 characters in its table; the explanation can be cut,
                # the instruction cannot.
                f"set {self.UNVERIFIED_ENV}=1 to try the live API. This source has "
                "never been run against it, so its payload parser is unverified. "
                "Then run:\n"
                "  tvlab data --market indian_equities --style intraday --data-source dhan "
                "--symbols RELIANCE.NS --timeframe 5m\n"
                "If it returns bars, remove this gate. If the payload differs, "
                "_frame_from_arrays is the only piece to change."
            )
        self.adapter = adapter or DhanChainAdapter(
            credentials=credentials if credentials is not None else DhanCredentials.from_env(),
            base_url=base_url,
            timeout=timeout,
            request_fn=request_fn,
            min_interval_sec=0.0,
        )
        self.max_intraday_days = max(1, int(max_intraday_days))

    @property
    def configured(self) -> bool:
        return self.adapter.configured

    # ------------------------------------------------------------------ helpers
    def spec_for(self, symbol: str) -> Any:
        """Resolve a tvlab symbol (``RELIANCE.NS``, ``NIFTY``, ``^NSEI``) to a Dhan spec."""
        raw = str(symbol).strip()
        alias = _INDEX_ALIASES.get(raw.upper(), raw)
        spec = self.adapter.spec_for(alias)
        if spec is None:
            raise DataError(
                f"{symbol}: no Dhan security_id mapped. Index names resolve from "
                f"DHAN_INDEX_SCRIPS; equities need DHAN_INSTRUMENT_MASTER pointing at "
                f"Dhan's scrip master CSV."
            )
        return spec

    def _body(self, spec: Any, from_d: date, to_d: date, interval: Optional[str]) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "securityId": str(spec.security_id),
            "exchangeSegment": spec.segment,
            "instrument": "INDEX" if str(spec.segment).upper() == "IDX_I" else "EQUITY",
            "oi": False,
            "fromDate": from_d.isoformat(),
            "toDate": to_d.isoformat(),
        }
        if interval is None:
            body["expiryCode"] = 0
        else:
            body["interval"] = interval
            body["start_Time"] = "09:15:00"
            body["end_Time"] = "15:30:00"
        return body

    def _post(self, path: str, body: Mapping[str, Any]) -> Any:
        try:
            return self.adapter.post(path, body)
        except DhanAPIError as exc:
            raise DataError(f"Dhan history: {exc}") from exc

    # -------------------------------------------------------------------- fetch
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "5m",
        start: Optional[str] = None,
        end: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        spec = self.spec_for(symbol)
        tf = str(timeframe or "5m").strip()
        today = datetime.now().date()
        # Intraday is retained for ~5 years; ask for all of it unless told otherwise.
        default_from = today - timedelta(days=1825)
        start_d = _as_date(start, default_from)
        end_d = _as_date(end, today)
        if end_d < start_d:
            start_d, end_d = end_d, start_d

        if tf in _DAILY_TIMEFRAMES:
            payload = self._post(
                "/charts/historical", self._body(spec, start_d, end_d, None)
            )
            frames = [_frame_from_arrays(payload, symbol)]
            path_used = "/charts/historical"
        else:
            interval = _INTRADAY_INTERVALS.get(tf.lower())
            if interval is None:
                raise DataError(
                    f"{symbol}: Dhan history cannot serve timeframe {tf!r}; "
                    f"use one of {sorted(_INTRADAY_INTERVALS)} or 1d (anything else is "
                    f"resampled up by the store)"
                )
            frames = [
                _frame_from_arrays(
                    self._post("/charts/intraday",
                               self._body(spec, a, b, interval)),
                    symbol,
                )
                for a, b in _chunks(start_d, end_d, self.max_intraday_days)
            ]
            path_used = "/charts/intraday"

        frames = [f for f in frames if not f.empty]
        if not frames:
            raise DataError(
                f"{symbol}: Dhan returned no {tf} bars for {start_d}..{end_d} ({path_used})"
            )
        df = pd.concat(frames, axis=0)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        if limit:
            df = df.tail(int(limit))
        df.attrs["source"] = self.name
        df.attrs["dhan_path"] = path_used
        df.attrs["requests"] = len(frames)
        return validate_ohlcv(df, symbol)

    def list_symbols(self) -> List[str]:
        return sorted(self.adapter._specs)  # noqa: SLF001 - the map is the symbol list
