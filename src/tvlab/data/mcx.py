"""MCX contract symbols: parse them, group them, stitch them.

Why this exists
---------------
An equity market trades a symbol; a commodity market trades a *contract*. The
same underlying is listed several months out, each with its own file, its own
last trading day and its own price. Two things then go wrong silently if the
symbol is treated as a name:

* **A universe of "GOLD, SILVER, CRUDEOIL"** names underlyings that no exchange
  trades. Whatever file is behind ``GOLD.csv`` is one contract's bars wearing a
  permanent name, and a monthly roll inside that file is an unlabelled jump.
* **A stitched series** concatenates contracts without saying so. The seam is a
  real price gap (the carry), and a breakout rule reads it as a move. That is not
  a modelling nicety: on a 0.6% roll it is larger than the edge this repo's ORB
  measured on NSE (+13.4 bp/day).

So the symbol carries the contract, and this module turns it into
``(underlying, year, month)`` so the run can group two GOLD contracts as one bet
and report the seam it stitched.

Symbol forms understood
-----------------------
Both are exports in the wild; the expiry day is *not* decoded, because it is not
in the symbol and MCX publishes the calendar separately.

    GOLD27FEB        underlying + 2-digit year + month code   (broker/vendor)
    GOLD27FEBFUT     same, with the explicit FUT suffix
    GOLD28FEB27      underlying + day + month code + year     (MCX-native style)

An unparseable symbol is not an error: ``underlying_of("RELIANCE.NS")`` returns
it unchanged, so nothing here can affect an equity run.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import pandas as pd

MONTH_CODES: Dict[str, int] = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

#: Underlyings MCX lists. Longest-first matters: ``GOLDM`` (mini gold) and
#: ``SILVERMIC`` (micro silver) both start with a shorter underlying's name, so a
#: greedy prefix match would file a mini contract under the full-size one and put
#: two different contracts in the same correlation bucket.
UNDERLYINGS: Tuple[str, ...] = tuple(sorted({
    "ALUMINIUM", "BRCRUDE", "CARDAMOM", "CASTORSEED", "COPPER", "COTTON",
    "COTTONCANDY", "CPO", "CRUDEOIL", "GOLD", "GOLDGUINEA", "GOLDM",
    "GOLDPETAL", "KAPAS", "LEAD", "MENTHAOIL", "NATURALGAS", "NICKEL",
    "PALMOLEIN", "RMSEED", "SILVER", "SILVERM", "SILVERMIC", "SOYBEAN",
    "ZINC",
}, key=len, reverse=True))

_MON = "|".join(MONTH_CODES)
_WITH_DAY = re.compile(rf"^(?P<u>[A-Z]+)(?P<dd>\d{{2}})(?P<mon>{_MON})(?P<yy>\d{{2}})(?:FUT)?$")
_MONTH_ONLY = re.compile(rf"^(?P<u>[A-Z]+)(?P<yy>\d{{2}})(?P<mon>{_MON})(?:FUT)?$")


@dataclass(frozen=True, order=True)
class McxContract:
    """One tradable MCX contract, decoded from its symbol."""

    underlying: str
    year: int
    month: int
    #: Day of month encoded in the symbol, when the feed spells it that way.
    #: ``None`` means "not stated" - not "expires at the start of the month".
    day: Optional[int] = None
    symbol: str = ""

    @property
    def label(self) -> str:
        """Human form used in reports: ``GOLD Feb 2027``."""
        name = next(k for k, v in MONTH_CODES.items() if v == self.month)
        return f"{self.underlying} {name.title()} {self.year}"

    @property
    def sort_key(self) -> Tuple[int, int, int]:
        return (self.year, self.month, self.day or 0)


def parse_contract(symbol: str) -> Optional[McxContract]:
    """Decode an MCX contract symbol, or return ``None`` if it is not one."""
    raw = str(symbol or "").strip().upper()
    if not raw:
        return None
    for pattern in (_WITH_DAY, _MONTH_ONLY):
        m = pattern.match(raw)
        if not m:
            continue
        underlying = m.group("u")
        if underlying not in UNDERLYINGS:
            # e.g. "RELIANCE27FEB" is not an MCX contract; do not invent one.
            continue
        day = int(m.group("dd")) if "dd" in m.groupdict() and m.group("dd") else None
        return McxContract(
            underlying=underlying,
            year=2000 + int(m.group("yy")),
            month=MONTH_CODES[m.group("mon")],
            day=day,
            symbol=raw,
        )
    return None


def underlying_of(symbol: str) -> str:
    """Grouping key for a symbol: contracts of one underlying share it.

    Unparseable symbols are their own underlying, which is what an equity
    universe expects.
    """
    c = parse_contract(symbol)
    return c.underlying if c else str(symbol)


def group_by_underlying(symbols: Iterable[str]) -> Dict[str, List[str]]:
    """``{underlying: [contract, ...]}`` in expiry order."""
    out: Dict[str, List[str]] = {}
    for sym in symbols:
        out.setdefault(underlying_of(sym), []).append(str(sym))
    for syms in out.values():
        syms.sort(key=lambda s: (parse_contract(s).sort_key if parse_contract(s) else (0, 0, 0)))
    return out


def roll_gap_pct(prev_close: float, next_open: float) -> Optional[float]:
    """Carry across a roll, as a fraction of the expiring contract's close."""
    if not prev_close or prev_close <= 0 or next_open is None:
        return None
    return float(next_open) / float(prev_close) - 1.0


def stitch_continuous(
    frames: Mapping[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Concatenate per-contract frames in expiry order and report every seam.

    The returned second frame has one row per roll - ``from_contract``,
    ``to_contract``, both prices and ``gap_pct`` - so a run can say what it
    stitched instead of hiding it. Frames are kept as they are: this does NOT
    back-adjust prices. An adjusted series is a different (and defensible)
    choice, but it must be an explicit one, not a side effect of convenience.
    """
    parsed: List[Tuple[McxContract, str]] = []
    for sym in frames:
        c = parse_contract(sym)
        if c is None:
            raise ValueError(
                f"{sym!r} is not an MCX contract symbol, so it cannot be ordered "
                f"by expiry; use e.g. GOLD27FEB, or stitch the series yourself"
            )
        parsed.append((c, str(sym)))
    if not parsed:
        return pd.DataFrame(), pd.DataFrame()
    parsed.sort(key=lambda item: item[0].sort_key)

    pieces: List[pd.DataFrame] = []
    seams: List[Dict[str, object]] = []
    for i, (contract, sym) in enumerate(parsed):
        df = frames[sym]
        if df is None or len(df) == 0:
            continue
        if pieces:
            prev_sym = parsed[i - 1][1]
            prev = pieces[-1]
            if len(prev):
                seams.append({
                    "underlying": contract.underlying,
                    "from_contract": prev_sym,
                    "to_contract": sym,
                    "from_close": float(prev["close"].iloc[-1]),
                    "to_open": float(df["open"].iloc[0]),
                    "gap_pct": roll_gap_pct(float(prev["close"].iloc[-1]),
                                            float(df["open"].iloc[0])),
                })
        pieces.append(df)

    if not pieces:
        return pd.DataFrame(), pd.DataFrame(seams)
    stitched = pd.concat(pieces, axis=0).sort_index()
    stitched = stitched[~stitched.index.duplicated(keep="last")]
    stitched.attrs["underlying"] = parsed[0][0].underlying
    stitched.attrs["contracts"] = [sym for _, sym in parsed]
    return stitched, pd.DataFrame(seams)
