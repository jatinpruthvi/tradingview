"""Optional Dhan v2 REST option-chain adapter and NSE-record normalizer.

Provides a zero-dependency (``urllib.request``) read-only market-data adapter
compatible with :mod:`tvlab.data.option_chain` and
:mod:`tvlab.screener.options_scan`. Normalizes Dhan's ``/v2/optionchain``
response into the exact NSE ``records`` schema so all downstream rule checks,
LTP Calculator features, and Black-Scholes IV fallbacks work uniformly across
both feeds.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .base import DataError

log = logging.getLogger(__name__)

DHAN_BASE_URL = "https://api.dhan.co/v2"

#: Standard Dhan index underlying scrip IDs (`IDX_I` segment).
DHAN_INDEX_SCRIPS: Dict[str, Tuple[int, str]] = {
    "NIFTY": (13, "IDX_I"),
    "BANKNIFTY": (25, "IDX_I"),
    "FINNIFTY": (27, "IDX_I"),
    "MIDCPNIFTY": (442, "IDX_I"),
}


class DhanAPIError(DataError):
    """Raised when Dhan REST endpoints fail authentication, network, or rate limits."""


@dataclass(frozen=True)
class DhanCredentials:
    """Explicit Dhan REST credentials (read from environment by default)."""

    client_id: str
    access_token: str

    @classmethod
    def from_env(
        cls,
        client_id_env: str = "DHAN_CLIENT_ID",
        token_env: str = "DHAN_ACCESS_TOKEN",
    ) -> Optional["DhanCredentials"]:
        client_id = os.getenv(client_id_env, "").strip()
        token = os.getenv(token_env, "").strip()
        if not client_id or not token:
            return None
        return cls(client_id=client_id, access_token=token)


@dataclass(frozen=True)
class DhanUnderlyingSpec:
    """Resolved Dhan underlying metadata needed for option-chain requests."""

    symbol: str
    security_id: int
    segment: str = "NSE_EQ"
    lot_size: Optional[int] = None


def load_dhan_instrument_master(path: str | Path) -> Dict[str, DhanUnderlyingSpec]:
    """Parse a Dhan scrip-master CSV into a symbol -> ``DhanUnderlyingSpec`` map.

    Prefers NSE equity spot rows (``NSE`` / ``E`` / ``EQUITY``) for underlying
    IDs and reads derivative lot sizes (``OPTSTK`` / ``OPTIDX`` / ``FUTSTK``)
    when available in the same master file.
    """
    p = Path(path)
    if not p.exists():
        return {}

    eq_specs: Dict[str, Tuple[int, str]] = {}
    lot_map: Dict[str, int] = {}
    with p.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            exch = str(row.get("SEM_EXM_EXCH_ID") or row.get("EXCH_ID") or "").upper()
            if exch and exch != "NSE":
                continue
            raw_sym = str(
                row.get("SEM_TRADING_SYMBOL")
                or row.get("UNDERLYING_SYMBOL")
                or row.get("SYMBOL_NAME")
                or ""
            ).upper().strip()
            if not raw_sym:
                continue
            sym = raw_sym.split("-")[0]
            inst = str(row.get("SEM_INSTRUMENT_NAME") or row.get("INSTRUMENT") or "").upper()
            try:
                sec_id = int(float(row.get("SEM_SMST_SECURITY_ID") or row.get("SECURITY_ID") or 0))
            except (TypeError, ValueError):
                sec_id = 0
            try:
                lot_val = int(float(row.get("SEM_LOT_UNITS") or row.get("LOT_SIZE") or 0))
            except (TypeError, ValueError):
                lot_val = 0

            if inst in ("OPTSTK", "OPTIDX", "FUTSTK", "FUTIDX") and lot_val > 0 and sym not in lot_map:
                lot_map[sym] = lot_val
            if sec_id > 0 and inst in ("EQUITY", "ES", "") and sym not in eq_specs:
                eq_specs[sym] = (sec_id, "NSE_EQ")
            elif sec_id > 0 and inst == "INDEX" and sym not in eq_specs:
                eq_specs[sym] = (sec_id, "IDX_I")

    out: Dict[str, DhanUnderlyingSpec] = {}
    for sym, (sec_id, seg) in DHAN_INDEX_SCRIPS.items():
        out[sym] = DhanUnderlyingSpec(sym, sec_id, seg, lot_map.get(sym))
    for sym, (sec_id, seg) in eq_specs.items():
        out[sym] = DhanUnderlyingSpec(sym, sec_id, seg, lot_map.get(sym))
    return out


def _num(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return v if v == v else default
    except (TypeError, ValueError):
        return default


def _convert_dhan_leg(raw: Optional[Mapping[str, Any]], lot_size: Optional[int]) -> Dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {}
    ltp = _num(raw.get("last_price") or raw.get("ltp"), 0.0)
    iv = _num(raw.get("implied_volatility") or raw.get("iv"), 0.0)
    oi = int(_num(raw.get("oi") or raw.get("open_interest"), 0.0))
    prev_oi_raw = raw.get("previous_oi") if raw.get("previous_oi") is not None else raw.get("previous_open_interest")
    oi_chg = (oi - int(_num(prev_oi_raw, 0.0))) if prev_oi_raw is not None else int(_num(raw.get("change_in_oi"), 0.0))
    vol = int(_num(raw.get("volume") or raw.get("traded_volume"), 0.0))
    bid = _num(raw.get("top_bid_price") or raw.get("bid"), 0.0)
    ask = _num(raw.get("top_ask_price") or raw.get("ask"), 0.0)
    bid_qty = int(_num(raw.get("top_bid_quantity") or raw.get("bid_qty"), 0.0))
    ask_qty = int(_num(raw.get("top_ask_quantity") or raw.get("ask_qty"), 0.0))
    out: Dict[str, Any] = {
        "lastPrice": ltp,
        "impliedVolatility": iv,
        "openInterest": oi,
        "changeinOpenInterest": oi_chg,
        "totalTradedVolume": vol,
        "buyPrice1": bid,
        "sellPrice1": ask,
        "buyQuantity1": bid_qty,
        "sellQuantity1": ask_qty,
    }
    if lot_size and lot_size > 0:
        out["marketLot"] = int(lot_size)
    return out


def dhan_to_nse_record(
    payload: Mapping[str, Any],
    *,
    spot: Optional[float] = None,
    lot_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Translate a Dhan ``/v2/optionchain`` response into NSE ``records`` shape."""
    data_block = payload.get("data") if isinstance(payload.get("data"), Mapping) else payload
    if not isinstance(data_block, Mapping):
        raise DhanAPIError("Dhan option-chain payload has no 'data' object")

    last_px = _num(data_block.get("last_price") or spot, 0.0)
    oc = data_block.get("oc") or {}
    if not isinstance(oc, Mapping) or not oc:
        raise DhanAPIError("Dhan option-chain payload has empty 'oc' strike table")

    rows: List[Dict[str, Any]] = []
    for k_raw, legs in oc.items():
        if not isinstance(legs, Mapping):
            continue
        strike = _num(k_raw, 0.0)
        if strike <= 0:
            continue
        ce = _convert_dhan_leg(legs.get("ce") or legs.get("CE"), lot_size)
        pe = _convert_dhan_leg(legs.get("pe") or legs.get("PE"), lot_size)
        rows.append({"strikePrice": strike, "CE": ce, "PE": pe})

    rows.sort(key=lambda r: float(r["strikePrice"]))
    rec: Dict[str, Any] = {"underlyingValue": last_px, "data": rows}
    if lot_size and lot_size > 0:
        rec["marketLot"] = int(lot_size)
    return rec


class DhanChainAdapter:
    """Rate-limited Dhan v2 REST option-chain client matching NSE records format."""

    def __init__(
        self,
        credentials: Optional[DhanCredentials] = None,
        *,
        base_url: str = DHAN_BASE_URL,
        timeout: float = 15.0,
        min_interval_sec: float = 3.0,
        master_path: Optional[str | Path] = None,
        request_fn: Optional[Any] = None,
    ) -> None:
        self.credentials = credentials or DhanCredentials.from_env()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.min_interval_sec = float(min_interval_sec)
        self._last_req: Dict[Tuple[int, str, str], float] = {}
        self._request_fn = request_fn
        env_master = master_path or os.getenv("DHAN_INSTRUMENT_MASTER")
        self._specs: Dict[str, DhanUnderlyingSpec] = {
            sym: DhanUnderlyingSpec(sym, sec_id, seg)
            for sym, (sec_id, seg) in DHAN_INDEX_SCRIPS.items()
        }
        if env_master:
            self._specs.update(load_dhan_instrument_master(env_master))

    @property
    def configured(self) -> bool:
        return self.credentials is not None

    def register_spec(self, spec: DhanUnderlyingSpec) -> None:
        self._specs[spec.symbol.upper()] = spec

    def spec_for(self, symbol: str) -> Optional[DhanUnderlyingSpec]:
        return self._specs.get(symbol.replace(".NS", "").upper().strip())

    def _post(self, path: str, body: Mapping[str, Any]) -> Any:
        if self._request_fn is not None:
            return self._request_fn(path, dict(body))
        if self.credentials is None:
            raise DhanAPIError("Dhan credentials not set (DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN)")
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "access-token": self.credentials.access_token,
                "client-id": self.credentials.client_id,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            msg = exc.read().decode("utf-8", errors="replace")
            if exc.code in (401, 403):
                raise DhanAPIError(f"Dhan authentication error HTTP {exc.code}: {msg}") from exc
            raise DhanAPIError(f"Dhan HTTP {exc.code}: {msg}") from exc
        except urllib.error.URLError as exc:
            raise DhanAPIError(f"Dhan URL error: {exc.reason}") from exc

    def post(self, path: str, body: Mapping[str, Any]) -> Any:
        """Public transport for the other Dhan endpoints (history, quotes)."""
        return self._post(path, body)

    def expiries_for_symbol(self, symbol: str) -> List[str]:
        spec = self.spec_for(symbol)
        if spec is None:
            raise DhanAPIError(f"No Dhan security_id mapped for {symbol}")
        payload = self._post(
            "/optionchain/expirylist",
            {"UnderlyingScrip": spec.security_id, "UnderlyingSeg": spec.segment},
        )
        data = payload.get("data") if isinstance(payload, Mapping) else None
        if not isinstance(data, list):
            return []
        return [str(e).strip() for e in data if str(e).strip()]

    def chain_record_for_symbol(self, symbol: str, expiry: str) -> Dict[str, Any]:
        spec = self.spec_for(symbol)
        if spec is None:
            raise DhanAPIError(f"No Dhan security_id mapped for {symbol}")
        key = (spec.security_id, spec.segment, expiry)
        now = time.monotonic()
        wait = self.min_interval_sec - (now - self._last_req.get(key, 0.0))
        if wait > 0 and self._last_req.get(key) is not None:
            time.sleep(wait)
        self._last_req[key] = time.monotonic()
        payload = self._post(
            "/optionchain",
            {
                "UnderlyingScrip": spec.security_id,
                "UnderlyingSeg": spec.segment,
                "Expiry": expiry,
            },
        )
        return dhan_to_nse_record(payload, lot_size=spec.lot_size)
