"""OpenAlgo Analyzer Mode (sandbox/paper trading) HTTP REST bridge.

Integrates ``tvlab`` scanners with a locally running `marketcalls/openalgo`
server over HTTP REST (``/api/v1/*``), without importing or copying any AGPL
server code into ``tvlab``.

Safety-first design
-------------------
OpenAlgo routes orders to its internal simulation database (``sandbox.db``)
when **Analyzer Mode** is enabled, while still streaming live broker prices.
By default (:attr:`OpenAlgoConfig.require_analyzer` ``= True``), this client
verifies ``POST /api/v1/analyzer`` returns ``analyze_mode == true`` before
submitting *any* order or closing positions, and refuses to proceed if live
broker routing is active.

Configuration resolution order
------------------------------
1. Explicit arguments passed to :func:`load_openalgo_config`
2. Environment variables: ``OPENALGO_HOST``, ``OPENALGO_API_KEY``,
   ``OPENALGO_STRATEGY``
3. ``KEY=VALUE`` env file (checked in order: ``OPENALGO_ENV_FILE``,
   ``data/cache/openalgo.env``, ``data/cache/creds.env``)
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..backtest.option_costs import resolve_lot_size
from ..config import REPO_ROOT
from ..data.base import DataError

log = logging.getLogger(__name__)

DEFAULT_OPENALGO_HOST = "http://127.0.0.1:5000"
DEFAULT_OPENALGO_ENV_PATHS: Tuple[Path, ...] = (
    REPO_ROOT / "data" / "cache" / "openalgo.env",
    REPO_ROOT / "data" / "cache" / "creds.env",
)

JsonPostFn = Callable[[str, Dict[str, Any], float], Dict[str, Any]]


class OpenAlgoError(DataError):
    """Raised when the OpenAlgo server is unreachable or returns an error."""


class OpenAlgoSafetyError(OpenAlgoError):
    """Raised when Analyzer Mode is OFF and live trading would otherwise occur."""


@dataclass(frozen=True)
class OpenAlgoConfig:
    """Connection and safety settings for a local OpenAlgo instance."""

    api_key: str
    host: str = DEFAULT_OPENALGO_HOST
    strategy: str = "tvlab"
    require_analyzer: bool = True
    timeout: float = 15.0

    @property
    def base_url(self) -> str:
        return self.host.rstrip("/") + "/api/v1"


def _parse_env_file(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.exists():
        return out
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                out[k] = v
    except OSError as exc:
        log.debug("could not read env file %s (%s)", path, exc)
    return out


def load_openalgo_config(
    *,
    host: Optional[str] = None,
    api_key: Optional[str] = None,
    strategy: Optional[str] = None,
    env_file: Optional[Path] = None,
    require_analyzer: bool = True,
) -> OpenAlgoConfig:
    """Resolve OpenAlgo host & API key from args, env vars, or gitignored env files."""
    file_vals: Dict[str, str] = {}
    candidates: List[Path] = []
    if env_file is not None:
        candidates.append(env_file)
    env_override = os.getenv("OPENALGO_ENV_FILE", "").strip()
    if env_override:
        candidates.append(Path(env_override))
    candidates.extend(DEFAULT_OPENALGO_ENV_PATHS)

    for p in candidates:
        parsed = _parse_env_file(p)
        for k, v in parsed.items():
            file_vals.setdefault(k, v)

    resolved_key = (
        (api_key or "").strip()
        or os.getenv("OPENALGO_API_KEY", "").strip()
        or file_vals.get("OPENALGO_API_KEY", "").strip()
    )
    resolved_host = (
        (host or "").strip()
        or os.getenv("OPENALGO_HOST", "").strip()
        or file_vals.get("OPENALGO_HOST", "").strip()
        or DEFAULT_OPENALGO_HOST
    )
    resolved_strategy = (
        (strategy or "").strip()
        or os.getenv("OPENALGO_STRATEGY", "").strip()
        or file_vals.get("OPENALGO_STRATEGY", "").strip()
        or "tvlab"
    )
    if not resolved_key:
        raise OpenAlgoError(
            "OpenAlgo API key not configured. Set OPENALGO_API_KEY in the environment "
            f"or add OPENALGO_API_KEY=<your_key> to {DEFAULT_OPENALGO_ENV_PATHS[0]}."
        )
    return OpenAlgoConfig(
        api_key=resolved_key,
        host=resolved_host,
        strategy=resolved_strategy,
        require_analyzer=require_analyzer,
    )


def _default_post_json(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", "replace")[:300]
        except Exception:  # noqa: BLE001
            pass
        raise OpenAlgoError(f"OpenAlgo HTTP {exc.code} from {url}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise OpenAlgoError(
            f"Could not reach OpenAlgo at {url}: {exc.reason}. "
            "Start your local OpenAlgo server (default http://127.0.0.1:5000)."
        ) from exc

    try:
        data = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as exc:
        raise OpenAlgoError(f"OpenAlgo {url} returned non-JSON: {raw[:200]!r}") from exc
    if not isinstance(data, dict):
        raise OpenAlgoError(f"OpenAlgo {url} returned unexpected payload type {type(data).__name__}")
    return data


def resolve_strategy_name(
    base_strategy: str,
    tier: Optional[str] = None,
    exit_mode: Optional[str] = None,
) -> str:
    """Tag OpenAlgo ``strategy`` by scanner tier and optional A/B exit mode.

    Examples
    --------
    - ``resolve_strategy_name("tvlab", "HIGH") -> "tvlab_high"``
    - ``resolve_strategy_name("tvlab", "WEAK", "dynamic") -> "tvlab_weak__dynamic"``
    """
    base = (base_strategy or "tvlab").strip() or "tvlab"
    out = base
    if tier:
        norm = str(tier).strip().lower().replace("-", "_").replace(" ", "_")
        alias = {"swing_options": "swing_opt", "swing": "swing_opt"}.get(norm, norm)
        suffix = f"_{alias}"
        if not out.lower().endswith(suffix):
            out = f"{out}{suffix}"
    if exit_mode:
        em = str(exit_mode).strip().lower().replace("-", "_")
        em_suffix = f"__{em}"
        if not out.lower().endswith(em_suffix):
            out = f"{out}{em_suffix}"
    return out


def format_openalgo_nfo_symbol(
    symbol: str,
    expiry: str,
    strike: float,
    option_type: str,
) -> str:
    """Format an NSE option into OpenAlgo's NFO symbology: ``BASEDDMMMYYSTRIKECE|PE``.

    Example: ``("M&M", "29-Dec-2026", 3400.0, "CE") -> "M&M29DEC263400CE"``.
    """
    base = str(symbol).replace(".NS", "").upper().strip()
    opt = str(option_type).upper().strip()
    if opt not in ("CE", "PE"):
        raise OpenAlgoError(f"Invalid option_type {option_type!r}; expected 'CE' or 'PE'")

    dt: Optional[datetime] = None
    exp_s = str(expiry).strip()
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d%b%Y", "%d%b%y", "%d-%m-%Y"):
        try:
            dt = datetime.strptime(exp_s, fmt)
            break
        except ValueError:
            continue
    if dt is None:
        raise OpenAlgoError(f"Could not parse expiry date {expiry!r}")
    exp_tok = dt.strftime("%d%b%y").upper()

    k_val = float(strike)
    k_str = str(int(round(k_val))) if abs(k_val - round(k_val)) < 1e-6 else f"{k_val:g}"
    return f"{base}{exp_tok}{k_str}{opt}"


@dataclass(frozen=True)
class OpenAlgoOrderRequest:
    """Normalized OpenAlgo ``/api/v1/placeorder`` payload with tvlab risk context."""

    symbol: str
    exchange: str          # "NFO" | "NSE"
    action: str            # "BUY" | "SELL"
    quantity: int
    pricetype: str = "LIMIT"   # "LIMIT" | "MARKET" | "SL" | "SL-M"
    product: str = "MIS"       # "MIS" | "NRML" | "CNC"
    price: float = 0.0
    trigger_price: float = 0.0
    disclosed_quantity: int = 0
    strategy: str = "tvlab"
    # Advisory metadata (not sent to placeorder, shown in dry-run/logs)
    underlying: Optional[str] = None
    setup: Optional[str] = None
    tier: Optional[str] = None
    #: Contract lot size (advisory). Lets the exit manager count lots for
    #: partial profit-taking without re-resolving the underlying.
    lot_size: Optional[int] = None
    spot_stop: Optional[float] = None
    option_stop: Optional[float] = None
    option_target: Optional[float] = None
    breakout_level: Optional[float] = None

    def to_placeorder_payload(self, api_key: str) -> Dict[str, Any]:
        pt = self.pricetype.upper().strip()
        px = round(float(self.price), 2) if pt not in ("MARKET", "SL-M") else 0.0
        trig = round(float(self.trigger_price), 2) if self.trigger_price else 0.0
        return {
            "apikey": api_key,
            "strategy": self.strategy,
            "symbol": self.symbol,
            "action": self.action.upper(),
            "exchange": self.exchange.upper(),
            "pricetype": pt,
            "product": self.product.upper(),
            "quantity": int(self.quantity),
            "price": px,
            "trigger_price": trig,
            "disclosed_quantity": int(self.disclosed_quantity),
        }

    def summary_dict(self) -> Dict[str, Any]:
        return asdict(self)


def order_from_option_candidate(
    cand: Any,
    *,
    strategy: str = "tvlab",
    product: str = "MIS",
    pricetype: str = "LIMIT",
    lots_override: Optional[int] = None,
    lot_map: Optional[Mapping[str, int]] = None,
    tier: Optional[str] = None,
    tag_by_tier: bool = True,
    exit_mode: Optional[str] = None,
) -> OpenAlgoOrderRequest:
    """Convert an approved ``OptionScanCandidate`` (or ``SwingOptionOverlay``) into an NFO BUY order."""
    expiry = getattr(cand, "expiry", None)
    strike = getattr(cand, "strike", None)
    opt_type = getattr(cand, "option_type", None) or "CE"
    if not expiry or strike is None:
        raise OpenAlgoError(f"{getattr(cand, 'symbol', '?')}: missing option expiry/strike")

    nfo_sym = format_openalgo_nfo_symbol(cand.symbol, expiry, float(strike), opt_type)
    lot_sz = getattr(cand, "lot_size", None) or resolve_lot_size(cand.symbol, lot_map=lot_map)
    if not lot_sz or lot_sz <= 0:
        raise OpenAlgoError(f"{cand.symbol}: unknown F&O lot size (pass --lot-size or lot_map)")

    lots = int(lots_override) if lots_override is not None else int(getattr(cand, "recommended_lots", None) or 1)
    qty = max(1, lots) * int(lot_sz)

    limit_px = getattr(cand, "opt_entry_limit", None)
    ltp_px = getattr(cand, "option_ltp", None)
    ref_px = limit_px if limit_px is not None else ltp_px
    pt = pricetype.upper().strip()
    if pt != "MARKET" and (ref_px is None or float(ref_px) <= 0):
        raise OpenAlgoError(f"{cand.symbol} ({nfo_sym}): no valid option price for LIMIT order")

    sl_px = getattr(cand, "entry_prem_stop", None)
    if sl_px is None:
        sl_px = getattr(cand, "premium_stop", None)
    if sl_px is None:
        sl_px = getattr(cand, "prem_stop", None)
    tp_px = getattr(cand, "entry_prem_target", None)
    if tp_px is None:
        tp_px = getattr(cand, "premium_target", None)
    if tp_px is None:
        tp_px = getattr(cand, "prem_target1", None)
    if sl_px is None and ltp_px is not None and float(ltp_px) > 0 and str(tier or "").upper() == "SWING_OPT":
        sl_px = round(float(ltp_px) * 0.60, 2)
    if tp_px is None and ltp_px is not None and float(ltp_px) > 0 and str(tier or "").upper() == "SWING_OPT":
        tp_px = round(float(ltp_px) * 2.00, 2)

    spot_sl = getattr(cand, "underlying_stop", None)
    if spot_sl is None:
        spot_sl = getattr(cand, "spot_stop", None)
    setup_lbl = getattr(cand, "setup", None) or getattr(cand, "trigger", None)
    brk_lvl = getattr(cand, "breakout_level", None)
    if brk_lvl is None:
        brk_lvl = getattr(cand, "donchian_20_high", None) or getattr(cand, "pdh", None)
    tagged_strat = (
        resolve_strategy_name(strategy, tier, exit_mode=exit_mode)
        if tag_by_tier
        else resolve_strategy_name(strategy, exit_mode=exit_mode)
    )

    return OpenAlgoOrderRequest(
        symbol=nfo_sym,
        exchange="NFO",
        action="BUY",
        quantity=qty,
        pricetype=pt,
        product=product.upper().strip(),
        price=round(float(ref_px), 2) if (pt != "MARKET" and ref_px is not None) else 0.0,
        strategy=tagged_strat,
        underlying=str(cand.symbol).upper(),
        setup=setup_lbl,
        tier=tier,
        lot_size=int(lot_sz),
        spot_stop=spot_sl,
        option_stop=sl_px,
        option_target=tp_px,
        breakout_level=float(brk_lvl) if brk_lvl is not None else None,
    )


def order_from_delivery_candidate(
    cand: Any,
    *,
    strategy: str = "tvlab",
    product: str = "CNC",
    pricetype: str = "LIMIT",
    shares_override: Optional[int] = None,
    tier: str = "DELIVERY",
    tag_by_tier: bool = True,
    exit_mode: Optional[str] = None,
) -> OpenAlgoOrderRequest:
    """Convert an approved ``DeliverySwingCandidate`` into an NSE equity BUY order."""
    qty = int(shares_override) if shares_override is not None else int(getattr(cand, "recommended_shares", 0) or 0)
    if qty <= 0:
        raise OpenAlgoError(f"{cand.symbol}: recommended_shares is 0; pass --qty or raise capital")
    px = getattr(cand, "entry_max_open", None) or getattr(cand, "close", None)
    pt = pricetype.upper().strip()
    if pt != "MARKET" and (px is None or float(px) <= 0):
        raise OpenAlgoError(f"{cand.symbol}: missing entry price for delivery LIMIT order")
    tagged_strat = (
        resolve_strategy_name(strategy, tier, exit_mode=exit_mode)
        if tag_by_tier
        else resolve_strategy_name(strategy, exit_mode=exit_mode)
    )
    return OpenAlgoOrderRequest(
        symbol=str(cand.symbol).replace(".NS", "").upper().strip(),
        exchange="NSE",
        action="BUY",
        quantity=qty,
        pricetype=pt,
        product=product.upper().strip(),
        price=round(float(px), 2) if (pt != "MARKET" and px is not None) else 0.0,
        strategy=tagged_strat,
        underlying=str(cand.symbol).upper(),
        setup=getattr(cand, "setup", None),
        tier=tier,
        lot_size=1,  # cash-equity shares, not F&O contracts
        spot_stop=getattr(cand, "stop_price", None),
        option_stop=getattr(cand, "stop_price", None),
        option_target=getattr(cand, "target_price", None),
    )


class OpenAlgoClient:
    """HTTP client for OpenAlgo v1 REST endpoints with strict Analyzer Mode guard."""

    def __init__(
        self,
        config: OpenAlgoConfig,
        *,
        poster: Optional[JsonPostFn] = None,
    ) -> None:
        self.config = config
        self._post: JsonPostFn = poster or _default_post_json

    def _call(self, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"{self.config.base_url}/{path.lstrip('/')}"
        body = {"apikey": self.config.api_key}
        if payload:
            body.update(payload)
        resp = self._post(url, body, self.config.timeout)
        status = str(resp.get("status") or "").lower()
        if status == "error":
            msg = resp.get("message") or resp.get("error") or str(resp)
            raise OpenAlgoError(f"OpenAlgo {path} returned error: {msg}")
        return resp

    # -------------------------------------------------------- analyzer guard
    def analyzer_status(self) -> Dict[str, Any]:
        """Return OpenAlgo analyzer status dict (e.g. ``analyze_mode``, ``mode``)."""
        resp = self._call("analyzer")
        data = resp.get("data")
        if isinstance(data, dict):
            return data
        return resp

    def set_analyzer_mode(self, enabled: bool = True) -> Dict[str, Any]:
        """Toggle OpenAlgo Analyzer Mode via ``/api/v1/analyzer/toggle``."""
        try:
            resp = self._call("analyzer/toggle", {"mode": bool(enabled)})
        except OpenAlgoError:
            resp = self._call("analyzer", {"mode": bool(enabled)})
        data = resp.get("data")
        return data if isinstance(data, dict) else resp

    def ensure_analyzer_mode(self, *, auto_enable: bool = False) -> Dict[str, Any]:
        """Verify Analyzer Mode is ON; optionally enable it, else raise ``OpenAlgoSafetyError``."""
        st = self.analyzer_status()
        is_on = bool(st.get("analyze_mode")) or str(st.get("mode") or "").lower() == "analyze"
        if not is_on and auto_enable:
            self.set_analyzer_mode(True)
            st = self.analyzer_status()
            is_on = bool(st.get("analyze_mode")) or str(st.get("mode") or "").lower() == "analyze"
        if not is_on:
            raise OpenAlgoSafetyError(
                "REFUSED: OpenAlgo Analyzer Mode is OFF (live broker execution is active). "
                "Enable Analyzer Mode in OpenAlgo or pass --enable-analyzer to switch "
                "OpenAlgo into paper/sandbox mode before sending orders."
            )
        return st

    # ----------------------------------------------------------- account info
    def funds(self) -> Dict[str, Any]:
        resp = self._call("funds")
        data = resp.get("data")
        return data if isinstance(data, dict) else resp

    def orderbook(self) -> Dict[str, Any]:
        resp = self._call("orderbook")
        data = resp.get("data")
        return data if isinstance(data, dict) else resp

    def tradebook(self) -> List[Dict[str, Any]]:
        resp = self._call("tradebook")
        data = resp.get("data")
        return list(data) if isinstance(data, list) else []

    def positionbook(self) -> List[Dict[str, Any]]:
        resp = self._call("positionbook")
        data = resp.get("data")
        return list(data) if isinstance(data, list) else []

    def lookup_symbol(self, symbol: str, exchange: str = "NSE") -> Dict[str, Any]:
        resp = self._call("symbol", {"symbol": symbol, "exchange": exchange})
        data = resp.get("data")
        return data if isinstance(data, dict) else resp

    def quotes(self, symbol: str, exchange: str = "NSE") -> Dict[str, Any]:
        resp = self._call("quotes", {"symbol": symbol, "exchange": exchange})
        data = resp.get("data")
        return data if isinstance(data, dict) else resp

    # ---------------------------------------------------------- order routing
    def place_order(
        self,
        order: OpenAlgoOrderRequest,
        *,
        auto_enable_analyzer: bool = False,
    ) -> Dict[str, Any]:
        """Submit an order to OpenAlgo after verifying Analyzer Mode when guarded."""
        if self.config.require_analyzer:
            self.ensure_analyzer_mode(auto_enable=auto_enable_analyzer)
        payload = order.to_placeorder_payload(self.config.api_key)
        return self._call("placeorder", payload)

    def modify_order(
        self,
        order_id: str,
        order: OpenAlgoOrderRequest,
        *,
        auto_enable_analyzer: bool = False,
    ) -> Dict[str, Any]:
        """Modify an open/trigger-pending order via OpenAlgo ``/api/v1/modifyorder``."""
        if self.config.require_analyzer:
            self.ensure_analyzer_mode(auto_enable=auto_enable_analyzer)
        payload = order.to_placeorder_payload(self.config.api_key)
        payload["orderid"] = str(order_id)
        return self._call("modifyorder", payload)

    def cancel_order(
        self,
        order_id: str,
        *,
        strategy: Optional[str] = None,
        auto_enable_analyzer: bool = False,
    ) -> Dict[str, Any]:
        """Cancel an open/trigger-pending order via OpenAlgo ``/api/v1/cancelorder``."""
        if self.config.require_analyzer:
            self.ensure_analyzer_mode(auto_enable=auto_enable_analyzer)
        return self._call(
            "cancelorder",
            {"orderid": str(order_id), "strategy": strategy or self.config.strategy},
        )

    def close_position(
        self,
        *,
        strategy: Optional[str] = None,
        auto_enable_analyzer: bool = False,
    ) -> Dict[str, Any]:
        """Call OpenAlgo ``/closeposition``.

        .. warning::
            OpenAlgo accepts only ``strategy`` on this endpoint and ignores it when
            squaring off: the sandbox closes every open position and the live
            broker calls ``close_all_positions``. Use
            :meth:`close_strategy_positions` unless an account-wide square-off is
            explicitly intended.
        """
        if self.config.require_analyzer:
            self.ensure_analyzer_mode(auto_enable=auto_enable_analyzer)
        return self._call("closeposition", {"strategy": strategy or self.config.strategy})

    def strategy_open_positions(
        self,
        *,
        strategy: Optional[str] = None,
        strategy_prefix: Optional[str] = None,
        product: Optional[str] = None,
        historical_trades: Optional[Iterable[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Attribute open positions to strategies without closing anything.

        OpenAlgo's positionbook rows carry no strategy, so fills from the
        tradebook (falling back to filled orderbook rows, and optional
        ``historical_trades`` for prior-day ``NRML``/``CNC`` carryovers) are
        netted per ``(strategy, symbol, exchange, product)`` and then capped by
        the quantity actually open in the positionbook.

        Returns ``{"positions": [...], "unattributed": <units>, "other_strategies": <units>}``.
        Units belonging to other strategies outside the requested filter are
        accounted separately and never misreported as unattributed.
        """
        positions = self.positionbook()
        available = _open_position_quantities(positions, product=product)
        if not available:
            return {"positions": [], "unattributed": 0, "other_strategies": 0}

        try:
            trades = self.tradebook()
        except OpenAlgoError:
            trades = []
        nets = _net_strategy_quantities(trades)
        if not nets:
            try:
                ob = self.orderbook()
            except OpenAlgoError:
                ob = {}
            nets = _net_strategy_quantities(ob.get("orders") or [], orderbook=True)

        # Supplement carryover positions (e.g. yesterday's NRML/CNC) with historical fills
        # only for contract keys that have no net fills in today's tradebook/orderbook.
        if historical_trades is not None:
            today_keys = {(sym, exch, row_prod) for (_s, sym, exch, row_prod) in nets}
            hist_nets = _net_strategy_quantities(historical_trades)
            for nk, nq in hist_nets.items():
                if (nk[1], nk[2], nk[3]) not in today_keys:
                    nets[nk] = nq

        prefix = (strategy_prefix or "").strip().lower()
        exact = (strategy or "").strip().lower()
        prod = (product or "").strip().upper()

        def _matches_filter(strat_name: str, row_prod: str) -> bool:
            if prod and row_prod != prod:
                return False
            tag = strat_name.lower()
            if exact and tag != exact and not tag.startswith(exact + "__"):
                return False
            if prefix and not (tag == prefix or tag.startswith(prefix + "_")):
                return False
            return True

        plan: List[Dict[str, Any]] = []
        other_units = 0.0
        # 1. Allocate open positionbook units to requested matching strategies
        for (strat, symbol, exchange, row_product), net_qty in sorted(nets.items()):
            if not _matches_filter(strat, row_product):
                continue
            key = (symbol, exchange, row_product)
            avail = available.get(key, 0.0)
            qty = int(min(round(net_qty), round(avail)))
            if qty <= 0:
                continue
            plan.append(
                {
                    "strategy": strat,
                    "symbol": symbol,
                    "exchange": exchange,
                    "product": row_product,
                    "quantity": qty,
                }
            )
            available[key] = max(0.0, avail - qty)

        # Total open units NOT covered by the requested filter (legacy caller contract)
        remaining_after_filter = int(round(sum(available.values())))

        # 2. Subtract known open positions held by *other* strategies to distinguish
        # genuinely unattributed/manual units from positions owned by other strategies.
        truly_avail = dict(available)
        for (strat, symbol, exchange, row_product), net_qty in sorted(nets.items()):
            if _matches_filter(strat, row_product):
                continue
            key = (symbol, exchange, row_product)
            avail = truly_avail.get(key, 0.0)
            taken = min(round(net_qty), round(avail))
            if taken > 0:
                other_units += taken
                truly_avail[key] = max(0.0, avail - taken)

        return {
            "positions": plan,
            "unattributed": remaining_after_filter,
            "other_strategies": int(round(other_units)),
            "truly_unattributed": int(round(sum(truly_avail.values()))),
        }

    def close_strategy_positions(
        self,
        *,
        strategy: Optional[str] = None,
        strategy_prefix: Optional[str] = None,
        product: Optional[str] = None,
        auto_enable_analyzer: bool = False,
        exclude_symbols: Optional[Iterable[Tuple[str, str]]] = None,
        exclude_positions: Optional[Iterable[Tuple[str, str, str]]] = None,
        historical_trades: Optional[Iterable[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Square off only positions attributable to the requested strategies.

        Each exit is a per-position ``SELL MARKET`` tagged with the position's
        own strategy, so one arm's EOD close cannot flatten another arm, another
        tier, or a position opened outside tvlab. Per-order failures are isolated
        and returned in ``errors`` instead of aborting the remaining exits.
        """
        plan = self.strategy_open_positions(
            strategy=strategy,
            strategy_prefix=strategy_prefix,
            product=product,
            historical_trades=historical_trades,
        )
        from .report import strategy_to_tier

        excluded_syms = {(str(s).upper(), str(e).upper()) for s, e in (exclude_symbols or ())}
        excluded_pos = {
            (str(st).strip().lower(), str(s).upper(), str(e).upper())
            for st, s, e in (exclude_positions or ())
        }
        executed: List[Dict[str, Any]] = []
        errors: Dict[str, str] = {}
        unattributed = plan["unattributed"]
        for row in plan["positions"]:
            sym_up = str(row["symbol"]).upper()
            exch_up = str(row["exchange"]).upper()
            strat_low = str(row["strategy"]).strip().lower()
            if (sym_up, exch_up) in excluded_syms or (strat_low, sym_up, exch_up) in excluded_pos:
                # Already exited as a tracked position; do not double-sell or
                # report it as unattributed residue.
                continue
            req = OpenAlgoOrderRequest(
                symbol=row["symbol"],
                exchange=row["exchange"],
                action="SELL",
                quantity=int(row["quantity"]),
                pricetype="MARKET",
                product=row["product"],
                price=0.0,
                strategy=row["strategy"],
                setup="EOD_SQUAREOFF",
                tier=strategy_to_tier(row["strategy"], base_strategy=self.config.strategy),
            )
            try:
                resp = self.place_order(req, auto_enable_analyzer=auto_enable_analyzer)
            except Exception as exc:  # noqa: BLE001
                errors[f"{row['strategy']}:{row['symbol']}"] = f"{type(exc).__name__}: {exc}"
                continue
            executed.append(
                {
                    **req.summary_dict(),
                    "action": "CLOSE_STRATEGY",
                    "execution_status": "EOD_EXIT_EXECUTED",
                    "orderid": resp.get("orderid"),
                    "response": resp,
                }
            )
        return {
            "strategy": strategy,
            "strategy_prefix": strategy_prefix,
            "executed": executed,
            "errors": errors,
            "unattributed": unattributed,
            "other_strategies": plan.get("other_strategies", 0),
            "truly_unattributed": plan.get("truly_unattributed", unattributed),
        }


def _row_float(row: Mapping[str, Any], *keys: str) -> float:
    for key in keys:
        try:
            val = float(row.get(key) or 0.0)
        except (TypeError, ValueError):
            continue
        if val:
            return val
    return 0.0


def _net_strategy_quantities(
    rows: Iterable[Mapping[str, Any]],
    *,
    orderbook: bool = False,
) -> Dict[Tuple[str, str, str, str], float]:
    """Signed open quantity per ``(strategy, symbol, exchange, product)``.

    Uses actual fills from the tradebook. When only an orderbook is available,
    only filled/complete rows are counted so pending or rejected orders do not
    create phantom exits.
    """
    nets: Dict[Tuple[str, str, str, str], float] = {}
    for row in rows:
        strategy = str(row.get("strategy") or "").strip()
        symbol = str(row.get("symbol") or "").strip().upper()
        exchange = str(row.get("exchange") or "").strip().upper()
        product = str(row.get("product") or "").strip().upper()
        action = str(row.get("action") or "").strip().upper()
        if not strategy or not symbol or action not in ("BUY", "SELL"):
            continue
        if orderbook:
            status = str(row.get("order_status") or "").strip().lower()
            if status not in ("complete", "filled", "executed"):
                continue
            qty = abs(_row_float(row, "filled_quantity", "quantity"))
        else:
            qty = abs(_row_float(row, "quantity", "filled_quantity"))
        if qty <= 0:
            continue
        key = (strategy, symbol, exchange, product)
        nets[key] = nets.get(key, 0.0) + (qty if action == "BUY" else -qty)
    return {k: v for k, v in nets.items() if v > 1e-9}


def _open_position_quantities(
    positions: Iterable[Mapping[str, Any]],
    *,
    product: Optional[str] = None,
) -> Dict[Tuple[str, str, str], float]:
    out: Dict[Tuple[str, str, str], float] = {}
    wanted_product = (product or "").strip().upper()
    for row in positions:
        symbol = str(row.get("symbol") or "").strip().upper()
        exchange = str(row.get("exchange") or "").strip().upper()
        row_product = str(row.get("product") or "").strip().upper()
        if not symbol:
            continue
        if wanted_product and row_product != wanted_product:
            continue
        qty = abs(_row_float(row, "quantity", "netqty", "net_qty", "qty"))
        if qty > 0:
            key = (symbol, exchange, row_product)
            out[key] = out.get(key, 0.0) + qty
    return out


def _existing_active_keys(
    client: OpenAlgoClient,
) -> Tuple[set[Tuple[str, str]], set[Tuple[str, str, str]]]:
    """Return ``((SYMBOL, EXCHANGE), (SYMBOL, EXCHANGE, STRATEGY))`` active keys."""
    sym_keys: set[Tuple[str, str]] = set()
    strat_keys: set[Tuple[str, str, str]] = set()
    try:
        ob = client.orderbook()
        for o in ob.get("orders") or []:
            st = str(o.get("order_status") or "").lower()
            if st in ("open", "pending", "complete", "trigger pending", "after market order req received"):
                sym = str(o.get("symbol") or "").upper()
                exch = str(o.get("exchange") or "").upper()
                strat = str(o.get("strategy") or "").strip().lower()
                sym_keys.add((sym, exch))
                if strat:
                    strat_keys.add((sym, exch, strat))
    except Exception:  # noqa: BLE001
        pass
    try:
        for p in client.positionbook():
            qty = float(p.get("quantity") or p.get("netqty") or 0.0)
            if abs(qty) > 0:
                sym_keys.add((str(p.get("symbol") or "").upper(), str(p.get("exchange") or "").upper()))
    except Exception:  # noqa: BLE001
        pass
    return sym_keys, strat_keys


def execute_paper_orders(
    client: OpenAlgoClient,
    orders: Sequence[OpenAlgoOrderRequest],
    *,
    dry_run: bool = True,
    skip_duplicates: bool = True,
    auto_enable_analyzer: bool = False,
    dedupe_by_strategy: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Preview or submit ``orders`` to OpenAlgo Analyzer Mode safely."""
    if not orders:
        return []

    existing_sym: set[Tuple[str, str]] = set()
    existing_strat: set[Tuple[str, str, str]] = set()
    if not dry_run:
        if client.config.require_analyzer:
            client.ensure_analyzer_mode(auto_enable=auto_enable_analyzer)
        if skip_duplicates:
            existing_sym, existing_strat = _existing_active_keys(client)

    results: List[Dict[str, Any]] = []
    for req in orders:
        sym_key = (req.symbol.upper(), req.exchange.upper())
        strat_norm = str(req.strategy or "").strip().lower()
        strat_key = (*sym_key, strat_norm)
        use_strat_dedupe = (
            dedupe_by_strategy if dedupe_by_strategy is not None else ("__" in strat_norm)
        )
        row = req.summary_dict()
        if dry_run:
            row["execution_status"] = "DRY_RUN"
            row["orderid"] = None
            results.append(row)
            continue

        is_dup = (strat_key in existing_strat) if use_strat_dedupe else (sym_key in existing_sym)
        if skip_duplicates and is_dup:
            row["execution_status"] = "SKIPPED_DUPLICATE"
            row["orderid"] = None
            results.append(row)
            continue

        try:
            resp = client.place_order(req, auto_enable_analyzer=auto_enable_analyzer)
        except Exception as exc:  # noqa: BLE001
            # One rejected contract must not discard earlier submissions or abort
            # the rest of the batch (and the watch cycle).
            row["execution_status"] = "ORDER_ERROR"
            row["orderid"] = None
            row["error"] = f"{type(exc).__name__}: {exc}"
            results.append(row)
            continue
        existing_sym.add(sym_key)
        if strat_norm:
            existing_strat.add(strat_key)
        row["execution_status"] = "SUBMITTED_ANALYZER"
        row["orderid"] = resp.get("orderid") or (resp.get("data") or {}).get("orderid")
        row["response"] = resp
        results.append(row)
    return results
