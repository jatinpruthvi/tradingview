"""Zero-dependency Fyers v3 market-data adapter (read-only quotes).

Why Fyers rather than Dhan: the account exists, market data is included with the
account (no extra data subscription), and the quote payload carries everything the
gap-carry rule needs in one call - ``chp`` (day % change), ``high_price`` /
``low_price`` (for the close-in-range test), ``atp`` and ``volume`` (for rupees
traded) and ``prev_close_price``.

Payload shape (Fyers v3, ``GET /data/quotes``, up to 50 symbols per request on the
Standard plan)::

    {"s": "ok", "code": 200,
     "d": [{"n": "NSE:SBIN-EQ", "s": "ok",
            "v": {"ch": 1.7, "chp": 0.4, "lp": 426.9, "ask": 426.9, "bid": 426.85,
                  "open_price": 430.5, "high_price": 433.65, "low_price": 423.6,
                  "prev_close_price": 425.2, "atp": 428.07, "volume": 38977242,
                  "fyToken": "10100000003045", "tt": "1622160000"}}]}

Each symbol reports its own ``s``: ``ok`` or ``error``. A missing or dead session
returns error codes -8 / -15 / -16 / -17 (or HTTP 401), which mean "log in again",
not "retry". Access tokens expire daily at 06:30 IST and Fyers disabled the
refresh-token API for SEBI's retail-algo rules, so TOTP (authenticator) 2FA is the
only unattended login: with ``FYERS_FY_ID``, ``FYERS_PIN`` and
``FYERS_TOTP_SECRET`` set, :class:`FyersQuoteFeed` mints today's token by itself
and the morning scan needs no browser.

Credentials come from the environment (``FYERS_APP_ID`` = the full ``APPID-100``
string, ``FYERS_SECRET_ID``, ``FYERS_PIN``) or from a ``KEY=VALUE`` file such as
``paper_state/creds.env``. Nothing in this module writes a secret anywhere except
the token JSON, whose default path is inside the gitignored ``data/cache/``.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from .base import DataError

log = logging.getLogger(__name__)

AUTH_BASE = "https://api-t1.fyers.in/api/v3"
DATA_BASE = "https://api-t1.fyers.in/data"

#: The login service Fyers support names for TOTP; not part of the public v3 docs.
VAGATOR_BASE = "https://api-t2.fyers.in/vagator/v2"
REDIRECT_URI = "https://trade.fyers.in/api-login/redirect-uri/index.html"

#: Standard plan cap; requests must be chunked to this size.
QUOTES_PER_REQUEST = 50

#: Standard plan cap on requests themselves, shared by every call. The window
#: carries a couple of seconds of slack: the limit races at the minute boundary.
REQUESTS_PER_MINUTE = 50
RATE_WINDOW_SEC = 62.0

#: A token file is a session, not a cache: deleting it just forces a re-login.
DEFAULT_TOKEN_PATH = "data/cache/fyers_tokens.json"

#: Exchange time, the zone the daily 06:30 token cutoff is written in.
IST = timezone(timedelta(hours=5, minutes=30))

#: Envelope codes that mean "this session is dead" rather than "bad request".
SESSION_ERROR_CODES = frozenset({-8, -15, -16, -17})


class FyersAPIError(DataError):
    """Raised when a Fyers endpoint rejects the session, the request or the symbol."""


class FyersRateLimitError(FyersAPIError):
    """The plan's request cap was hit (HTTP 429); a scan waits and retries once."""


class FyersSessionError(FyersAPIError):
    """The access token is dead (HTTP 401/403 or code -8/-15/-16/-17).

    Separated from the general error so the feed can mint a new access token with
    TOTP + PIN and retry once, instead of failing the whole scan.
    """


@dataclass(frozen=True)
class FyersCredentials:
    """App credentials for the Fyers v3 API."""

    app_id: str          # full "APPID-100" string, app type included
    secret_id: str
    pin: str = ""        # trading PIN, needed by the TOTP login
    fy_id: str = ""      # Fyers client id, e.g. "FAK45949" (not the app id)
    totp_secret: str = "" # authenticator secret, base32, for the TOTP login

    @property
    def app_id_hash(self) -> str:
        """SHA-256 hex of ``app_id:secret_id`` - Fyers wants hex, not base64."""
        return hashlib.sha256(f"{self.app_id}:{self.secret_id}".encode()).hexdigest()

    @classmethod
    def from_env(
        cls,
        app_id_env: str = "FYERS_APP_ID",
        secret_env: str = "FYERS_SECRET_ID",
        pin_env: str = "FYERS_PIN",
        fy_id_env: str = "FYERS_FY_ID",
        totp_env: str = "FYERS_TOTP_SECRET",
    ) -> Optional["FyersCredentials"]:
        app_id = os.getenv(app_id_env, "").strip()
        secret = os.getenv(secret_env, "").strip()
        if not app_id or not secret:
            return None
        return cls(
            app_id=app_id,
            secret_id=secret,
            pin=os.getenv(pin_env, "").strip(),
            fy_id=os.getenv(fy_id_env, "").strip(),
            totp_secret=os.getenv(totp_env, "").strip(),
        )

    @classmethod
    def from_file(cls, path: str | Path, *, override: bool = False) -> Optional["FyersCredentials"]:
        """Read ``KEY=VALUE`` lines from ``creds.env`` and load them into ``os.environ``.

        ``override=False`` (the default) never replaces a variable the caller
        already exported, so a one-off shell export wins over a stale file.
        """
        p = Path(path)
        if not p.exists():
            return None
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if override or key.strip() not in os.environ:
                os.environ[key.strip()] = value.strip().strip('"').strip("'")
        return cls.from_env()


@dataclass
class TokenStore:
    """Access/refresh tokens persisted as JSON (one file per account)."""

    path: str | Path = DEFAULT_TOKEN_PATH
    access_token: str = ""
    refresh_token: str = ""
    updated_at: Optional[str] = None

    def load(self) -> None:
        p = Path(self.path)
        if not p.exists():
            return
        try:
            raw = json.loads(p.read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("unreadable Fyers token file %s: %s", p, exc)
            return
        self.access_token = str(raw.get("access_token") or "")
        self.refresh_token = str(raw.get("refresh_token") or "")
        self.updated_at = raw.get("updated_at")

    def save(self, access_token: str, refresh_token: str = "") -> None:
        self.access_token = access_token
        # A refresh returns only an access token; keep the existing refresh token.
        if refresh_token:
            self.refresh_token = refresh_token
        self.updated_at = datetime.now(timezone.utc).isoformat()
        p = Path(self.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {
                    "access_token": self.access_token,
                    "refresh_token": self.refresh_token,
                    "updated_at": self.updated_at,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def access_token_expiry(self) -> Optional[datetime]:
        """When the stored access token dies: the next 06:30 IST after it was minted.

        Fyers issues access tokens that are valid until 06:30 IST the following
        morning. ``None`` when the mint time is unknown (an older token file).
        """
        raw = (self.updated_at or "").strip()
        if not raw:
            return None
        try:
            minted = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        if minted.tzinfo is None:
            minted = minted.replace(tzinfo=timezone.utc)
        local = minted.astimezone(IST)
        expiry = local.replace(hour=6, minute=30, second=0, microsecond=0)
        if local >= expiry:
            expiry += timedelta(days=1)
        return expiry

    def access_token_expired(self, now: Optional[datetime] = None) -> bool:
        """True once the 06:30 IST cutoff has passed. Unknown mint time -> ``False``."""
        expiry = self.access_token_expiry()
        if expiry is None:
            return False   # let the API judge; the session-error retry covers it
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        return current.astimezone(IST) >= expiry


@dataclass(frozen=True)
class Quote:
    """One symbol's snapshot, in the units the scanner's rules are written in."""

    symbol: str          # Fyers form, e.g. "NSE:SBIN-EQ"
    ltp: float
    prev_close: float
    change_pct: float
    open_price: float
    high: float
    low: float
    atp: float
    volume: float
    bid: float = 0.0
    ask: float = 0.0
    ts: Optional[datetime] = None

    @property
    def short_name(self) -> str:
        """``NSE:SBIN-EQ`` -> ``SBIN``, so the live list reads like a bhavcopy one."""
        name = self.symbol.split(":", 1)[-1]
        return name[:-3] if name.endswith("-EQ") else name

    @property
    def close_pos(self) -> Optional[float]:
        """Position of the last price inside the day's range, in percent.

        Same definition as the bhavcopy scanner uses on ``CLOSE_PRICE``: 100 means
        the stock is printing at the day's high. ``None`` when the day has no range
        yet (first ticks), which the rule treats as "cannot qualify" rather than 0.
        """
        rng = self.high - self.low
        if rng <= 0 or not self.low or not self.high:
            return None
        return (self.ltp - self.low) / rng * 100.0

    @property
    def turnover_cr(self) -> float:
        """Rupees traded in crore, from the average traded price when available.

        ``ltp * volume`` would overstate a +15% day (the last price is the highest
        of the day); ``atp * volume`` is the actual traded value.
        """
        price = self.atp if self.atp > 0 else self.ltp
        return price * self.volume / 1e7


def login_url(app_id: str, state: str = "tvlab") -> str:
    """The URL to open in a browser: log in, then copy ``auth_code=`` from where it lands.

    Only the app id is needed, so this works before the secret or the PIN is set:
    the URL is the one clicking step of the whole login.
    """
    app = str(app_id).strip()
    if app and "-" not in app:
        app = f"{app}-100"   # app type (100 = web) is part of the v3 client id
    return AUTH_BASE + "/generate-authcode?" + urllib.parse.urlencode(
        {
            "client_id": app,
            "redirect_uri": REDIRECT_URI,
            "response_type": "code",
            "state": state,
        }
    )


def to_fyers_symbol(symbol: str, exchange: str = "NSE", series: str = "EQ") -> str:
    """``SBIN`` / ``SBIN.NS`` / ``NSE:SBIN-EQ`` -> ``NSE:SBIN-EQ``."""
    s = str(symbol).strip().upper()
    if ":" in s:
        return s
    if s.endswith(".NS"):
        s = s[:-3]
    return f"{exchange}:{s}-{series}"


def _num(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _is_session_code(code: Any) -> bool:
    """True when a Fyers envelope ``code`` means "this session is dead"."""
    try:
        return int(code) in SESSION_ERROR_CODES
    except (TypeError, ValueError):
        return False


def _access_token(resp: Any) -> Optional[str]:
    """``access_token`` from a successful Fyers auth envelope, else ``None``."""
    if isinstance(resp, Mapping) and resp.get("s") == "ok" and resp.get("access_token"):
        return str(resp["access_token"])
    return None


def _b64(value: Any) -> str:
    """Base64 of an identifier, the form the vagator login steps expect."""
    return base64.b64encode(str(value).encode()).decode()


def totp_code(secret: str, at: Optional[datetime] = None) -> str:
    """RFC 6238 6-digit code from a base32 authenticator secret (stdlib only)."""
    raw = "".join(secret.split()).upper().replace("=", "")
    counter = int((at or datetime.now(timezone.utc)).timestamp()) // 30
    digest = hmac.new(
        base64.b32decode(raw + "=" * (-len(raw) % 8)),
        counter.to_bytes(8, "big"),
        hashlib.sha1,
    ).digest()
    offset = digest[-1] & 0x0F
    number = int.from_bytes(digest[offset:offset + 4], "big") & 0x7FFFFFFF
    return f"{number % 1_000_000:06d}"


def _quote_from_entry(entry: Mapping[str, Any]) -> Optional[Quote]:
    values = entry.get("v")
    if not isinstance(values, Mapping):
        return None
    ts: Optional[datetime] = None
    tt = values.get("tt")
    if tt not in (None, ""):
        try:
            ts = datetime.fromtimestamp(float(tt), timezone.utc)
        except (TypeError, ValueError, OverflowError, OSError):
            ts = None
    return Quote(
        symbol=str(entry.get("n") or values.get("symbol") or ""),
        ltp=_num(values.get("lp")),
        prev_close=_num(values.get("prev_close_price")),
        change_pct=_num(values.get("chp")),
        open_price=_num(values.get("open_price")),
        high=_num(values.get("high_price")),
        low=_num(values.get("low_price")),
        atp=_num(values.get("atp")),
        volume=_num(values.get("volume")),
        bid=_num(values.get("bid")),
        ask=_num(values.get("ask")),
        ts=ts,
    )


class FyersQuoteFeed:
    """Read-only quote access. Never places an order."""

    def __init__(
        self,
        credentials: Optional[FyersCredentials] = None,
        *,
        tokens: Optional[TokenStore] = None,
        token_path: str | Path = DEFAULT_TOKEN_PATH,
        timeout: float = 15.0,
        min_interval_sec: float = 0.15,
        auto_refresh: bool = True,
        request_fn: Optional[Any] = None,
    ) -> None:
        self.credentials = credentials
        self.tokens = tokens or TokenStore(path=token_path)
        if tokens is None:
            self.tokens.load()
        self.timeout = timeout
        self.min_interval_sec = float(min_interval_sec)
        #: Mint today's access token from TOTP + PIN when it is dead, so the
        #: morning scan does not need scripts/fyers_login.py (nor a browser).
        self.auto_refresh = bool(auto_refresh)
        self._request_fn = request_fn
        self._last_request_at = 0.0
        self._sent: List[float] = []   # monotonic times of the last minute's requests

    @property
    def configured(self) -> bool:
        return self.credentials is not None and bool(self.tokens.access_token)

    # -- transport ---------------------------------------------------------
    def _auth_header(self) -> str:
        if self.credentials is None or not self.tokens.access_token:
            raise FyersAPIError(
                "No Fyers session. Set FYERS_APP_ID/FYERS_SECRET_ID/FYERS_FY_ID/"
                "FYERS_PIN/FYERS_TOTP_SECRET (or run `python scripts/fyers_login.py` "
                f"once; tokens go to {self.tokens.path})."
            )
        return f"{self.credentials.app_id}:{self.tokens.access_token}"

    def _call(self, url: str, method: str = "GET", body: Optional[Mapping[str, Any]] = None,
              auth_header: Optional[str] = None) -> Any:
        if self._request_fn is not None:
            return self._request_fn(url, method, dict(body or {}), auth_header)
        data = None
        headers = {"Accept": "application/json", "User-Agent": "Mozilla/5.0"}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if auth_header:
            headers["Authorization"] = auth_header
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            msg = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code in (401, 403):
                raise FyersSessionError(
                    f"Fyers session rejected (HTTP {exc.code}): {msg}. Access tokens expire "
                    "daily at 06:30 IST; the feed mints one automatically when "
                    "FYERS_FY_ID, FYERS_PIN and FYERS_TOTP_SECRET are set, otherwise "
                    "re-run scripts/fyers_login.py."
                ) from exc
            if exc.code == 429:
                raise FyersRateLimitError(f"Fyers rate limit (HTTP 429): {msg}") from exc
            raise FyersAPIError(f"Fyers HTTP {exc.code}: {msg}") from exc
        except urllib.error.URLError as exc:
            raise FyersAPIError(f"Fyers URL error: {exc.reason}") from exc

    # -- session -----------------------------------------------------------
    def login_url(self, state: str = "tvlab") -> str:
        if self.credentials is None:
            raise FyersAPIError("FYERS_APP_ID is required to build the login URL.")
        return login_url(self.credentials.app_id, state=state)

    def exchange_auth_code(self, auth_code: str) -> None:
        """Auth code (one-time, from the redirect URL) -> access + refresh token."""
        if self.credentials is None:
            raise FyersAPIError("FYERS_APP_ID / FYERS_SECRET_ID are required to log in.")
        resp = self._call(
            f"{AUTH_BASE}/validate-authcode",
            "POST",
            body={
                "grant_type": "authorization_code",
                "appIdHash": self.credentials.app_id_hash,
                "code": auth_code.strip(),
            },
        )
        token = _access_token(resp)
        if token is None:
            raise FyersAPIError(f"Auth-code exchange failed: {resp}")
        self.tokens.save(token, str(resp.get("refresh_token") or ""))

    def ensure_session(self, now: Optional[datetime] = None) -> bool:
        """Renew the access token when it is missing or past its 06:30 IST expiry.

        With ``FYERS_FY_ID`` + ``FYERS_PIN`` + ``FYERS_TOTP_SECRET`` this is the
        whole morning login: no browser round trip, no separate login script.
        Returns True when a token is stored afterwards; a failed login is logged
        and the stored token is tried anyway, because the API decides whether it
        still works.
        """
        live = self.tokens.access_token and not (
            self.auto_refresh and self.tokens.access_token_expired(now)
        )
        if live:
            return True
        if self._renew():
            log.info("Fyers access token renewed (the old one was dead or expiring)")
        return bool(self.tokens.access_token)

    def _renew(self) -> bool:
        """Mint a new access token; a failed attempt is logged, not raised."""
        if not self.auto_refresh:
            return False
        try:
            return self.login_totp()
        except FyersAPIError as exc:
            log.warning("Fyers TOTP login failed: %s", exc)
            return False

    def login_totp(self) -> bool:
        """Mint an access token with TOTP + PIN: the daily login, without a browser.

        SEBI's retail-algo rules took the refresh-token API away (Fyers answers
        code -16 "Refresh token API is currently disabled"), so TOTP (authenticator)
        2FA is the only unattended login. Needs the client id, the trading PIN and
        the authenticator secret, plus TOTP enabled on the account. The vagator
        steps are the ones Fyers support points to, not part of the public v3 docs.
        ``False`` when unconfigured or when the token endpoint refuses.
        """
        creds = self.credentials
        if creds is None or not (creds.fy_id and creds.pin and creds.totp_secret):
            return False
        key = self._request_key("send_login_otp_v2", {"fy_id": _b64(creds.fy_id), "app_id": "2"})
        key = self._request_key(
            "verify_otp", {"request_key": key, "otp": totp_code(creds.totp_secret)}
        )
        pin_resp = self._call(
            f"{VAGATOR_BASE}/verify_pin_v2",
            "POST",
            body={"request_key": key, "identity_type": "pin", "identifier": _b64(creds.pin)},
        )
        data = pin_resp.get("data") if isinstance(pin_resp, Mapping) else None
        bearer = str((data or {}).get("access_token") or "")
        if not bearer:
            raise FyersAPIError(f"Fyers verify_pin_v2 refused: {pin_resp}")
        resp = self._call(
            f"{AUTH_BASE}/token",
            "POST",
            body={
                "fyers_id": creds.fy_id,
                "app_id": creds.app_id.rsplit("-", 1)[0],   # the -100 app type is not part of it
                "redirect_uri": REDIRECT_URI,
                "appType": "100",
                "code_challenge": "",
                "state": "tvlab",
                "scope": "",
                "nonce": "",
                "response_type": "code",
                "create_cookie": True,
            },
            auth_header=f"Bearer {bearer}",
        )
        token = _access_token(resp)
        if token is None:
            log.warning("Fyers TOTP login returned %s", resp)
            return False
        self.tokens.save(token)
        return True

    def _request_key(self, path: str, body: Mapping[str, Any]) -> str:
        """One vagator step, returning its ``request_key`` (raises when refused)."""
        resp = self._call(f"{VAGATOR_BASE}/{path}", "POST", body=body)
        key = resp.get("request_key") if isinstance(resp, Mapping) else None
        if not key:
            raise FyersAPIError(f"Fyers {path} refused: {resp}")
        return str(key)

    # -- market data -------------------------------------------------------
    def quotes(self, symbols: Iterable[str]) -> Dict[str, Quote]:
        """Quotes for any number of symbols, chunked to the plan's 50 per request.

        Symbols that come back with ``s != "ok"`` are skipped (a delisted or
        mis-spelled name must not sink a 2,000-name scan); a failed envelope raises.
        """
        wanted = [to_fyers_symbol(s) for s in symbols]
        out: Dict[str, Quote] = {}
        self.ensure_session()
        retried = False   # one renewal per call, never a renewal loop
        for start in range(0, len(wanted), QUOTES_PER_REQUEST):
            chunk = wanted[start:start + QUOTES_PER_REQUEST]
            try:
                payload = self._fetch_chunk(chunk)
            except FyersSessionError:
                # The token died since the scan began: renew once and retry this
                # chunk; every later chunk then carries the new token.
                if retried or not self._renew():
                    raise
                retried = True
                payload = self._fetch_chunk(chunk)
            for entry in payload.get("d") or []:
                if not isinstance(entry, Mapping) or str(entry.get("s", "")).lower() != "ok":
                    continue
                quote = _quote_from_entry(entry)
                if quote is not None and quote.symbol:
                    out[quote.symbol] = quote
        return out

    def _fetch_chunk(self, chunk: List[str]) -> Mapping[str, Any]:
        """One quotes request for <=50 symbols; raises on a dead session or bad envelope."""
        # Keep "," and ":" literal (Fyers documents "NSE:SBIN-EQ,NSE:TCS-EQ") while
        # still escaping what a symbol may contain, e.g. "M&M" -> "M%26M".
        joined = urllib.parse.quote(",".join(chunk), safe=":,")
        url = f"{DATA_BASE}/quotes?symbols={joined}"
        self._pace()
        try:
            payload = self._call(url, auth_header=self._auth_header())
        except FyersRateLimitError:
            # A 2,000-name scan is 40+ requests: one 429 must not sink it.
            log.warning("Fyers rate limit hit; waiting %.0fs and retrying the chunk",
                        RATE_WINDOW_SEC)
            if self._request_fn is None:
                time.sleep(RATE_WINDOW_SEC)
            payload = self._call(url, auth_header=self._auth_header())
        if not isinstance(payload, Mapping):
            raise FyersAPIError(f"Unexpected Fyers quotes payload: {type(payload).__name__}")
        if str(payload.get("s", "")).lower() != "ok":
            message = payload.get("message") or payload.get("code") or payload
            error = FyersSessionError if _is_session_code(payload.get("code")) else FyersAPIError
            raise error(f"Fyers quotes failed: {message}")
        return payload

    def quote(self, symbol: str) -> Optional[Quote]:
        return self.quotes([symbol]).get(to_fyers_symbol(symbol))

    def _pace(self) -> None:
        """Hold to the plan's 50 requests a minute, and to ``min_interval_sec`` apart.

        A 2,000-name scan is 40+ requests, so the per-minute cap, not the per-call
        spacing, is what sets the scan's duration: ~1 minute 20 seconds.
        """
        if self._request_fn is not None:
            return
        now = time.monotonic()
        self._sent = [t for t in self._sent if now - t < RATE_WINDOW_SEC]
        if len(self._sent) >= REQUESTS_PER_MINUTE:
            time.sleep(RATE_WINDOW_SEC - (now - self._sent[0]))
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_request_at = time.monotonic()
        self._sent.append(self._last_request_at)


def load_quote_feed(
    *,
    creds_file: str | Path | None = None,
    token_path: str | Path = DEFAULT_TOKEN_PATH,
    timeout: float = 15.0,
    auto_refresh: bool = True,
    request_fn: Optional[Any] = None,
) -> FyersQuoteFeed:
    """Build a feed from the environment, optionally seeding it from ``creds.env``.

    ``creds_file`` defaults to ``$FYERS_CREDS_FILE`` and is optional: if it is
    absent the environment alone is used. A missing or unconfigured TOTP login
    surfaces as one actionable :class:`FyersAPIError` at the first call.
    """
    path = creds_file or os.getenv("FYERS_CREDS_FILE", "").strip() or None
    creds = FyersCredentials.from_env()
    if creds is None and path:
        creds = FyersCredentials.from_file(path)
    return FyersQuoteFeed(
        creds,
        token_path=token_path,
        timeout=timeout,
        auto_refresh=auto_refresh,
        request_fn=request_fn,
    )


def quote_rows(quotes: Mapping[str, Quote]) -> List[Dict[str, Any]]:
    """Quotes -> flat rows, for callers that would rather not hold dataclasses."""
    rows: List[Dict[str, Any]] = []
    for quote in quotes.values():
        rows.append(
            {
                "symbol": quote.short_name,
                "fyers_symbol": quote.symbol,
                "ltp": quote.ltp,
                "prev_close": quote.prev_close,
                "chg_pct": quote.change_pct,
                "high": quote.high,
                "low": quote.low,
                "close_pos": quote.close_pos,
                "turnover_cr": quote.turnover_cr,
                "atp": quote.atp,
                "volume": quote.volume,
                "ts": quote.ts.isoformat() if quote.ts else None,
            }
        )
    return rows
