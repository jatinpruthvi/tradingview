"""Tests for the Fyers v3 quote feed (offline: transport is injected)."""

import base64
import json
from datetime import datetime, timezone

import pytest

from tvlab.data.base import DataError
from tvlab.data.fyers import (
    FyersAPIError,
    FyersCredentials,
    FyersQuoteFeed,
    FyersRateLimitError,
    FyersSessionError,
    TokenStore,
    load_quote_feed,
    quote_rows,
    to_fyers_symbol,
    totp_code,
)


def _entry(symbol, lp=105.0, prev=100.0, chp=5.0, high=106.0, low=99.0, atp=102.0, volume=3_000_000):
    return {
        "n": symbol,
        "s": "ok",
        "v": {
            "lp": lp, "prev_close_price": prev, "chp": chp, "ch": lp - prev,
            "open_price": 100.5, "high_price": high, "low_price": low,
            "atp": atp, "volume": volume, "bid": 104.9, "ask": 105.1,
            "short_name": symbol, "exchange": "NSE", "tt": "1764691200",
        },
    }


def _ok(*entries):
    return {"s": "ok", "code": 200, "d": list(entries), "message": ""}


def _creds():
    return FyersCredentials(app_id="APP1-100", secret_id="sec", pin="1234",
                            fy_id="FAK45949", totp_secret="JBSWY3DPEHPK3PXP")


def _totp_flow(token="NEW"):
    """The four responses that mint ``token``: vagator steps, then the v3 token."""
    return [
        {"request_key": "K1"},
        {"request_key": "K2"},
        {"data": {"access_token": "BEARER"}},
        {"s": "ok", "access_token": token},
    ]


def _feed(tmp_path, responses, symbols_seen=None):
    calls = []

    def request_fn(url, method, body, auth_header):
        calls.append({"url": url, "method": method, "body": body, "auth": auth_header})
        if symbols_seen is not None:
            symbols_seen.append(url.split("symbols=")[1])
        return responses.pop(0) if isinstance(responses, list) else responses

    feed = FyersQuoteFeed(_creds(), token_path=tmp_path / "tokens.json", request_fn=request_fn)
    feed.tokens.access_token = "ACCESS"
    return feed, calls


def test_symbol_mapping():
    assert to_fyers_symbol("SBIN") == "NSE:SBIN-EQ"
    assert to_fyers_symbol("sbin.ns") == "NSE:SBIN-EQ"
    assert to_fyers_symbol("NSE:SBIN-EQ") == "NSE:SBIN-EQ"


def test_quote_fields_and_derived_metrics(tmp_path):
    feed, calls = _feed(tmp_path, _ok(_entry("NSE:SBIN-EQ")))
    quote = feed.quote("SBIN")
    assert quote.ltp == 105.0
    assert quote.change_pct == 5.0
    # (105 - 99) / (106 - 99) * 100
    assert round(quote.close_pos, 2) == 85.71
    # atp * volume / 1e7, not ltp * volume
    assert round(quote.turnover_cr, 1) == 30.6
    assert quote.short_name == "SBIN"
    assert quote.ts == datetime.fromtimestamp(1764691200, timezone.utc)
    assert calls[0]["auth"] == "APP1-100:ACCESS"


def test_requests_are_chunked_to_fifty(tmp_path):
    seen = []
    symbols = [f"SYM{i}" for i in range(120)]
    responses = [
        _ok(*[_entry(f"NSE:SYM{i}-EQ") for i in rng])
        for rng in (range(0, 50), range(50, 100), range(100, 120))
    ]
    feed, calls = _feed(tmp_path, responses, symbols_seen=seen)
    quotes = feed.quotes(symbols)
    assert len(calls) == 3
    assert [len(c.split(",")) for c in seen] == [50, 50, 20]
    assert len(quotes) == 120
    assert "NSE:SYM119-EQ" in quotes


def test_pacing_holds_to_fifty_requests_a_minute(tmp_path, monkeypatch):
    """Fyers Standard allows 50 requests a minute; the 51st must wait, not 429."""
    import tvlab.data.fyers as fyers_module

    feed = FyersQuoteFeed(_creds(), token_path=tmp_path / "t.json")
    clock, slept = [1000.0], []

    def fake_sleep(seconds):
        slept.append(round(seconds, 1))
        clock[0] += seconds

    monkeypatch.setattr(fyers_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(fyers_module.time, "sleep", fake_sleep)
    feed.min_interval_sec = 0.0
    for _ in range(51):
        feed._pace()
        clock[0] += 0.01   # each request takes a moment to send
    assert slept == [61.5]


def test_rate_limit_retries_the_chunk_once(tmp_path):
    """One 429 must not sink a 40-request scan: wait out the window and retry."""
    calls = []

    def request_fn(url, method, body, auth_header):
        calls.append(url)
        if len(calls) == 1:
            raise FyersRateLimitError("Fyers rate limit (HTTP 429)")
        return _ok(_entry("NSE:SBIN-EQ"))

    feed = FyersQuoteFeed(_creds(), token_path=tmp_path / "t.json", request_fn=request_fn)
    feed.tokens.access_token = "ACCESS"
    assert feed.quote("SBIN").ltp == 105.0
    assert len(calls) == 2


def test_symbols_param_keeps_colon_and_comma_literal(tmp_path):
    seen = []
    feed, calls = _feed(tmp_path, _ok(_entry("NSE:M&M-EQ")), symbols_seen=seen)
    feed.quotes(["M&M"])
    assert seen[-1] == "NSE:M%26M-EQ"
    assert ":" in seen[-1] and "%3A" not in seen[-1]


def test_failed_symbols_are_skipped_not_fatal(tmp_path):
    payload = _ok(
        _entry("NSE:GOOD-EQ"),
        {"n": "NSE:BAD-EQ", "s": "error", "errmsg": "invalid symbol"},
    )
    feed, _ = _feed(tmp_path, payload)
    quotes = feed.quotes(["GOOD", "BAD"])
    assert set(quotes) == {"NSE:GOOD-EQ"}


def test_envelope_failure_raises(tmp_path):
    feed, _ = _feed(tmp_path, {"s": "error", "code": -16, "message": "token expired"})
    with pytest.raises(FyersAPIError, match="token expired"):
        feed.quotes(["SBIN"])


def test_missing_session_is_actionable(tmp_path):
    feed = FyersQuoteFeed(_creds(), token_path=tmp_path / "tokens.json",
                          request_fn=lambda *a: {})
    assert feed.configured is False
    with pytest.raises(FyersAPIError, match="fyers_login"):
        feed.quotes(["SBIN"])


def test_error_is_a_data_error(tmp_path):
    """Downstream callers catch DataError, so the feed must not leak a bare RuntimeError."""
    assert issubclass(FyersAPIError, DataError)


def test_totp_code_matches_rfc_6238():
    # base32 of the RFC's ASCII key "12345678901234567890"
    secret = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"
    # the RFC's 8-digit vectors, cut to the 6 digits authenticator apps show
    for epoch, expected in ((59, "287082"), (1111111109, "081804"),
                            (20000000000, "353130")):
        assert totp_code(secret, at=datetime.fromtimestamp(epoch, timezone.utc)) == expected


def test_login_totp_mints_and_saves_a_token(tmp_path):
    """Client id + PIN + authenticator secret -> today's access token, no browser."""
    feed, calls = _feed(tmp_path, _totp_flow())
    assert feed.login_totp() is True
    assert [c["url"] for c in calls] == [
        "https://api-t2.fyers.in/vagator/v2/send_login_otp_v2",
        "https://api-t2.fyers.in/vagator/v2/verify_otp",
        "https://api-t2.fyers.in/vagator/v2/verify_pin_v2",
        "https://api-t1.fyers.in/api/v3/token",
    ]
    assert base64.b64decode(calls[0]["body"]["fy_id"]) == b"FAK45949"
    assert len(calls[1]["body"]["otp"]) == 6 and calls[1]["body"]["otp"].isdigit()
    assert base64.b64decode(calls[2]["body"]["identifier"]) == b"1234"
    assert calls[3]["auth"] == "Bearer BEARER"
    assert calls[3]["body"]["app_id"] == "APP1"      # the -100 app type is dropped
    assert calls[3]["body"]["fyers_id"] == "FAK45949"
    saved = TokenStore(path=feed.tokens.path)
    saved.load()
    assert saved.access_token == "NEW"


def test_totp_login_without_the_secret_is_a_no_op(tmp_path):
    feed, calls = _feed(tmp_path, _totp_flow())
    feed.credentials = FyersCredentials("APP1-100", "sec", pin="1234")
    assert feed.login_totp() is False
    assert calls == []


def test_access_token_expiry_is_next_0630_ist(tmp_path):
    store = TokenStore(path=tmp_path / "t.json")
    store.save("a", "r")
    store.updated_at = "2026-12-02T05:00:00+00:00"   # 10:30 IST on 02-Dec
    expiry = store.access_token_expiry()
    assert expiry == datetime(2026, 12, 3, 1, 0, tzinfo=timezone.utc)  # 06:30 IST 03-Dec
    assert store.access_token_expired(datetime(2026, 12, 3, 0, 30, tzinfo=timezone.utc)) is False
    assert store.access_token_expired(datetime(2026, 12, 3, 1, 0, tzinfo=timezone.utc)) is True


def test_unknown_mint_time_is_not_assumed_expired(tmp_path):
    store = TokenStore(path=tmp_path / "t.json")
    store.access_token = "a"
    assert store.access_token_expiry() is None
    assert store.access_token_expired() is False


def test_ensure_session_mints_a_token_with_totp(tmp_path):
    """No browser, no login script: TOTP + PIN mint today's access token."""
    store = TokenStore(path=tmp_path / "tokens.json")
    store.save("old-access", "refresh-1")
    store.updated_at = "2026-11-30T05:00:00+00:00"
    seen = []

    def request_fn(url, method, body, auth_header):
        seen.append(url)
        return _totp_flow()[len(seen) - 1]

    feed = FyersQuoteFeed(_creds(), tokens=store, request_fn=request_fn)
    now = datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc)   # expired long ago
    assert feed.ensure_session(now=now) is True
    assert len(seen) == 4 and seen[-1].endswith("/api/v3/token")
    assert feed.tokens.access_token == "NEW"


def test_ensure_session_skips_a_live_token(tmp_path):
    store = TokenStore(path=tmp_path / "tokens.json")
    store.save("fresh-access", "refresh-1")   # updated_at is "now"

    def request_fn(*args):
        raise AssertionError("a live token must not trigger a refresh")

    feed = FyersQuoteFeed(_creds(), tokens=store, request_fn=request_fn)
    assert feed.ensure_session() is True
    assert feed.tokens.access_token == "fresh-access"


def test_rejected_session_is_renewed_and_retried_once(tmp_path):
    responses = [{"s": "error", "code": -16, "message": "token expired"}]   # quotes -> dead
    responses += _totp_flow() + [_ok(_entry("NSE:SBIN-EQ"))]                    # login, retried quotes
    feed, calls = _feed(tmp_path, responses)
    quote = feed.quote("SBIN")
    assert quote.ltp == 105.0
    assert [c["url"].split("?")[0] for c in calls] == [
        "https://api-t1.fyers.in/data/quotes",
        "https://api-t2.fyers.in/vagator/v2/send_login_otp_v2",
        "https://api-t2.fyers.in/vagator/v2/verify_otp",
        "https://api-t2.fyers.in/vagator/v2/verify_pin_v2",
        "https://api-t1.fyers.in/api/v3/token",
        "https://api-t1.fyers.in/data/quotes",
    ]
    assert calls[5]["auth"] == "APP1-100:NEW"
    saved = TokenStore(path=feed.tokens.path)
    saved.load()
    assert saved.access_token == "NEW"


def test_retry_happens_at_most_once(tmp_path):
    """A second rejection after the TOTP login must fail, not loop on login."""
    dead = {"s": "error", "code": -17, "message": "invalid token"}
    feed, calls = _feed(tmp_path, [dead] + _totp_flow() + [dead])
    with pytest.raises(FyersAPIError, match="invalid token"):
        feed.quote("SBIN")
    assert len(calls) == 6   # quotes, 4 login steps, quotes - no further retry


def test_http_401_is_renewed_with_totp(tmp_path):
    """The transport raises FyersSessionError for HTTP 401; quotes() renews and retries."""
    steps = _totp_flow()[:3]

    def request_fn(url, method, body, auth_header):
        if "vagator" in url:
            return steps.pop(0)
        if url.endswith("/api/v3/token"):
            return {"s": "ok", "access_token": "NEW"}
        if auth_header == "APP1-100:NEW":
            return _ok(_entry("NSE:SBIN-EQ"))
        raise FyersSessionError("Fyers session rejected (HTTP 401): expired")

    feed = FyersQuoteFeed(_creds(), token_path=tmp_path / "t.json", request_fn=request_fn)
    feed.tokens.access_token = "OLD"
    feed.tokens.refresh_token = "R1"
    assert feed.quote("SBIN").ltp == 105.0


def test_no_auto_refresh_keeps_the_error(tmp_path):
    responses = [{"s": "error", "code": -16, "message": "token expired"}]
    feed, calls = _feed(tmp_path, responses)
    feed.auto_refresh = False
    with pytest.raises(FyersAPIError, match="token expired"):
        feed.quote("SBIN")
    assert len(calls) == 1


def test_failed_totp_login_reraises_the_session_error(tmp_path):
    """A refused login must surface the original message, not a vague one."""
    def request_fn(url, method, body, auth_header):
        if "vagator" in url:
            return {"status": "error", "message": "invalid totp"}
        return {"s": "error", "code": -16, "message": "token expired"}

    feed = FyersQuoteFeed(_creds(), token_path=tmp_path / "t.json", request_fn=request_fn)
    feed.tokens.access_token = "OLD"
    with pytest.raises(FyersAPIError, match="token expired"):
        feed.quote("SBIN")


def test_quote_rows_shape(tmp_path):
    feed, _ = _feed(tmp_path, _ok(_entry("NSE:SBIN-EQ")))
    rows = quote_rows(feed.quotes(["SBIN"]))
    assert rows[0]["symbol"] == "SBIN"
    assert rows[0]["chg_pct"] == 5.0
    json.dumps(rows)  # must stay serialisable for logging


def test_load_quote_feed_reads_creds_file(tmp_path, monkeypatch):
    for key in ("FYERS_APP_ID", "FYERS_SECRET_ID", "FYERS_PIN", "FYERS_CREDS_FILE"):
        monkeypatch.delenv(key, raising=False)
    creds_file = tmp_path / "creds.env"
    creds_file.write_text("FYERS_APP_ID=APP9-100\nFYERS_SECRET_ID=s3\nFYERS_PIN=9999\n")
    feed = load_quote_feed(creds_file=creds_file, token_path=tmp_path / "t.json")
    assert feed.credentials.app_id == "APP9-100"
    assert feed.credentials.pin == "9999"
    assert feed.configured is False


def test_live_scorer_applies_gap_carry_rule():
    """The live path must select exactly what the bhavcopy rule selects."""
    import importlib.util
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("gap_carry_scan",
                                                  root / "scripts" / "gap_carry_scan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rows = [
        # +16.0%, closed at the high, Rs100cr traded -> qualify
        {"symbol": "CARRY", "prev_close": 100.0, "ltp": 116.0, "chg_pct": 16.0,
         "high": 116.0, "low": 108.0, "close_pos": 100.0, "turnover_cr": 100.0},
        # +20.0% and pinned at the high -> band-locked, excluded
        {"symbol": "LOCKED", "prev_close": 100.0, "ltp": 120.0, "chg_pct": 20.0,
         "high": 120.0, "low": 112.0, "close_pos": 100.0, "turnover_cr": 500.0},
        # +16.0% but gave back to mid-range -> excluded
        {"symbol": "WEAK", "prev_close": 100.0, "ltp": 116.0, "chg_pct": 16.0,
         "high": 118.0, "low": 108.0, "close_pos": 60.0, "turnover_cr": 300.0},
        # +16.0%, closed strong, but only Rs5cr -> too thin
        {"symbol": "THIN", "prev_close": 100.0, "ltp": 116.0, "chg_pct": 16.0,
         "high": 116.0, "low": 108.0, "close_pos": 100.0, "turnover_cr": 5.0},
        # +9% -> not an event
        {"symbol": "MILD", "prev_close": 100.0, "ltp": 109.0, "chg_pct": 9.0,
         "high": 109.0, "low": 104.0, "close_pos": 100.0, "turnover_cr": 80.0},
    ]
    df = mod.score_quotes(rows)
    big = df[df["chg_pct"] >= mod.MIN_CHG]
    carry = big[(~big["locked"]) & (big["turnover_cr"] >= mod.MIN_TURN_CR)
                & (big["close_pos"].astype(float) >= mod.MIN_CLOSE_POS)]
    assert list(carry["SYMBOL"]) == ["CARRY"]
