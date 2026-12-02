"""Tests for the Fyers v3 quote feed (offline: transport is injected)."""

import json
from datetime import datetime, timezone

import pytest

from tvlab.data.base import DataError
from tvlab.data.fyers import (
    FyersAPIError,
    FyersCredentials,
    FyersQuoteFeed,
    FyersSessionError,
    TokenStore,
    load_quote_feed,
    quote_rows,
    to_fyers_symbol,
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
    return FyersCredentials(app_id="APP1-100", secret_id="sec", pin="1234")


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


def test_refresh_saves_only_access_token(tmp_path):
    store = TokenStore(path=tmp_path / "tokens.json")
    store.save("old-access", "refresh-1")

    def request_fn(url, method, body, auth_header):
        assert url.endswith("/validate-refresh-token")
        assert body["pin"] == "1234"
        assert body["refresh_token"] == "refresh-1"
        return {"s": "ok", "access_token": "new-access"}

    feed = FyersQuoteFeed(_creds(), tokens=store, request_fn=request_fn)
    assert feed.refresh() is True
    reloaded = TokenStore(path=store.path)
    reloaded.load()
    assert reloaded.access_token == "new-access"
    assert reloaded.refresh_token == "refresh-1"


def test_refresh_without_pin_is_a_no_op(tmp_path):
    store = TokenStore(path=tmp_path / "tokens.json")
    store.save("a", "r")
    feed = FyersQuoteFeed(FyersCredentials("APP1-100", "sec"), tokens=store,
                          request_fn=lambda *a: {})
    assert feed.refresh() is False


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


def test_ensure_session_renews_an_expired_access_token(tmp_path):
    """No browser, no login script: PIN + refresh token mint a new access token."""
    store = TokenStore(path=tmp_path / "tokens.json")
    store.save("old-access", "refresh-1")
    store.updated_at = "2026-11-30T05:00:00+00:00"
    seen = []

    def request_fn(url, method, body, auth_header):
        seen.append(url)
        return {"s": "ok", "access_token": "new-access"}

    feed = FyersQuoteFeed(_creds(), tokens=store, request_fn=request_fn)
    now = datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc)   # expired long ago
    assert feed.ensure_session(now=now) is True
    assert seen == ["https://api-t1.fyers.in/api/v3/validate-refresh-token"]
    assert feed.tokens.access_token == "new-access"
    assert feed.tokens.refresh_token == "refresh-1"


def test_ensure_session_skips_a_live_token(tmp_path):
    store = TokenStore(path=tmp_path / "tokens.json")
    store.save("fresh-access", "refresh-1")   # updated_at is "now"

    def request_fn(*args):
        raise AssertionError("a live token must not trigger a refresh")

    feed = FyersQuoteFeed(_creds(), tokens=store, request_fn=request_fn)
    assert feed.ensure_session() is True
    assert feed.tokens.access_token == "fresh-access"


def test_rejected_session_refreshes_and_retries_once(tmp_path):
    responses = [
        {"s": "error", "code": -16, "message": "token expired"},   # quotes -> dead
        {"s": "ok", "access_token": "NEW"},                       # validate-refresh-token
        _ok(_entry("NSE:SBIN-EQ")),                                 # retried quotes
    ]
    feed, calls = _feed(tmp_path, responses)
    feed.tokens.refresh_token = "R1"
    quote = feed.quote("SBIN")
    assert quote.ltp == 105.0
    assert [c["url"].split("?")[0] for c in calls] == [
        "https://api-t1.fyers.in/data/quotes",
        "https://api-t1.fyers.in/api/v3/validate-refresh-token",
        "https://api-t1.fyers.in/data/quotes",
    ]
    assert calls[1]["body"]["pin"] == "1234"
    assert calls[2]["auth"] == "APP1-100:NEW"
    saved = TokenStore(path=feed.tokens.path)
    saved.load()
    assert saved.access_token == "NEW"
    assert saved.refresh_token == "R1"


def test_retry_happens_at_most_once(tmp_path):
    """A second rejection after the refresh must fail, not loop on the auth endpoint."""
    dead = {"s": "error", "code": -17, "message": "invalid token"}
    responses = [dead, {"s": "ok", "access_token": "NEW"}, dead]
    feed, calls = _feed(tmp_path, responses)
    feed.tokens.refresh_token = "R1"
    with pytest.raises(FyersAPIError, match="invalid token"):
        feed.quote("SBIN")
    assert len(calls) == 3   # quotes, refresh, quotes - no further retry


def test_session_error_is_refreshed_after_http_401(tmp_path):
    """The transport raises FyersSessionError for HTTP 401; quotes() renews and retries."""

    def request_fn(url, method, body, auth_header):
        if url.endswith("validate-refresh-token"):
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
    feed.tokens.refresh_token = "R1"
    with pytest.raises(FyersAPIError, match="token expired"):
        feed.quote("SBIN")
    assert len(calls) == 1


def test_refresh_failure_reraises_the_session_error(tmp_path):
    """A dead refresh token must surface the original message, not a vague one."""
    def request_fn(url, method, body, auth_header):
        if url.endswith("validate-refresh-token"):
            return {"s": "error", "code": -15, "message": "refresh token expired"}
        return {"s": "error", "code": -16, "message": "token expired"}

    feed = FyersQuoteFeed(_creds(), token_path=tmp_path / "t.json", request_fn=request_fn)
    feed.tokens.access_token = "OLD"
    feed.tokens.refresh_token = "R1"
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
