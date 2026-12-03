"""Mint a Fyers v3 session, or prove the one on disk works.

Fyers access tokens expire every day at 06:30 IST. SEBI's retail-algo rules
disabled the refresh-token API, so ``--totp`` is the unattended login: client id +
PIN + authenticator secret, no browser (the live scan does the same by itself).

Setup, once (TOTP enabled on the account at myaccount.fyers.in):

    mkdir -p data/cache
    printf 'FYERS_APP_ID=<APPID>-100\nFYERS_SECRET_ID=<secret>\nFYERS_FY_ID=<client id>\nFYERS_PIN=<pin>\nFYERS_TOTP_SECRET=<base32 secret>\n' > data/cache/creds.env

Run:

    python scripts/fyers_login.py --totp     # mint today's token, no browser
    python scripts/fyers_login.py            # browser flow: prints the URL, asks for the code
    python scripts/fyers_login.py --check    # confirm the session works, print 1 quote

Before the secret is written, only the app id is needed for the clicking step:

    python scripts/fyers_login.py --url --app-id <APPID>

The auth code is in the ``auth_code=`` parameter of the URL you land on after
logging in. It is single-use and short-lived; it is not the secret, but it is
still only read from stdin or ``--code``, never written to disk.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import urllib.parse

from tvlab.data.fyers import (
    DEFAULT_TOKEN_PATH,
    FyersAPIError,
    FyersCredentials,
    FyersQuoteFeed,
    load_quote_feed,
    login_url,
    to_fyers_symbol,
)


def _extract_auth_code(raw: str) -> str:
    """The ``auth_code=`` value, whether the user pastes the code or the whole URL."""
    text = raw.strip().strip('"').strip("'")
    if "auth_code=" not in text:
        return text
    query = urllib.parse.urlparse(text).query or text
    values = urllib.parse.parse_qs(query).get("auth_code") or [""]
    return values[0].strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--creds-file", type=pathlib.Path,
                    default=pathlib.Path("data/cache/creds.env"),
                    help="KEY=VALUE file with FYERS_APP_ID / FYERS_SECRET_ID / "
                         "FYERS_FY_ID / FYERS_PIN / FYERS_TOTP_SECRET")
    ap.add_argument("--token-path", type=pathlib.Path, default=pathlib.Path(DEFAULT_TOKEN_PATH))
    ap.add_argument("--totp", action="store_true",
                    help="log in with the TOTP secret + PIN, no browser")
    ap.add_argument("--code", help="auth code from the redirect URL (else read from stdin)")
    ap.add_argument("--url", action="store_true", help="only print the login URL")
    ap.add_argument("--app-id",
                    help="app id for --url when creds.env is not written yet "
                         "(the -100 app-type suffix is added if missing)")
    ap.add_argument("--check", action="store_true", help="fetch one quote to prove the session")
    ap.add_argument("--symbol", default="NSE:NIFTY50-INDEX")
    args = ap.parse_args()

    creds = FyersCredentials.from_env()
    if creds is None:
        creds = FyersCredentials.from_file(args.creds_file)

    if args.url:
        # Only the app id is needed to build the URL, so this works before the
        # secret and PIN are written; --app-id covers a shell with no creds.env.
        app_id = args.app_id or (creds.app_id if creds else "")
        if not app_id:
            sys.exit("no app id: pass --app-id, or set FYERS_APP_ID")
        print(login_url(app_id))
        return

    if creds is None:
        sys.exit(
            f"no Fyers credentials: set FYERS_APP_ID/FYERS_SECRET_ID, or write them to "
            f"{args.creds_file} as KEY=VALUE lines"
        )
    feed = FyersQuoteFeed(creds, token_path=args.token_path)

    if args.totp:
        if not feed.login_totp():
            sys.exit("--totp failed: write FYERS_FY_ID / FYERS_PIN / FYERS_TOTP_SECRET to "
                     f"{args.creds_file} and enable TOTP on the account")
        print(f"access token minted with TOTP -> {args.token_path}")
    elif not args.check:
        print("open this URL, log in, and copy the auth_code= value from the URL you land on:\n")
        print(f"  {feed.login_url()}\n")
        code = _extract_auth_code(args.code or input("auth_code (or the whole URL it landed on): "))
        if not code:
            sys.exit("no auth code given")
        feed.exchange_auth_code(code)
        print(f"tokens saved -> {args.token_path}")

    quote = feed.quote(args.symbol)
    if quote is None:
        sys.exit(f"session works but {to_fyers_symbol(args.symbol)} returned no quote")
    print(f"check: {quote.symbol} ltp={quote.ltp} chg={quote.change_pct:+.2f}% "
          f"turnover=Rs{quote.turnover_cr:.1f}cr ts={quote.ts}")


if __name__ == "__main__":
    try:
        main()
    except FyersAPIError as exc:
        sys.exit(f"Fyers error: {exc}")
