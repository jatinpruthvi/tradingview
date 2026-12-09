"""Tests for the market-lab-adapted features: Spark, News RSS, Sector RS, and NSE filings."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from click.testing import CliRunner

from tvlab import cli as cli_mod
from tvlab.cli import cli
from tvlab.config import load_config
from tvlab.data import news as news_mod
from tvlab.data import nse as nse_mod
from tvlab.data.fundamentals import (
    FundamentalSnapshot,
    enrich_fundamentals_with_nse,
    fetch_fundamentals,
)
from tvlab.data.news import (
    clear_news_cache,
    fetch_stock_news,
    parse_news_rss,
    summarize_news_catalysts,
    tag_headline,
)
from tvlab.data.nse import Http, NseSource, YahooChartSource
from tvlab.screener.global_scan import _compute_btst_watch
from tvlab.screener.sector import (
    build_symbol_sector_context,
    classify_trading_sector,
    compute_sector_rs,
)

IST = ZoneInfo("Asia/Kolkata")


def _spark_payload(symbols):
    # Two bars in regular IST session (10:00 and 10:05 IST on 2026-12-07 -> 04:30 and 04:35 UTC)
    t1 = int(pd.Timestamp("2026-12-07 04:30", tz="UTC").timestamp())
    t2 = int(pd.Timestamp("2026-12-07 04:35", tz="UTC").timestamp())
    t_pre = int(pd.Timestamp("2026-12-07 03:30", tz="UTC").timestamp())  # 09:00 IST (outside session)
    results = []
    for idx, sym in enumerate(symbols):
        prev = 100.0 + idx
        ltp = prev * (1.03 if sym == "TCS.NS" else 1.01)
        results.append({
            "symbol": sym,
            "response": [{
                "meta": {
                    "regularMarketPrice": ltp,
                    "chartPreviousClose": prev,
                    "regularMarketTime": t2,
                },
                "timestamp": [t_pre, t1, t2],
                "indicators": {"quote": [{"close": [prev, ltp * 0.99, ltp]}]},
            }],
        })
    return {"spark": {"result": results}}


def _quote_payload(sym="SUNPHARMA"):
    return {
        "equityResponse": [{
            "secInfo": {
                "macro": "Healthcare",
                "sector": "Healthcare",
                "industryInfo": "Pharmaceuticals & Biotechnology",
                "basicIndustry": "Pharmaceuticals",
                "index": "NIFTY 50",
                "pdSymbolPe": "34.5",
                "pdSectorPe": "39.2",
            },
            "tradeInfo": {
                "totalMarketCap": 4_500_000_000_000.0,  # 450,000 Cr in INR
                "ffmc": 2_000_000_000_000.0,
                "deliveryToTradedQuantity": "52.4",
                "totalTradedVolume": 2_100_000,
                "lastPrice": 1905.0,
            },
            "priceInfo": {"yearHigh": 1960.0, "yearLow": 1200.0},
            "metaData": {
                "companyName": f"{sym} Industries Limited",
                "lastPrice": 1905.0,
                "pChange": 1.15,
            },
        }]
    }


def _filings_payload():
    # Sorted non-chronologically, includes both Standalone and Consolidated for same quarter
    quarters = [
        ("31-Dec-2025", "Standalone", "100000", "20000", "15000", "6.2"),
        ("31-Dec-2025", "Consolidated", "130000", "28000", "22000", "9.1"),
        ("31-Mar-2026", "Consolidated", "135000", "30000", "24000", "10.0"),
        ("30-Jun-2026", "Consolidated", "140000", "31000", "25000", "10.4"),
        ("30-Sep-2026", "Consolidated", "145000", "32000", "26000", "10.8"),
        ("31-Dec-2026", "Consolidated", "156000", "35000", "28600", "11.83"),
    ]
    return [
        {
            "gfrQuaterEnded": qe,
            "gfrConsolidated": kind,
            "gfrTotalIncome": inc,
            "gfrProBefTax": pbt,
            "gfrNetProLoss": prof,
            "gfrErnPerShare": eps,
        }
        for qe, kind, inc, pbt, prof, eps in quarters
    ]


def _ratios_payload():
    return {
        "resCmpData": [{
            "re_debt_eqt_rat": "0.18",
            "re_int_ser_cov": "18.5",
            "re_to_dt": "31-Dec-2026",
            "re_int_new": "4200",
            "re_depr_und_exp": "9800",
        }]
    }


def _rss_bytes(ref_now: datetime | None = None) -> bytes:
    base = (ref_now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    pub_p1 = format_datetime(base - timedelta(hours=2), usegmt=True)
    pub_p2 = format_datetime(base - timedelta(hours=3), usegmt=True)
    pub_res = format_datetime(base - timedelta(hours=12), usegmt=True)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <item>
    <title>Sun Pharma gets USFDA approval for new plant - Economic Times</title>
    <link>https://example.com/1</link>
    <pubDate>{pub_p1}</pubDate>
    <source>Economic Times</source>
  </item>
  <item>
    <title>Sun Pharma gets USFDA approval for new plant - Mint</title>
    <link>https://example.com/dup</link>
    <pubDate>{pub_p2}</pubDate>
    <source>Mint</source>
  </item>
  <item>
    <title>Sun Pharma Q3 profit rises 30% YoY - Moneycontrol</title>
    <link>https://example.com/2</link>
    <pubDate>{pub_res}</pubDate>
    <source>Moneycontrol</source>
  </item>
  <item>
    <title>Old headline outside cutoff - Reuters</title>
    <link>https://example.com/old</link>
    <pubDate>Wed, 01 Oct 2025 08:00:00 GMT</pubDate>
    <source>Reuters</source>
  </item>
</channel></rss>""".encode("utf-8")


# ------------------------------------------------------------------ Spark
def test_yahoo_spark_batches_chunks_and_filters_ist_session():
    calls = []

    def fetcher(url, timeout):
        calls.append(url)
        # Extract comma-separated symbols from query
        part = url.split("symbols=")[1].split("&")[0]
        syms = [s.replace("%5E", "^") for s in part.split(",")]
        return json.dumps(_spark_payload(syms)).encode()

    src = YahooChartSource(market="indian_equities", http=Http(fetcher=fetcher, delay=0))
    req_syms = [f"SYM{i}" for i in range(23)] + ["TCS", "NIFTY"]
    res = src.fetch_spark(req_syms, interval="1m", range_str="1d", chunk_size=20)

    assert len(calls) == 2  # 25 tickers split into batches of 20 and 5
    assert res["NIFTY"]["yahoo_symbol"] == "^NSEI"
    assert res["TCS"]["yahoo_symbol"] == "TCS.NS"
    assert res["TCS"]["pct_change"] == pytest.approx(3.0)
    # Pre-open 09:00 IST bar must be stripped by IST session filter, leaving 2 bars
    assert len(res["TCS"]["closes"]) == 2


# ---------------------------------------------------------- NSE Filings & Fallback
def test_nse_filings_and_fundamentals_fallback():
    def fetcher(url, timeout):
        if "getSymbolData" in url:
            return json.dumps(_quote_payload("SUNPHARMA")).encode()
        if "getIntegratedFilingData" in url:
            return json.dumps(_filings_payload()).encode()
        if "results-comparision" in url:
            return json.dumps(_ratios_payload()).encode()
        raise AssertionError(f"unexpected URL: {url}")

    nse = NseSource(http=Http(fetcher=fetcher, delay=0))
    q = nse.symbol_quote("SUNPHARMA")
    assert q["basic_industry"] == "Pharmaceuticals"
    assert q["pe"] == pytest.approx(34.5)
    assert q["delivery_pct"] == pytest.approx(52.4)

    quarters = nse.quarterly_filings("SUNPHARMA", limit=8)
    assert len(quarters) == 5
    # Consolidated preferred over Standalone for Dec-2025 (130,000 lakh -> 1,300 Cr)
    assert quarters[0]["kind"] == "Consolidated"
    assert quarters[0]["income_cr"] == pytest.approx(1300.0)
    assert quarters[-1]["profit_cr"] == pytest.approx(286.0)

    bs = nse.balance_sheet_ratios("SUNPHARMA")
    assert bs["debt_to_equity"] == pytest.approx(0.18)
    assert bs["interest_coverage"] == pytest.approx(18.5)

    # Test backfill on a partial TradingView snapshot
    partial = {
        "SUNPHARMA": FundamentalSnapshot(
            symbol="SUNPHARMA",
            sector="Health Technology",
            roe=0.18,
            missing=("debt_to_equity", "pe_ttm", "revenue_growth_yoy", "eps_growth_yoy"),
        )
    }
    enriched = enrich_fundamentals_with_nse(partial, ["SUNPHARMA"], nse_source=nse)
    s = enriched["SUNPHARMA"]
    assert s.pe_ttm == pytest.approx(34.5)
    assert s.debt_to_equity == pytest.approx(0.18)
    # Dec-2026 vs Dec-2025: 1560/1300 - 1 = +20%, 11.83/9.10 - 1 = +30%
    assert s.revenue_growth_yoy == pytest.approx(0.20)
    assert s.eps_growth_yoy == pytest.approx(0.30)
    assert s.extra["nse_delivery_pct"] == pytest.approx(52.4)
    assert "debt_to_equity" not in s.missing

    # Test tvscreener failure fallback path when nse_fallback=True
    class BrokenTv:
        class StockField:
            NAME = "name"
            SECTOR = "sector"

        def StockScreener(self):
            raise RuntimeError("tv blocked")

    fb = fetch_fundamentals(
        ["SUNPHARMA"],
        market="indian_equities",
        tvscreener_module=BrokenTv(),
        nse_fallback=True,
        nse_source=nse,
    )
    assert "SUNPHARMA" in fb
    assert fb["SUNPHARMA"].pe_ttm == pytest.approx(34.5)


# --------------------------------------------------------------- News RSS
def test_google_news_rss_parsing_tagging_and_cache():
    clear_news_cache()
    now_utc = datetime(2026, 12, 7, 9, 0, tzinfo=timezone.utc)
    assert tag_headline("Company gets USFDA nod") == "POLICY"
    assert tag_headline("Company posts strong Q3 profit") == "RESULTS"
    assert tag_headline("Board opens new plant") == "NEWS"

    parsed = parse_news_rss(_rss_bytes(now_utc), days=7, limit=10, now_utc=now_utc)
    assert len(parsed) == 2  # duplicate title + old headline removed
    assert parsed[0]["tag"] == "POLICY"
    assert parsed[1]["tag"] == "RESULTS"

    summary = summarize_news_catalysts(parsed)
    assert summary.results_count == 1
    assert summary.policy_count == 1
    assert summary.top_tag == "RESULTS"
    assert summary.alert is not None and "Q3 profit" in summary.alert

    calls = []

    def fetcher(url, timeout):
        calls.append(url)
        return _rss_bytes(now_utc)

    http = Http(fetcher=fetcher, delay=0)
    hl1 = fetch_stock_news("SUNPHARMA", company="Sun Pharma", days=7, http=http, now_utc=now_utc)
    hl2 = fetch_stock_news("SUNPHARMA", company="Sun Pharma", days=7, http=http, now_utc=now_utc)
    assert len(hl1) == 2 and hl1 == hl2
    assert len(calls) == 1  # served from 15-min TTL cache


# -------------------------------------------------------------- Sector RS
def test_sector_classification_and_rs():
    assert classify_trading_sector("SBIN") == "PSU Bank"
    assert classify_trading_sector("HAL") == "Defence"
    assert classify_trading_sector("BSE") == "Cap Markets"
    assert classify_trading_sector("HDFCBANK") == "Bank"
    assert classify_trading_sector("SUNPHARMA") == "Pharma"
    assert classify_trading_sector("UNKNOWN", tv_sector="Technology Services") == "IT"

    idx = pd.bdate_range("2026-08-01", periods=70, tz=IST)
    series_map = {
        "^NSEI": pd.Series([100.0 + i * 0.1 for i in range(70)], index=idx),
        "^CNXPHARMA": pd.Series([100.0 + i * 0.5 for i in range(70)], index=idx),  # strongly outperforming
        "^CNXIT": pd.Series([120.0 - i * 0.3 for i in range(70)], index=idx),      # lagging
    }

    class StubStore:
        def ohlcv(self, sym, tf, **kw):
            s = series_map[sym]
            return pd.DataFrame({"open": s, "high": s, "low": s, "close": s, "volume": 1000.0}, index=idx)

    rows = compute_sector_rs(
        StubStore(),
        sectors=[("Pharma", "NIFTY PHARMA"), ("IT", "NIFTY IT")],
    )
    assert rows[0]["sector"] == "Pharma"
    assert rows[0]["status"] == "LEADING"
    assert rows[0]["rs_vs_nifty_1w"] > 0
    assert rows[1]["sector"] == "IT"
    assert rows[1]["status"] == "LAGGING"

    ctx, _ = build_symbol_sector_context(["SUNPHARMA", "TCS"], StubStore())
    assert ctx["SUNPHARMA"]["sector"] == "Pharma"
    assert ctx["SUNPHARMA"]["sector_status"] == "LEADING"


# ------------------------------------------------------- BTST Spark + CLI
def test_btst_watch_spark_fast_path():
    def fetcher(url, timeout):
        return json.dumps({
            "spark": {"result": [
                {"symbol": "TCS.NS", "response": [{"meta": {"regularMarketPrice": 104.0, "chartPreviousClose": 100.0}, "timestamp": [], "indicators": {"quote": [{}]}}]},
                {"symbol": "INFY.NS", "response": [{"meta": {"regularMarketPrice": 100.2, "chartPreviousClose": 100.0}, "timestamp": [], "indicators": {"quote": [{}]}}]},
            ]}
        }).encode()

    class StubStore:
        def source(self, name):
            return YahooChartSource(http=Http(fetcher=fetcher, delay=0))

    rows = _compute_btst_watch(["NIFTY", "TCS", "INFY"], store=StubStore(), as_of_date=datetime(2026, 12, 7, tzinfo=IST).date())
    assert len(rows) == 1
    assert rows[0]["symbol"] == "TCS"
    assert rows[0]["chg_pct"] == pytest.approx(4.0)


def test_cli_nse_spark_news_sectors_filing(monkeypatch, tmp_path):
    from dataclasses import replace as dc_replace

    clear_news_cache()
    monkeypatch.setenv("TVLAB_HTTP_DELAY", "0")
    monkeypatch.setattr(cli_mod.console, "_width", 140, raising=False)
    orig_cfg = cli_mod._cfg

    def _isolated_cfg(*a, **kw):
        c = orig_cfg(*a, **kw)
        return dc_replace(c, data=dc_replace(c.data, cache_dir=str(tmp_path)))

    monkeypatch.setattr(cli_mod, "_cfg", _isolated_cfg)

    def fetcher(url, timeout):
        if "finance/spark" in url:
            return json.dumps(_spark_payload(["TCS.NS"])).encode()
        if "news.google.com" in url:
            return _rss_bytes()
        if "getSymbolData" in url:
            return json.dumps(_quote_payload("SUNPHARMA")).encode()
        if "getIntegratedFilingData" in url:
            return json.dumps(_filings_payload()).encode()
        if "results-comparision" in url:
            return json.dumps(_ratios_payload()).encode()
        if "allIndices" in url:
            return json.dumps({"data": [
                {"index": "NIFTY 50", "last": 26000.0, "percentChange": 0.2, "advances": 30, "declines": 20, "unchanged": 0},
                {"index": "NIFTY PHARMA", "last": 22000.0, "percentChange": 1.4, "advances": 16, "declines": 4, "unchanged": 0},
            ]}).encode()
        if "finance/chart" in url:
            base = pd.Timestamp("2026-10-01 09:15", tz="UTC")
            ts = [int((base + pd.Timedelta(days=i)).timestamp()) for i in range(40)]
            step = 1.5 if "CNXPHARMA" in url else 0.1
            closes = [100.0 + i * step for i in range(40)]
            return json.dumps({
                "chart": {"result": [{
                    "meta": {"regularMarketPrice": closes[-1]},
                    "timestamp": ts,
                    "indicators": {"quote": [{"open": closes, "high": closes, "low": closes, "close": closes, "volume": [1000] * 40}]},
                }]}
            }).encode()
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(nse_mod, "_default_fetcher", fetcher)

    # Freeze news clock by patching datetime inside news_mod? Keep RSS dates matching or pass recent pubDates;
    # 2026-12-07 is today, so 07 Dec 2026 GMT is within 14d!
    runner = CliRunner()

    r_spark = runner.invoke(cli, ["nse", "spark", "--symbols", "TCS", "--json"])
    assert r_spark.exit_code == 0, r_spark.output
    assert json.loads(r_spark.output)["TCS"]["pct_change"] == pytest.approx(3.0)

    r_news = runner.invoke(cli, ["nse", "news", "SUNPHARMA", "--days", "30"])
    assert r_news.exit_code == 0, r_news.output
    assert "USFDA" in r_news.output or "RESULTS" in r_news.output

    r_sec = runner.invoke(cli, ["nse", "sectors", "--json"])
    assert r_sec.exit_code == 0, r_sec.output
    sec_rows = json.loads(r_sec.output)
    assert any(r["sector"] == "Pharma" and r["status"] == "LEADING" for r in sec_rows)

    r_fil = runner.invoke(cli, ["nse", "filing", "SUNPHARMA"])
    assert r_fil.exit_code == 0, r_fil.output
    assert "SUNPHARMA" in r_fil.output and "0.18" in r_fil.output and "18.5" in r_fil.output


def test_options_scan_attaches_sector_rs_and_news_alert():
    from datetime import date, timedelta
    from tvlab.data.option_chain import ChainHttp
    from tvlab.screener.options_scan import OptionFilterConfig, scan_live_options

    clear_news_cache()
    day = date(2026, 12, 7)
    idx5 = pd.date_range("2026-12-07 09:15", periods=6, freq="5min", tz=IST)
    # 3 OR bars 99.5..100.5 (~1% OR), 4th bar breaks out cleanly to 100.7 (+0.2R)
    df5 = pd.DataFrame({
        "open": [100.0, 100.0, 100.0, 100.5, 100.6, 100.6],
        "high": [100.5, 100.4, 100.3, 100.8, 100.8, 100.8],
        "low": [99.5, 99.6, 99.7, 100.4, 100.5, 100.5],
        "close": [100.1, 100.0, 100.2, 100.7, 100.7, 100.7],
        "volume": [100_000.0] * 6,
    }, index=idx5)
    # Historical sessions for RV + daily uptrend
    idx1d = pd.bdate_range("2026-08-01", periods=80, tz=IST)
    df1d = pd.DataFrame({
        "open": [90.0 + i * 0.12 for i in range(80)],
        "high": [91.5 + i * 0.12 for i in range(80)],
        "low": [88.5 + i * 0.12 for i in range(80)],
        "close": [90.5 + i * 0.12 for i in range(80)],
        "volume": [1_000_000.0] * 80,
    }, index=idx1d)

    class StubStore:
        def ohlcv(self, sym, tf, **kw):
            return df5 if tf == "5m" else df1d

    expiry = (day + timedelta(days=20)).strftime("%d-%b-%Y")

    def chain_fetcher(url, timeout):
        if "contract-info" in url:
            return json.dumps({"expiryDates": [expiry]}).encode()
        return json.dumps({
            "records": {
                "underlyingValue": 100.7,
                "data": [
                    {
                        "strikePrice": 100.0,
                        "CE": {
                            "openInterest": 5000, "changeinOpenInterest": -400,
                            "totalTradedVolume": 6000, "lastPrice": 4.2,
                            "impliedVolatility": 18.0, "buyPrice1": 4.18, "sellPrice1": 4.20,
                            "buyQty1": 5000, "sellQty1": 5000,
                        },
                        "PE": {
                            "openInterest": 6000, "changeinOpenInterest": 800,
                            "totalTradedVolume": 5000, "lastPrice": 3.0,
                            "impliedVolatility": 19.0, "buyPrice1": 2.98, "sellPrice1": 3.02,
                        },
                    },
                    {
                        "strikePrice": 120.0,
                        "CE": {"openInterest": 9000, "changeinOpenInterest": -1200, "totalTradedVolume": 8000, "lastPrice": 0.4},
                        "PE": {"openInterest": 1000, "lastPrice": 20.0},
                    },
                ],
            }
        }).encode()

    cfg = load_config("indian_equities", "intraday")
    cands, errs = scan_live_options(
        cfg,
        ["SUNPHARMA"],
        store=StubStore(),
        http=ChainHttp(fetcher=chain_fetcher, delay=0),
        rules=OptionFilterConfig(
            include_delivery=False,
            include_sector_rs=True,
            include_news=True,
            require_htf_alignment=False,
            min_rv20_pct=None,
            max_iv_rv_ratio=None,
            min_top_book_lots=0.0,
            max_cost_pct_of_prem=100.0,
        ),
        today=day,
        lot_map={"SUNPHARMA": 100},
        sector_context={
            "SUNPHARMA": {"sector": "Pharma", "sector_status": "LEADING", "sector_rs_1d": 1.2, "sector_rs_1w": 2.4}
        },
        news_http=Http(fetcher=lambda u, t: _rss_bytes(), delay=0),
    )
    assert not errs
    assert len(cands) == 1
    c = cands[0]
    assert c.approved is True, c.vetoes
    assert c.sector == "Pharma"
    assert c.sector_status == "LEADING"
    assert c.sector_rs_1w == pytest.approx(2.4)
    assert c.news_tag == "RESULTS"
    assert c.news_alert is not None and "Q3 profit" in c.news_alert
