"""One per-instrument ORB screen, every asset class that has bars.

Scratch version of this lived in ``output/orb_screen.py`` and had two defects
worth naming, because both changed the answer:

* It never selected the strategy. ``load_config(market=..., style="intraday")``
  inherits ``smc_trend`` from the style, so the table it printed under the
  heading "ORB screen" was an SMC-trend result. Every number in the handoff's
  NSE table (and in ``output/orb_screen/screen_indian_equities.csv``) has that
  bug. This script replaces the strategy wholesale and names it explicitly.
* It treated ``INFY`` and ``INFY.NS`` as two instruments. They are the same
  cash equity cached under two symbol spellings and two date windows, so the
  basket double-counted three of sixteen names.

The screen itself is deliberately the *plain* rule for every class: opening
range of the first three bars, first break, stop at the opposite side, flat at
the session close. No NSE gates are imported into MCX or US - the MCX doc makes
exactly that argument, and gates measured on one market are an assumption on
another. The NSE preset (measured gates) is run separately at the end as a
reference, not mixed into the per-instrument ranking.

Data honesty is a column, not a footnote. ``basis`` records what the bars are:
``measurement`` (real market data), ``fixture`` (checked-in random walk),
``proxy`` (real bars, but the rule's session anchor is not an auction), or
``untestable`` / ``blocked`` with the reason.

Run:
    PYTHONPATH=src .venv/Scripts/python.exe scripts/orb_screen.py
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "orb_screen"
IST = "Asia/Kolkata"
ET = "America/New_York"

#: Below this many trades a percentage is not a result. The scoring floor used
#: by the rest of the repo (screener/review, profitability backlog) is 8.
MIN_TRADES = 8

#: The plain rule. Per-class overrides below change the clock, never the logic.
RANGE_BARS = 3


# --------------------------------------------------------------------- config
def _build_cfg(
    market: str,
    *,
    preset: Optional[Path] = None,
    params: Dict,
    execution: str = "5m",
    csv_root: Optional[Path] = None,
):
    """Config with the strategy *replaced*, not merged.

    ``AppConfig.merge`` deep-merges ``strategy.params``, so switching to ORB on
    top of the intraday style keeps smc_trend's keys and only warns about them.
    ``replace`` is the only way to be sure the run is the strategy the label says.
    """
    from tvlab.config import StrategyConfig, load_config

    cfg = load_config(market=market, style="intraday",
                      config_path=preset if preset is not None else None)
    cfg = replace(cfg, strategy=StrategyConfig(name="orb", params=dict(params),
                                               params_for="orb"))
    # The intraday style carries a 36-bar time exit. ORB's exit is the session
    # clock; inheriting 36 bars would silently truncate every trade to 3 hours.
    cfg = replace(cfg, backtest=replace(cfg.backtest, max_bars_in_trade=None))
    cfg = replace(cfg, timeframe=replace(cfg.timeframe, execution=execution,
                                         bias=execution))
    # One unit of comparison: risk. `max_position_pct` is used twice in this
    # codebase - once to clip the allocation weight and once as the engine's
    # notional cap - so a single-symbol run at 0.25 trades 0.25 * 0.25 = 6.25%
    # of equity and every percentage printed is a quarter of what it claims
    # (the same double-scaling documented in docs/MCX_COMMODITIES.md). At 1.0
    # the weight is 100% and the engine's risk-based sizer is the only thing
    # setting size, so each trade risks the 0.5% mandate. That is the honest
    # cross-instrument unit: risk per trade, not notional.
    cfg = replace(cfg, risk=replace(cfg.risk, max_position_pct=1.0))
    cfg = cfg.merge({"data.source": "csv"})
    if csv_root is not None:
        cfg = cfg.merge({"data.csv_root": str(csv_root)})
    return cfg


def _run(cfg, symbol: str) -> tuple[dict, pd.DataFrame]:
    """One single-symbol study: portfolio metrics plus its trades."""
    from tvlab.pipeline import run_study

    st = run_study(cfg, symbols=[symbol], source="csv", with_benchmark=False)
    trades = st.portfolio_trades if st.portfolio_trades is not None else pd.DataFrame()
    return st.portfolio_metrics or {}, trades


def _friction_bill(cfg, trades: pd.DataFrame) -> float:
    """Commission + slippage actually paid on ``trades``, in quote currency.

    The engine books ``pnl = (exit_fill - entry_fill) * units - fees`` and both
    fills carry the adverse slip, so adding this bill back gives the same trades
    before costs. It is an identity, not a rerun: the second-order difference
    from the already-slipped notional is under 0.001 bp.
    """
    if trades.empty:
        return 0.0
    slip = float(cfg.costs.slippage_bps) / 10_000.0
    entry_notional = float(trades["notional"].sum())
    exit_notional = float((trades["units"].abs() * trades["exit_price"]).sum())
    return (entry_notional + exit_notional) * slip


def _num(value, digits: int = 3):
    """Round, but turn NaN into None so a CSV cell is blank, not 'nan'."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return round(f, digits)


def _bh(frame: pd.DataFrame, cap: float) -> float:
    """Buy-and-hold over the same window at the same notional cap.

    Without it a net-positive row in a +15% index window reads like edge. It is
    the return from holding the instrument long for the whole screen instead of
    trading the first break, at the same fraction of equity.
    """
    return 100.0 * cap * (float(frame["close"].iloc[-1]) / float(frame["close"].iloc[0]) - 1.0)


def _row(
    asset_class: str,
    symbol: str,
    basis: str,
    timeframe: str,
    sessions: int,
    bars: int,
    cfg,
    net_m: dict,
    trades_df: pd.DataFrame,
    bh_pct: Optional[float] = None,
) -> dict:
    init = float(cfg.backtest.initial_capital)
    net = float(net_m.get("net_pnl") or 0.0)
    fees = float(trades_df["fees"].sum()) if not trades_df.empty else 0.0
    gross = net + fees + _friction_bill(cfg, trades_df)
    trades = net_m.get("n_trades")
    net_pct = 100.0 * net / init
    gross_pct = 100.0 * gross / init
    fees_pct = 100.0 * fees / init
    win = net_m.get("win_rate")
    return dict(
        asset_class=asset_class,
        instrument=symbol,
        basis=basis,
        timeframe=timeframe,
        sessions=sessions,
        bars=bars,
        trades=trades,
        win_pct=None if win is None else round(100.0 * float(win), 1),
        avg_r=_num(net_m.get("avg_r")),
        gross_pct=round(gross_pct, 3),
        fees_pct=round(fees_pct, 3),
        # gross - net is the whole bill: commission plus slippage. `fees_pct` is
        # the commission component on its own. The identity holds by
        # construction of `gross` above.
        cost_pct=round(gross_pct - net_pct, 3),
        net_pct=round(net_pct, 3),
        pf=_num(net_m.get("profit_factor"), 2),
        sharpe=_num(net_m.get("sharpe"), 2),
        dd_pct=_num(net_m.get("max_drawdown_pct"), 2),
        bh_pct=None if bh_pct is None else round(bh_pct, 3),
        verdict=_verdict(trades, net_pct),
    )


def _verdict(trades, net_pct: float) -> str:
    if not trades:
        return "no trades"
    if trades < MIN_TRADES:
        return f"too few trades (<{MIN_TRADES})"
    return "net positive" if net_pct > 0 else "net negative"


# ---------------------------------------------------------------- session set
def _session_dates(df: pd.DataFrame, tz: str) -> pd.Series:
    return pd.Series(df.index.tz_convert(tz).date, index=df.index)


def _common_sessions(frames: Dict[str, pd.DataFrame], tz: str,
                     min_bars: int = 0,
                     require_tod: Optional[tuple] = None) -> List:
    """Sessions present in *every* instrument, so trade counts are comparable.

    ``min_bars`` drops a session that any instrument only partly covers.

    ``require_tod`` drops a session missing the bar the rule exits on. This is
    not cosmetic: measured on the NSE cache, 5 of 38 sessions end at 15:10-15:15
    rather than 15:25, and an open ORB position on one of those days has no exit
    bar - the engine carries it overnight and closes it on the next session's
    open. That is an exposure the rule never takes, so those sessions are not
    measurable by it and are excluded rather than left in to inflate the sample.
    """
    hh, mm = require_tod if require_tod else (None, None)
    sets = []
    for df in frames.values():
        dates = _session_dates(df, tz)
        counts = dates.value_counts()
        keep = {d for d, n in counts.items() if n >= min_bars}
        if require_tod is not None:
            local = df.index.tz_convert(tz)
            tod = local.hour * 60 + local.minute
            has_exit = pd.Series(tod, index=local.date).groupby(level=0).apply(
                lambda s: (hh * 60 + mm) in set(s))
            keep &= {d for d, ok in has_exit.items() if bool(ok)}
        sets.append(keep)
    return sorted(set.intersection(*sets)) if sets else []


def _slice_sessions(df: pd.DataFrame, tz: str, keep: Iterable) -> pd.DataFrame:
    keep = set(keep)
    return df[_session_dates(df, tz).isin(keep).to_numpy()]


def _export(frames: Dict[str, pd.DataFrame], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for symbol, df in frames.items():
        name = "".join(ch if ch.isalnum() else "_" for ch in symbol)
        out = df.copy()
        out.index.name = "timestamp"
        out.to_csv(folder / f"{name}.csv", float_format="%.8f")


# ------------------------------------------------------------------ NSE cache
#: The one cache stem whose ``_`` flattening would otherwise print as the wrong
#: ticker (M_M_NS -> M_M.NS instead of M&M.NS).
NSE_LABEL = {"M_M": "M&M.NS"}


def nse_frames() -> Dict[str, pd.DataFrame]:
    """One frame per NSE cash instrument, de-duplicated by underlying.

    The cache holds the same series under ``INFY`` and ``INFY_NS`` (and two
    ``RELIANCE_NS`` pulls with different end dates). Keeping the latest-ending
    pull per underlying is the only rule that is both deterministic and avoids
    scoring the same name twice.
    """
    cache = ROOT / "data" / "cache"
    best: Dict[str, tuple[pd.Timestamp, int, Path]] = {}
    for p in sorted(cache.glob("*_5m_nse_*.parquet")):
        stem = p.name.split("_5m_nse_")[0]
        key = stem[:-3] if stem.endswith("_NS") else stem
        try:
            df = pd.read_parquet(p)
        except Exception:  # noqa: BLE001 - one unreadable cache file must not stop the screen
            continue
        if len(df) < 800:
            continue
        cand = (df.index.max(), len(df), p)
        if key not in best or (cand[0], cand[1]) > (best[key][0], best[key][1]):
            best[key] = cand

    frames: Dict[str, pd.DataFrame] = {}
    for key, (_end, _n, path) in sorted(best.items()):
        label = NSE_LABEL.get(key, f"{key}.NS")
        frames[label] = pd.read_parquet(path)
    return frames


# --------------------------------------------------------------------- classes
def screen_nse() -> List[dict]:
    frames = nse_frames()
    sessions = _common_sessions(frames, IST, min_bars=70, require_tod=(15, 25))
    frames = {s: _slice_sessions(df, IST, sessions) for s, df in frames.items()}
    bars_dir = OUT / "bars_nse"
    _export(frames, bars_dir)

    params = dict(
        range_bars=RANGE_BARS, atr_period=14, stop_buffer_atr=0.0,
        exit_tod="15:25", session_tz=IST, allow_short=True,
        max_bars_in_trade=None,
    )
    cfg = _build_cfg("indian_equities", params=params, csv_root=bars_dir)
    cap = cfg.risk.max_position_pct
    rows = []
    for sym, df in frames.items():
        rows.append(_row("NSE cash", sym, "measurement", "5m", len(sessions), len(df),
                         cfg, *_run(cfg, sym), _bh(df, cap)))
    return rows


def screen_mcx() -> List[dict]:
    """Fixture-derived: the bars are a checked-in random walk, not MCX prices."""
    fixture = ROOT / "tests" / "fixtures" / "mcx"
    preset = ROOT / "config" / "presets" / "mcx_orb.yaml"
    frames = {}
    for p in sorted(fixture.glob("*.csv")):
        frame = pd.read_csv(p, parse_dates=["timestamp"]).set_index("timestamp")
        frame.index = pd.to_datetime(frame.index, utc=True)
        frames[p.stem] = frame
    symbols = sorted(frames)
    params = dict(
        range_bars=RANGE_BARS, atr_period=14, stop_buffer_atr=0.0,
        exit_tod="23:25", session_tz=IST, allow_short=True,
        max_bars_in_trade=None,
    )
    cfg = _build_cfg("mcx_commodities", preset=preset, params=params, csv_root=fixture)
    cap = cfg.risk.max_position_pct
    rows = []
    for sym in symbols:
        df = frames[sym]
        sessions = len(set(_session_dates(df, IST)))
        rows.append(_row("MCX futures", sym, "fixture", "5m", sessions, len(df),
                         cfg, *_run(cfg, sym), _bh(df, cap)))
    return rows


def _pull_us() -> tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """One bounded attempt at 5m US bars; per-symbol failures are returned, not raised."""
    from tvlab.config import load_config
    from tvlab.data.nse import YahooChartSource

    universe = load_config(market="us_equities", style="intraday").universe.symbols
    frames: Dict[str, pd.DataFrame] = {}
    errors: Dict[str, str] = {}
    src = YahooChartSource(market="us_equities")
    # 55, not 60: Yahoo validates the period window against the interval cap and
    # returns HTTP 422 for 61 days of 5m bars (measured), not a truncation.
    end = pd.Timestamp.now(tz="UTC").normalize()
    start = end - pd.Timedelta(days=55)
    for sym in universe:
        try:
            df = src.fetch_ohlcv(sym, "5m",
                                 start=str(start.date()), end=str(end.date()))
            if len(df) < 200:
                raise RuntimeError(f"only {len(df)} bars returned")
            frames[sym] = df
        except Exception as exc:  # noqa: BLE001 - a screen reports the failure per symbol
            errors[sym] = f"{type(exc).__name__}: {exc}"
    return frames, errors


def screen_us() -> tuple[List[dict], Dict[str, str]]:
    frames, errors = _pull_us()
    if not frames:
        return [], errors
    sessions = _common_sessions(frames, ET, min_bars=70, require_tod=(15, 55))
    frames = {s: _slice_sessions(df, ET, sessions) for s, df in frames.items()}
    bars_dir = OUT / "bars_us"
    _export(frames, bars_dir)

    params = dict(
        range_bars=RANGE_BARS, atr_period=14, stop_buffer_atr=0.0,
        exit_tod="15:55", session_tz=ET, allow_short=True,
        max_bars_in_trade=None,
    )
    cfg = _build_cfg("us_equities", params=params, csv_root=bars_dir)
    cap = cfg.risk.max_position_pct
    rows = []
    for sym, df in frames.items():
        rows.append(_row("US equities", sym, "measurement", "5m", len(sessions), len(df),
                         cfg, *_run(cfg, sym), _bh(df, cap)))
    return rows, errors


def screen_crypto() -> tuple[List[dict], Dict[str, str]]:
    """Real 4h bars, but a day-anchored rule: there is no opening auction.

    Therefore ``proxy``, never ``measurement``. The session boundary is a
    bookkeeping line at 00:00 UTC, not an event the market reacts to.
    """
    from tvlab.data.network_sources import CcxtSource

    frames: Dict[str, pd.DataFrame] = {}
    errors: Dict[str, str] = {}
    src = CcxtSource(exchange="binance")
    for sym in ("BTC/USDT", "ETH/USDT", "SOL/USDT"):
        try:
            df = src.fetch_ohlcv(sym, "4h", start="2025-12-01", end="2026-12-01")
            frames[sym] = df
        except Exception as exc:  # noqa: BLE001
            errors[sym] = f"{type(exc).__name__}: {exc}"
    if not frames:
        return [], errors

    sessions = _common_sessions(frames, "UTC", min_bars=6, require_tod=(20, 0))
    frames = {s: _slice_sessions(df, "UTC", sessions) for s, df in frames.items()}
    bars_dir = OUT / "bars_crypto"
    _export(frames, bars_dir)

    # One 4h bar is the opening range: the day's first bar spans 00:00-04:00.
    # exit_tod is 20:00, the OPEN of the day's last bar (which covers 20:00-24:00).
    # 23:55 never matches a 4h bar, so it would leave positions with no session
    # exit at all - they would run until the stop or the end of the data, which
    # is not a day-anchored rule. The ORB flags the bar at the cutoff and the
    # engine exits at that bar's close, i.e. the 24:00 close.
    params = dict(
        range_bars=1, atr_period=14, stop_buffer_atr=0.0,
        exit_tod="20:00", session_tz="UTC", allow_short=True,
        max_bars_in_trade=None,
    )
    cfg = _build_cfg("crypto", params=params, execution="4h", csv_root=bars_dir)
    cap = cfg.risk.max_position_pct
    rows = []
    for sym, df in frames.items():
        rows.append(_row("Crypto (proxy)", sym, "proxy", "4h", len(sessions), len(df),
                         cfg, *_run(cfg, sym), _bh(df, cap)))
    return rows, errors


# ---------------------------------------------------------------- NSE reference
def nse_preset_reference() -> dict:
    """The measured-gate NSE preset on the same names - kept out of the ranking.

    A different hypothesis with filters that were tuned on NSE. It answers "what
    does the repo's best NSE ORB configuration earn on these 16 names", not
    "what does the plain rule earn on this instrument".
    """
    frames = nse_frames()
    sessions = _common_sessions(frames, IST, min_bars=70, require_tod=(15, 25))
    frames = {s: _slice_sessions(df, IST, sessions) for s, df in frames.items()}
    bars_dir = OUT / "bars_nse"
    _export(frames, bars_dir)

    from tvlab.config import load_config
    from tvlab.strategy.setups import OpeningRangeBreakout

    preset = ROOT / "config" / "presets" / "indian_orb_mis.yaml"
    base = load_config(market="indian_equities", style="intraday", config_path=preset)
    # The preset's params deep-merged over the intraday style's smc_trend params,
    # so drop the keys ORB does not own instead of letting it log them as unknown.
    known = set(OpeningRangeBreakout.defaults)
    base = replace(base, strategy=replace(
        base.strategy, params_for="orb",
        params={k: v for k, v in base.strategy.params.items() if k in known}))
    cfg = replace(base, timeframe=replace(base.timeframe, bias=base.timeframe.execution))
    cfg = replace(cfg, backtest=replace(cfg.backtest, max_bars_in_trade=None))
    # Same unit as the screen (risk-sized single-name accounts) and the same cost
    # stack as the baseline it is compared with. Otherwise the comparison mixes
    # the preset's gates with its MIS fee assumptions and its 40% cap.
    cfg = replace(cfg, risk=replace(cfg.risk, max_position_pct=1.0))
    cfg = cfg.merge({"data.source": "csv", "data.csv_root": str(bars_dir),
                     "costs.fee_bps": 3.0, "costs.slippage_bps": 5.0})
    nets, gross, trades = [], [], 0
    for sym in frames:
        net_m, trades_df = _run(cfg, sym)
        net = float(net_m.get("net_pnl") or 0.0)
        fees = float(trades_df["fees"].sum()) if not trades_df.empty else 0.0
        nets.append(net)
        gross.append(net + fees + _friction_bill(cfg, trades_df))
        trades += int(net_m.get("n_trades") or 0)
    init = float(cfg.backtest.initial_capital)
    n = len(frames)
    nets = [100.0 * x / init for x in nets]
    gross = [100.0 * x / init for x in gross]
    return dict(
        strategy="orb + indian_orb_mis gates, 16bp costs",
        symbols=n,
        sessions=len(sessions),
        trades=trades,
        trades_per_name=round(trades / n, 1),
        gross_pct=round(sum(gross) / n, 3),
        net_pct=round(sum(nets) / n, 3),
        net_positive=sum(1 for x in nets if x > 0),
    )


# ------------------------------------------------------------------------ main
def main(argv: Optional[List[str]] = None) -> int:
    argparse.ArgumentParser(description="Consolidated per-instrument ORB screen").parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    notes: Dict[str, str] = {}

    print("== NSE cash: real 5m bars from the cache ==", flush=True)
    rows += screen_nse()

    print("== MCX futures: checked-in fixture ==", flush=True)
    rows += screen_mcx()

    print("== US equities: one bounded Yahoo 5m pull ==", flush=True)
    us_rows, us_errors = screen_us()
    rows += us_rows
    for sym, err in us_errors.items():
        notes[f"US equities/{sym}"] = err

    print("== Crypto: real 4h bars, day-anchored proxy ==", flush=True)
    crypto_rows, crypto_errors = screen_crypto()
    rows += crypto_rows
    for sym, err in crypto_errors.items():
        notes[f"Crypto (proxy)/{sym}"] = err

    # Classes with no bars at all still get a row: an absence with a reason is
    # part of the screen, and "not in the table" reads as "not considered".
    rows.append(dict(
        asset_class="Forex", instrument="(whole class)", basis="untestable",
        timeframe="5m", sessions=None, bars=None, trades=None, win_pct=None,
        avg_r=None, gross_pct=None, fees_pct=None, cost_pct=None, net_pct=None,
        pf=None, sharpe=None, dd_pct=None, bh_pct=None, verdict="not tested",
    ))
    for key, err in notes.items():
        cls, sym = key.split("/", 1)
        rows.append(dict(
            asset_class=cls, instrument=sym, basis="blocked", timeframe="5m",
            sessions=None, bars=None, trades=None, win_pct=None, avg_r=None,
            gross_pct=None, fees_pct=None, cost_pct=None, net_pct=None, pf=None,
            sharpe=None, dd_pct=None, bh_pct=None,
            verdict=f"data blocked: {err[:120]}",
        ))

    df = pd.DataFrame(rows)
    order = {"NSE cash": 0, "MCX futures": 1, "US equities": 2,
             "Crypto (proxy)": 3, "Forex": 4}
    df["_order"] = df["asset_class"].map(order).fillna(9)
    df = df.sort_values(["_order", "net_pct"], ascending=[True, False]).drop(columns="_order")
    out_csv = ROOT / "docs" / "orb_screen.csv"
    df.to_csv(out_csv, index=False)

    ref = nse_preset_reference()
    (OUT / "nse_preset_reference.json").write_text(json.dumps(ref, indent=2), encoding="utf-8")

    aggs = {}
    for cls, sub in df.groupby("asset_class", sort=False):
        measured = sub[sub["trades"].notna()]
        if measured.empty:
            continue
        # Means, not sums: each row is a separate one-instrument account, so
        # summing sixteen of them would be a 16x-levered book that nobody runs.
        aggs[cls] = dict(
            instruments=int(len(measured)),
            sessions=int(measured["sessions"].max()),
            trades=int(measured["trades"].sum()),
            trades_per_name=round(float(measured["trades"].mean()), 1),
            gross_pct=round(float(measured["gross_pct"].mean()), 3),
            cost_pct=round(float(measured["cost_pct"].mean()), 3),
            net_pct=round(float(measured["net_pct"].mean()), 3),
            net_positive=int((measured["net_pct"] > 0).sum()),
            bh_pct=round(float(measured["bh_pct"].mean()), 3),
        )
    (OUT / "aggregates.json").write_text(json.dumps(aggs, indent=2), encoding="utf-8")

    pd.set_option("display.width", 220)
    cols = ["asset_class", "instrument", "basis", "sessions", "trades", "gross_pct",
            "fees_pct", "cost_pct", "net_pct", "bh_pct", "pf", "sharpe", "verdict"]
    print()
    print(df[cols].to_string(index=False))
    print()
    for cls, a in aggs.items():
        print(f"{cls:15s} {a['instruments']:2d} names  {a['trades']:3d} trades "
              f"({a['trades_per_name']:.1f}/name)  mean gross {a['gross_pct']:+.3f}%  "
              f"cost {a['cost_pct']:.3f}%  net {a['net_pct']:+.3f}%  "
              f"net+ {a['net_positive']}/{a['instruments']}  buy&hold {a['bh_pct']:+.2f}%")
    print()
    print("NSE preset reference:", ref)
    print("written:", out_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
