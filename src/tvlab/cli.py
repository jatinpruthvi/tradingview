"""tvlab command line interface.

    tvlab markets                       list configured markets and styles
    tvlab data                          fetch/preview data for a universe
    tvlab scan                          screen a universe for setups right now
    tvlab suggest                       the best idea per symbol, after costs
    tvlab daily                         scan + rank + fundamental gates, journaled
    tvlab review                        score that journal against what happened
    tvlab backtest                      single-pass backtest
    tvlab study                         backtest + walk-forward + MC + nulls + report
    tvlab compare                       run every strategy side by side
    tvlab validate                      lookahead audit + pattern recovery only
    tvlab serve                         dashboard (FastAPI + lightweight-charts)
    tvlab chain snapshot                record the option chain daily (no history exists)
    tvlab chain study                   test those features against forward returns

Every command takes ``--market`` and ``--style`` to pick a config layer, and
``--set key.path=value`` for one-off overrides.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import click
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .config import CONFIG_DIR, REPO_ROOT, AppConfig, load_config
from .screener.scan_log import DEFAULT_SCAN_LOG, append_scan_log
from .screener.universe import ENUMERABLE_SOURCES, resolve_universe

console = Console()


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


def _parse_set(pairs: tuple) -> Dict[str, Any]:
    """Parse ``--set key=value`` pairs, coercing JSON-ish scalars."""
    out: Dict[str, Any] = {}
    for item in pairs or ():
        if "=" not in item:
            raise click.BadParameter(f"--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        key = key.strip()
        raw = raw.strip()
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            out[key] = raw
    return out


def _cfg(market, style, config, set_pairs, source=None) -> AppConfig:
    cfg = load_config(market=market, style=style, config_path=config,
                      overrides=_parse_set(set_pairs))
    if source:
        cfg = cfg.merge({"data.source": source})
    return cfg


def _symbols_arg(cfg: AppConfig, symbols: Optional[str]) -> List[str]:
    if symbols:
        return [s.strip() for s in symbols.split(",") if s.strip()]
    return list(cfg.universe.symbols)


#: Sources whose ``list_symbols`` enumerates the *exchange's* tradeable universe.
#: Re-exported for callers that predate :mod:`tvlab.screener.universe`; the set
#: itself lives there now, because the dashboard resolves universes too and two
#: copies of "which sources can list" is how the two front ends drift apart.
_ENUMERABLE_SOURCES = ENUMERABLE_SOURCES


def _resolve_universe(cfg: AppConfig, symbols: Optional[str],
                      universe: Optional[str] = None,
                      max_symbols: Optional[int] = None
                      ) -> Tuple[List[str], str]:
    """Symbols to screen, plus a one-line statement of where they came from.

    ``--symbols`` always wins. Otherwise ``--universe auto`` (the default) uses the
    data source's own listing when that source can enumerate the exchange - which
    is what the Indian market config promises - and the hand-typed ``symbols`` list
    everywhere else. ``config`` and ``source`` force either half.

    The resolved count is returned as text rather than left implicit, because the
    failure this replaces was silent: the command said "scanned 12 symbols" and the
    reader had no way to know the exchange lists 502.
    """
    try:
        syms, note = resolve_universe(cfg, symbols, universe, max_symbols)
    except ValueError as exc:
        raise click.BadParameter("--universe must be auto, config or source") from exc
    # The CLI spells an explicit list as ``--symbols``; the shared resolver is
    # front-end neutral and says "the explicit list", so the wording the terminal
    # has always printed is restored here instead of in the resolver.
    if symbols and syms:
        note = note.replace("the explicit list", "--symbols")
    return syms, note


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("-v", "--verbose", is_flag=True, help="debug logging")
@click.version_option(package_name=None, version="tvlab 0.1.0")
def cli(verbose: bool) -> None:
    """tvlab - multi-market backtest, validation and screening workbench."""
    _setup_logging(verbose)


# --------------------------------------------------------------------- markets
@cli.command()
def markets() -> None:
    """List the configured markets and trading styles."""
    mk = sorted(p.stem for p in (CONFIG_DIR / "markets").glob("*.yaml"))
    st = sorted(p.stem for p in (CONFIG_DIR / "styles").glob("*.yaml"))

    t = Table(title="Markets", show_lines=False)
    for col in ("market", "symbols", "exchange", "quote", "fee bp", "slip bp", "shorts"):
        t.add_column(col)
    for m in mk:
        c = load_config(market=m)
        t.add_row(m, str(len(c.universe.symbols)), c.universe.exchange,
                  c.universe.quote_currency, f"{c.costs.fee_bps:.1f}",
                  f"{c.costs.slippage_bps:.1f}",
                  "yes" if c.risk.allow_short else "no")
    console.print(t)

    t2 = Table(title="Styles")
    for col in ("style", "execution", "bias", "strategy", "max hold", "trials"):
        t2.add_column(col)
    for s in st:
        c = load_config(market=mk[0] if mk else None, style=s)
        t2.add_row(s, c.timeframe.execution, str(c.timeframe.bias or "-"),
                   c.strategy.name, str(c.backtest.max_bars_in_trade or "-"),
                   str(c.walk_forward.max_trials))
    console.print(t2)
    console.print(f"\n{len(mk)} markets x {len(st)} styles = {len(mk)*len(st)} combinations.")
    console.print("Usage: tvlab study --market crypto --style swing")


# ------------------------------------------------------------------------ data
@cli.command()
@click.option("--market", default=None)
@click.option("--style", default=None)
@click.option("--config", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--set", "set_pairs", multiple=True, metavar="KEY=VALUE")
@click.option("--symbols", default=None, help="comma-separated, overrides the config")
@click.option("--data-source", default=None,
              type=click.Choice(["synthetic", "csv", "ccxt", "yfinance", "tvscreener",
                                  "nse", "yahoo_chart", "nse_delivery", "dhan"]))
@click.option("--timeframe", default=None)
@click.option("--limit", type=int, default=None)
@click.option("--export", type=click.Path(path_type=Path), default=None,
              help="write the fetched bars to a parquet/csv directory")
def data(market, style, config, set_pairs, symbols, data_source, timeframe, limit, export) -> None:
    """Fetch and summarise data for a universe."""
    from .data.store import DataStore

    cfg = _cfg(market, style, config, set_pairs, data_source)
    store = DataStore(cfg)
    syms = _symbols_arg(cfg, symbols)
    tf = timeframe or cfg.timeframe.execution

    t = Table(title=f"Data - source={cfg.data.source} timeframe={tf}")
    for col in ("symbol", "bars", "from", "to", "first", "last", "return %",
                "ann vol %", "max DD %", "median vol"):
        t.add_column(col, justify="right" if col not in ("symbol", "from", "to") else "left")

    frames = {}
    for s in syms:
        try:
            df = store.ohlcv(s, tf, limit=limit)
            frames[s] = df
            r = np.log(df["close"]).diff().dropna()
            from .data.base import bars_per_year
            bpy = bars_per_year(tf, cfg.universe.market)
            eq = df["close"] / df["close"].iloc[0]
            dd = float((eq / eq.cummax() - 1).min())
            t.add_row(
                s, str(len(df)), f"{df.index.min():%Y-%m-%d}", f"{df.index.max():%Y-%m-%d}",
                f"{df['close'].iloc[0]:,.4g}", f"{df['close'].iloc[-1]:,.4g}",
                f"{(eq.iloc[-1]-1)*100:,.1f}", f"{r.std()*np.sqrt(bpy)*100:,.1f}",
                f"{dd*100:,.1f}", f"{df['volume'].median():,.3g}",
            )
        except Exception as exc:  # noqa: BLE001
            t.add_row(s, "FAILED", str(exc)[:60], "", "", "", "", "", "", "")
    console.print(t)

    if export and frames:
        export = Path(export)
        export.mkdir(parents=True, exist_ok=True)
        for s, df in frames.items():
            safe = "".join(ch if ch.isalnum() else "_" for ch in s)
            df.to_parquet(export / f"{safe}_{tf}.parquet")
        console.print(f"\nexported {len(frames)} frames to {export}")


# -------------------------------------------------------------------- suggest
def _measured_win_rate(cfg: AppConfig, strategy_name: Optional[str]) -> Optional[Dict[str, Any]]:
    """Read the win rate this strategy actually achieved, from the last study.

    This is what turns a breakeven threshold into a decision. On its own, "you
    need a 26.7% win rate" is just arithmetic; next to "you measured 38.5%, but
    on 13 trades" it is an answer - and the sample size is the part that stops it
    being over-read.

    Returns ``None`` only when no report file exists at all. A report that ran but
    produced no trades returns ``status="no_trades"`` - collapsing that into "no
    previous study" tells someone to re-run a study they already ran, and hides the
    one thing that run actually learned.

    ``status`` is one of ``ok`` | ``no_trades`` | ``corrupt``.
    """
    import json

    strat = strategy_name or cfg.strategy.name
    tf = cfg.timeframe.execution
    candidates = [
        REPO_ROOT / cfg.output.dir / f"{strat}_{cfg.universe.market}_{tf}" / f"{strat}_{cfg.universe.market}_report.json",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - a corrupt report must not kill the scan
            return {"status": "corrupt", "win_rate": None, "n_trades": 0, "path": str(path),
                    "error": f"{type(exc).__name__}: {exc}"}
        pm = d.get("portfolio_metrics") or {}
        wr, n = pm.get("win_rate"), pm.get("n_trades")
        # The win rate alone is not enough to act on. It comes from a study that
        # also ran eight validity checks, and quoting the number without the
        # verdict is how a 38.5% win rate measured on 13 trades of an unvalidated
        # strategy starts to look like a green light.
        v = d.get("verdict") or {}
        base = {
            "payoff_ratio": pm.get("payoff_ratio"), "expectancy": pm.get("expectancy"),
            "profit_factor": pm.get("profit_factor"),
            "path": str(path), "created_at": d.get("created_at"),
            # None means "this report predates the verdict being written to JSON",
            # which must not be rendered as either validated or unvalidated.
            "verdict": v.get("verdict"),
            "checks_passed": v.get("n_passed"),
            "checks_total": v.get("n_checks"),
            "failed_checks": [c.get("check") for c in (v.get("checks") or [])
                              if c.get("passed") is False],
        }
        if wr is None or not np.isfinite(wr):
            # A real study that took no trades. `smc_trend` is deliberately rare, so
            # on a short sample or a small universe this is a normal outcome - and
            # an informative one.
            return {**base, "status": "no_trades", "win_rate": None,
                    "n_trades": int(n or 0)}
        return {**base, "status": "ok", "win_rate": float(wr), "n_trades": int(n or 0)}
    return None


@cli.command()
@click.option("--market", default=None)
@click.option("--style", default=None)
@click.option("--config", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--set", "set_pairs", multiple=True, metavar="KEY=VALUE")
@click.option("--symbols", default=None)
@click.option("--data-source", default=None,
              type=click.Choice(["synthetic", "csv", "ccxt", "yfinance", "tvscreener",
                                  "nse", "yahoo_chart", "nse_delivery", "dhan"]))
@click.option("--timeframe", default=None)
@click.option("--top", type=int, default=10, help="how many candidates to show")
@click.option("--max-breakeven", type=float, default=0.60, show_default=True,
              help="reject anything needing a higher win rate than this to break even")
@click.option("--trendlines", is_flag=True, default=False,
              help="fit diagonal support/resistance and prefer structural stops")
@click.option("--universe", type=click.Choice(["auto", "config", "source"]), default="auto",
              show_default=True,
              help="auto: use the source's listing when it can enumerate the exchange")
@click.option("--max-symbols", type=int, default=None,
              help="cap the universe built from the source (0 = no cap)")
@click.option("--workers", type=int, default=8, show_default=True,
              help="concurrent symbol fetches (1 = strictly sequential)")
def suggest(market, style, config, set_pairs, symbols, data_source, timeframe, top,
            max_breakeven, trendlines, universe, max_symbols, workers) -> None:
    """Rank the universe into a shortlist, best risk:reward after costs first.

    This is the command to run when you want "what is the best idea right now".
    It answers that question honestly, which means it ranks by **expectancy after
    costs** rather than by the reward:risk ratio on paper.

    Why that distinction is the whole point: reward:risk is a ratio of two
    distances, so you can make it arbitrarily large by shrinking the stop. Sorting
    by R:R therefore promotes the tightest stops - the ones ordinary noise hits -
    and demotes the ideas that are actually tradeable. Every candidate below is
    shown with its **breakeven win rate**: the win rate you must exceed to make
    money at your configured fees and slippage. That number is arithmetic, not a
    forecast, and it needs no assumption about the future.

    Where a previous ``tvlab study`` exists for this market/style, its *measured*
    win rate is printed alongside so you can compare the threshold against what
    the strategy has actually done - with the trade count, because 38% on 13
    trades is not 38%.

    A shortlist is not a recommendation. Nothing here has been validated as
    profitable; ``tvlab study`` is what decides that, and today it says NOT
    VALIDATED.
    """
    from .data.store import DataStore
    from .pipeline import build_strategy
    from .screener import SCAN_BARS, scan_universe, suggest as build_suggestions, summarize

    cfg = _cfg(market, style, config, set_pairs, data_source)
    tf = timeframe or cfg.timeframe.execution
    syms, universe_note = _resolve_universe(cfg, symbols, universe, max_symbols)

    store = DataStore(cfg)
    strat = build_strategy(cfg)
    rows, errors = scan_universe(store, cfg, syms, strat=strat, timeframe=tf,
                                 bars=SCAN_BARS, with_trendlines=trendlines,
                                 workers=workers)

    res = build_suggestions(rows, fee_bps=cfg.costs.fee_bps, slippage_bps=cfg.costs.slippage_bps,
                            min_stop_distance_pct=cfg.risk.min_stop_distance_pct,
                            max_breakeven=max_breakeven,
                            allow_short=cfg.risk.allow_short)

    rt = res["round_trip_cost_bps"]
    console.print(f"\n[bold]Suggestions[/bold] - {cfg.strategy.name} on {tf} "
                  f"({cfg.universe.market}/{cfg.style or style or 'default'})")
    console.print(f"  universe: {universe_note}")
    console.print(f"  round-trip cost {rt:.1f} bp  ·  scanned {len(rows)} symbols  ·  "
                  f"{res['n_candidates']} candidate(s), {res['n_rejected']} rejected  ·  "
                  f"max breakeven {max_breakeven * 100:.0f}%"
                  + (f"  ·  {res['n_shorts_skipped']} short(s) dropped "
                     f"(allow_short=false)" if res["n_shorts_skipped"] else ""))

    measured = _measured_win_rate(cfg, strat.name)
    status = (measured or {}).get("status")
    if status is None and measured is not None:
        # Defensive: the dashboard round-trips this dict through JSON and tests
        # build it by hand, so a missing status must not silently demote a real
        # measurement to "no previous study". Infer it from the win rate.
        status = "ok" if measured.get("win_rate") is not None else "no_trades"
    # A non-empty `measured` dict is NOT the same as having a win rate: the
    # no_trades and corrupt statuses both carry a path and a message but
    # win_rate=None. Every comparison against it has to go through this flag,
    # or `None > float` raises a TypeError on exactly the path that only appears
    # when there are candidates AND the last study took no trades.
    has_measured = status == "ok"
    if status == "ok":
        n = measured["n_trades"]
        caveat = ("[red]far too few trades to trust[/red]" if n < 30
                  else "[yellow]thin sample[/yellow]" if n < 100 else "adequate sample")
        pf = measured.get("profit_factor")
        console.print(f"  measured on the last study: win rate "
                      f"[bold]{measured['win_rate'] * 100:.1f}%[/bold] over {n} trades ({caveat})"
                      + (f", profit factor {pf:.2f}" if pf else ""))
        # A win rate quoted without the verdict it came from reads as an
        # endorsement. The study that produced this number also ran eight validity
        # checks, and if it failed them the number describes one sample rather than
        # an edge - which is the difference between a threshold comparison and a
        # reason to trade.
        verdict = measured.get("verdict")
        cp, ct = measured.get("checks_passed"), measured.get("checks_total")
        score = f" ({cp}/{ct} checks passed)" if cp is not None and ct else ""
        if verdict == "PASSES ON THIS DATA":
            console.print(f"  [dim]that study cleared its validity checks on this sample - "
                          f"necessary, not sufficient; confirm out of sample.[/dim]")
        elif verdict:
            console.print(f"  [red]that study was [bold]{verdict}[/bold]{score}: this win rate "
                          f"describes one historical sample, not an edge.[/red]")
            failed = measured.get("failed_checks") or []
            if failed:
                shown = ", ".join(str(f) for f in failed[:3])
                console.print(f"  [dim]failed: {shown}"
                              f"{' …and ' + str(len(failed) - 3) + ' more' if len(failed) > 3 else ''}[/dim]")
        else:
            console.print(f"  [dim]that report predates the verdict being written to JSON, so "
                          f"its validity status is unknown - re-run `tvlab study`.[/dim]")
        console.print(f"  [dim]{measured['path']}[/dim]")
    elif status == "no_trades":
        # A study ran and took no trades. That is an answer, not an absence of one:
        # there is no win rate to compare the breakeven thresholds against, and
        # saying "no previous study" would send the user to re-run what they ran.
        console.print("  [yellow]the last study took [bold]no trades[/bold], so there is no "
                      "measured win rate to compare these breakeven thresholds "
                      "against.[/yellow]")
        console.print("  [dim]Widen the universe, lengthen the history, or accept that this "
                      "setup does not fire here. `smc_trend` is deliberately rare.[/dim]")
        console.print(f"  [dim]{measured['path']}[/dim]")
    elif status == "corrupt":
        console.print(f"  [red]the last study report is unreadable "
                      f"({measured.get('error', 'unknown error')}); re-run "
                      f"`tvlab study`.[/red]")
        console.print(f"  [dim]{measured['path']}[/dim]")
    else:
        console.print("  [yellow]no previous study for this market/style - run "
                      "`tvlab study` so the breakeven thresholds have something to be "
                      "compared against[/yellow]")

    why = summarize(rows, errors)

    # "Nothing qualifies" is a statement about the market. It is only true if the
    # market was actually observed. When every symbol failed to load, scanned is 0
    # and the honest answer is "we could not look", not "we looked and found
    # nothing" - the second reads as a legitimate quiet market and sends someone
    # away believing a data outage was a trading signal.
    if why["scanned"] == 0 and errors:
        console.print("\n[bold red]Nothing was scanned - this is a data failure, not a "
                      "market verdict.[/bold red]")
        console.print(f"  All {len(errors)} symbol(s) failed to load. First few:")
        for sym, err in list(errors.items())[:5]:
            console.print(f"    [red]{sym:<14}[/red] [dim]{err}[/dim]")
        if len(errors) > 5:
            console.print(f"    [dim]... and {len(errors) - 5} more[/dim]")
        console.print("\n  [yellow]No suggestion is possible until bars load. Check the "
                      "data source and network route, then retry:[/yellow]")
        src_flag = f"--data-source {data_source} " if data_source else ""
        console.print(f"    [dim]tvlab data --market {cfg.universe.market} "
                      f"--style {cfg.style or style or 'default'} {src_flag}--limit 50[/dim]")
        console.print("  [dim]For Indian equities the NSE route needs no key but does need "
                      "query1.finance.yahoo.com reachable for history; `tvlab nse session` "
                      "and `tvlab nse breadth` test the NSE endpoints on their own.[/dim]")
        raise SystemExit(2)

    if not res["candidates"]:
        console.print("\n[bold yellow]Nothing qualifies.[/bold yellow]")
        console.print(f"  {why['live']} live signal(s) of {why['scanned']} scanned; "
                      f"{res['n_rejected']} rejected by the cost/breakeven gate.")
        if res["n_shorts_skipped"]:
            console.print(f"  [yellow]{res['n_shorts_skipped']} of those were short and "
                          f"were dropped before ranking: risk.allow_short is false "
                          f"for this market[/yellow]")
        for rej in res["rejected"][:top]:
            console.print(f"    [dim]{rej['symbol']:<12} {rej['side']:<5} R:R {rej['rr']:.2f}"
                          f"  - {'; '.join(rej['reasons'])}[/dim]")
        console.print("\n  [dim]This is the normal state. A setup that requires bias + sweep +"
                      " confirmation should not fire often, and an idea whose stop is so tight"
                      " that costs eat the reward is not a worse version of a good idea - it is"
                      " untradeable at these costs.[/dim]")
        return

    t = Table(title=f"Ranked by quality after {rt:.0f} bp round-trip cost")
    for col, just in (("#", "right"), ("symbol", "left"), ("side", "left"), ("R:R", "right"),
                      ("stop %", "right"), ("reward %", "right"), ("cost R", "right"),
                      ("breakeven", "right"), ("no-cost", "right"), ("score", "right"),
                      ("stop ATR", "right"), ("ADX", "right"), ("zone", "left")):
        t.add_column(col, justify=just)

    for i, c in enumerate(res["candidates"][:top], 1):
        be = c.breakeven_win_rate
        be_colour = "green" if be < 0.30 else ("yellow" if be < 0.45 else "red")
        marker = ""
        if has_measured:
            marker = " [green]PASS[/green]" if measured["win_rate"] > be else " [red]FAIL[/red]"
        t.add_row(
            str(i), c.symbol, c.side, f"{c.rr:.2f}",
            f"{c.risk_pct * 100:.2f}",
            f"{c.reward_pct * 100:.2f}" if c.reward_pct is not None else "-",
            f"{c.cost_in_r:.2f}" if np.isfinite(c.cost_in_r) else "inf",
            f"[{be_colour}]{be * 100:.1f}%[/]{marker}",
            f"{c.implied_win_rate_at_rr * 100:.1f}%",
            f"{c.quality_score:.3f}",
            f"{c.stop_atr_multiple:.2f}" if np.isfinite(c.stop_atr_multiple) else "-",
            f"{c.adx:.1f}" if np.isfinite(c.adx) else "-",
            "yes" if c.in_zone else "-",
        )
    console.print(t)

    best = res["candidates"][0]
    console.print(f"\n[bold]Top candidate: {best.symbol} {best.side}[/bold]  "
                  f"entry ~{best.last:,.4g}  stop {best.stop:,.4g} ({best.risk_pct * 100:.2f}%)"
                  + (f"  target {best.target:,.4g}" if best.target else ""))
    for r in best.reasons:
        console.print(f"  [green]+[/green] {r}")
    for w in best.warnings:
        console.print(f"  [yellow]![/yellow] {w}")
    if has_measured:
        gap = (measured["win_rate"] - best.breakeven_win_rate) * 100
        verdict = ("clears it" if gap > 0 else "does NOT clear it")
        console.print(f"  [bold]measured {measured['win_rate'] * 100:.1f}% vs breakeven "
                      f"{best.breakeven_win_rate * 100:.1f}% -> {verdict} by {abs(gap):.1f} pts[/bold]")
        if measured["n_trades"] < 30:
            console.print(f"  [red]but that win rate comes from {measured['n_trades']} trades. "
                          f"Below 30 the confidence interval is wide enough that this comparison "
                          f"is not evidence - it is a prompt to gather more data.[/red]")

    if res["rejected"]:
        console.print(f"\n[dim]Rejected ({res['n_rejected']}):[/dim]")
        for rej in res["rejected"][:top]:
            console.print(f"  [dim]{rej['symbol']:<12} {rej['side']:<5} R:R {rej['rr']:.2f}"
                          f"  breakeven {rej['breakeven_win_rate'] * 100:.0f}%"
                          f"  - {'; '.join(rej['reasons'])}[/dim]")
    if errors:
        console.print(f"\n[yellow]{len(errors)} symbol(s) failed to load[/yellow]")

    console.print("\n[dim]Position size, if you take it: risk_per_trade "
                  f"{cfg.risk.risk_per_trade * 100:.2f}% of equity / stop distance "
                  f"{best.risk_pct * 100:.2f}% = {cfg.risk.risk_per_trade / best.risk_pct * 100:.1f}% "
                  f"of equity notional, capped at {cfg.risk.max_position_pct * 100:.0f}%.[/dim]")


# ----------------------------------------------------------------------- daily
@cli.command()
@click.option("--market", default=None)
@click.option("--style", default=None)
@click.option("--config", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--set", "set_pairs", multiple=True, metavar="KEY=VALUE")
@click.option("--symbols", default=None)
@click.option("--data-source", default=None,
              help="synthetic | csv | ccxt | yfinance | tvscreener | nse | yahoo_chart | "
                      "nse_delivery")
@click.option("--timeframe", default=None)
@click.option("--top", type=int, default=10, help="how many ideas to show")
@click.option("--max-breakeven", type=float, default=0.60, show_default=True,
              help="reject ideas needing a higher win rate than this to break even")
@click.option("--no-fundamentals", is_flag=True, default=False,
              help="skip the fundamental gates (equity markets only)")
@click.option("--no-journal", is_flag=True, default=False,
              help="do not append this run to output/daily/journal.jsonl")
@click.option("--trendlines", is_flag=True, default=False,
              help="also fit diagonal support/resistance (~27 ms per symbol)")
@click.option("--universe", type=click.Choice(["auto", "config", "source"]), default="auto",
              show_default=True,
              help="auto: use the source's listing when it can enumerate the exchange")
@click.option("--max-symbols", type=int, default=None,
              help="cap the universe built from the source (0 = no cap)")
@click.option("--workers", type=int, default=8, show_default=True,
              help="concurrent symbol fetches (1 = strictly sequential)")
def daily(market, style, config, set_pairs, symbols, data_source, timeframe, top,
          max_breakeven, no_fundamentals, no_journal, trendlines, universe,
          max_symbols, workers) -> None:
    """The daily run: what to look at today, and why not to trust it.

    This is the command to schedule. It composes three things that already exist
    and adds a record:

    1. **Scan** - is there a setup on the last bar of any symbol?
    2. **Rank** - of those, which can actually be taken at your configured fees and
       slippage? Ranked by cost-adjusted expectancy, never by reward:risk, because
       R:R can be inflated by shrinking the stop into the noise.
    3. **Gate on fundamentals** - is this a company worth owning while the setup
       plays out, and does it report earnings before the stop would matter?

    Then it appends one line to ``output/daily/journal.jsonl``. That is the point of
    running it daily rather than once: a recommendation you cannot look back at is
    unfalsifiable, so nothing is ever checked and nothing is ever learned. Come back
    later and score it with ``tvlab review``, which replays each journaled suggestion
    against the bars that followed and reports what it did in R.

    Writing the journal and scoring it are deliberately separate commands. This one
    runs every morning whether or not there is anything to score; ``review`` only
    becomes useful once enough bars have printed for the ideas to have resolved, and
    it says so rather than reporting a rate over one suggestion.

    \b
    What this is NOT
    ----------------
    Not advice, and not a claim that these names will go up. The strategy behind
    this ranking is NOT VALIDATED on its default configuration - it was not
    distinguishable from random entry in the study that produced that verdict - and
    that fact is printed above every shortlist rather than buried below it. The
    fundamental thresholds are risk controls that have never been backtested; they
    veto, they do not score.

    \b
    Exit codes
    ----------
    0  a shortlist was produced, or the market was observed and nothing qualified
    2  every symbol failed to load - a data failure, not a market verdict

    The distinction matters because the two have opposite remedies. "Nothing
    qualifies today" means wait; "we could not look" means fix the data route. An
    outage rendered as a quiet market sends you away believing a trading signal
    that never existed.
    """
    from .data.fundamentals import FUNDAMENTAL_MARKETS, fetch_fundamentals
    from .data.store import DataStore
    from .pipeline import build_strategy
    from .screener import SCAN_BARS, scan_universe
    from .screener.daily import NOTE_NO_GATE, append_journal, build_briefing

    cfg = _cfg(market, style, config, set_pairs, data_source)
    tf = timeframe or cfg.timeframe.execution
    syms, universe_note = _resolve_universe(cfg, symbols, universe, max_symbols)
    mkt = cfg.universe.market

    store = DataStore(cfg)
    strat = build_strategy(cfg)
    rows, errors = scan_universe(store, cfg, syms, strat=strat, timeframe=tf,
                                 bars=SCAN_BARS, with_trendlines=trendlines,
                                 workers=workers)

    # ---- fundamentals: guarded, because this is the only step that needs a route
    # to TradingView, and its absence must be visible rather than silent.
    snaps: Optional[Dict[str, Any]] = None
    fund_error: Optional[str] = None
    want_fundamentals = (cfg.fundamentals.enabled and not no_fundamentals
                         and mkt in FUNDAMENTAL_MARKETS)
    if cfg.fundamentals.enabled and mkt not in FUNDAMENTAL_MARKETS:
        fund_error = (f"market '{mkt}' has no earnings, book value or analyst "
                      f"coverage, so there is nothing to gate on")
    elif want_fundamentals and rows:
        try:
            snaps = fetch_fundamentals([r.symbol for r in rows], market=mkt,
                                       max_symbols=max(len(rows), 200),
                                       extra_fields=cfg.fundamentals.extra_fields)
        except Exception as exc:  # noqa: BLE001 - any failure is a coverage fact
            fund_error = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"

    b = build_briefing(rows, errors, cfg, snaps=snaps,
                       study=_measured_win_rate(cfg, strat.name),
                       max_breakeven=max_breakeven, top=top,
                       fundamentals_error=fund_error)

    console.print(f"\n[bold]Daily briefing[/bold] - {b.as_of}  "
                  f"[dim]{mkt} / {b.style} / {b.strategy} / {tf}[/dim]")
    console.print(f"  [dim]universe: {universe_note}[/dim]")

    # The advisory precedes the shortlist, always. Ranking candidates without
    # carrying the validation verdict forward would launder an unvalidated
    # strategy into something that reads as advice.
    colour = "green" if b.is_validated else ("red" if b.study_verdict else "yellow")
    console.print(f"  [{colour}]{b.advisory_line}[/{colour}]")

    console.print(f"  scanned {b.symbols_scanned} symbol(s)  ·  {b.signals_found} live "
                  f"signal(s)  ·  {len(b.rows)} on the shortlist  ·  "
                  f"{len(b.rejected_technical)} rejected on cost  ·  "
                  f"{len(b.rejected_fundamental)} rejected or unrated on fundamentals"
                  + (f"  ·  {len(b.shorts_skipped)} short(s) dropped "
                     f"(allow_short=false)" if b.shorts_skipped else ""))
    if b.data_errors:
        console.print(f"  [yellow]{len(b.data_errors)} symbol(s) failed to load - the "
                      f"shortlist covers the rest[/yellow]")

    # ---- fundamental coverage, stated whether it ran or not
    if want_fundamentals and snaps is not None:
        cov = b.fundamental_coverage or {}
        mf = cov.get("missing_fields") or {}
        got = cov.get("symbols", 0)
        asked = cov.get("requested")
        # Both parts of this line are absent unless they are true: "gated" only exists
        # when a gate ran, so a configuration with no thresholds set cannot report 0
        # gated candidates and blame the technical side for it.
        gated = cov.get("gated")
        # "returned" used to be counted over the gated candidates, so a quiet day - no
        # setup, nothing to gate - printed "0 symbol(s) returned" over a full set of
        # snapshots. Say how many of how many arrived, then how many reached a gate.
        fetched = (f"{got} of {asked}" if asked else f"{got}") + " symbol(s) fetched"
        console.print(f"  fundamentals: {fetched}, "
                      f"{cov.get('complete', 0)} complete, {cov.get('partial', 0)} partial"
                      + (f"  ·  {gated} gated" if gated is not None else ""))
        if got and gated == 0:
            console.print("  [dim]no candidate reached the gates: no setup survived the "
                          "technical and cost tests, so this is fetch coverage, "
                          "not a fundamental verdict[/dim]")
        elif gated is None and NOTE_NO_GATE in b.notes:
            # No count and no gate sentence on this line would leave it ambiguous -
            # "why is there no gating here?" - so the journal's own explanation is
            # printed next to it rather than only being findable in the JSON.
            console.print(f"  [dim]{NOTE_NO_GATE}[/dim]")
        if mf:
            worst = ", ".join(f"{k} ({v})" for k, v in list(mf.items())[:4])
            console.print(f"  [dim]fields the endpoint did not report: {worst}"
                          f"{' …' if len(mf) > 4 else ''}[/dim]")
    elif fund_error:
        console.print(f"  [yellow]fundamentals NOT applied: {fund_error}[/yellow]")
        if b.rows:
            console.print("  [yellow]every name below is therefore NOT fundamentally "
                          "screened - including for an earnings release.[/yellow]")

    # ---- the three-way outcome
    if b.outcome == "data_failure":
        console.print("\n[bold red]Nothing was scanned - this is a data failure, not a "
                      "market verdict.[/bold red]")
        for sym, err in list(b.data_errors.items())[:5]:
            console.print(f"    [red]{sym:<14}[/red] [dim]{err}[/dim]")
        if len(b.data_errors) > 5:
            console.print(f"    [dim]... and {len(b.data_errors) - 5} more[/dim]")
        src_flag = f"--data-source {data_source} " if data_source else ""
        console.print("\n  [yellow]No briefing is possible until bars load. Check the data "
                      "route, then retry:[/yellow]")
        console.print(f"    [dim]tvlab data --market {mkt} --style {b.style} "
                      f"{src_flag}--limit 50[/dim]")
        raise SystemExit(2)

    if not b.rows:
        console.print("\n[bold yellow]Nothing qualifies today.[/bold yellow]")
        console.print(f"  {b.outcome_detail}")
        for rej in b.rejected_technical[:top]:
            console.print(f"    [dim]{rej['symbol']:<12} {rej['side']:<5} R:R {rej['rr']:.2f}"
                          f"  - {'; '.join(rej['reasons'])}[/dim]")
        for rej in b.rejected_fundamental[:top]:
            console.print(f"    [dim]{rej['symbol']:<12} {rej['status']:<8}"
                          f"  - {rej['detail']}[/dim]")
        console.print("\n  [dim]This is the normal state. A setup requiring bias + sweep +"
                      " confirmation should not fire often, and an idea whose stop is so"
                      " tight that costs eat the reward is untradeable, not merely worse."
                      " Come back tomorrow - that is what the journal is for.[/dim]")
        if not no_journal:
            jp = append_journal(b, REPO_ROOT / cfg.output.dir)
            console.print(f"  [dim]journaled: {jp}[/dim]")
        return

    # ---- the shortlist
    t = Table(title=f"{b.as_of} shortlist - ranked by quality after costs")
    for col, just in (("#", "right"), ("symbol", "left"), ("side", "left"), ("R:R", "right"),
                      ("stop %", "right"), ("cost R", "right"), ("breakeven", "right"),
                      ("score", "right"), ("sector", "left"), ("mkt cap", "right"),
                      ("P/E", "right"), ("ROE", "right"), ("earnings", "right"),
                      ("fundamentals", "left")):
        t.add_column(col, justify=just)

    for i, r in enumerate(b.rows, 1):
        be = r.breakeven_win_rate
        be_colour = "green" if be < 0.30 else ("yellow" if be < 0.45 else "red")
        fstat = r.fundamental_status or ("not screened" if fund_error else "-")
        fcolour = {"approved": "green", "unrated": "yellow"}.get(fstat, "dim")
        d2e = "-" if r.days_to_earnings is None else f"{r.days_to_earnings}d"
        if r.days_to_earnings is not None and r.days_to_earnings <= 14:
            d2e = f"[yellow]{d2e}[/yellow]"
        t.add_row(
            str(i), r.symbol, r.side, f"{r.rr:.2f}", f"{r.risk_pct * 100:.2f}",
            f"{r.cost_in_r:.2f}" if np.isfinite(r.cost_in_r) else "inf",
            f"[{be_colour}]{be * 100:.1f}%[/]", f"{r.quality_score:.3f}",
            (r.sector or "-")[:14],
            _mcap(r.market_cap, r.symbol),
            "-" if r.pe_ttm is None else f"{r.pe_ttm:.1f}",
            "-" if r.roe is None else f"{r.roe * 100:.1f}%",
            d2e, f"[{fcolour}]{fstat}[/]",
        )
    console.print(t)

    best = b.rows[0]
    console.print(f"\n[bold]Top of the list: {best.symbol} {best.side}[/bold]  "
                  f"entry ~{best.last:,.4g}  stop {best.stop:,.4g} "
                  f"({best.risk_pct * 100:.2f}%)"
                  + (f"  target {best.target:,.4g}" if best.target else ""))
    for r_ in best.reasons:
        console.print(f"  [green]+[/green] {r_}")
    for w in best.warnings:
        console.print(f"  [yellow]![/yellow] {w}")
    if best.fundamental_detail:
        console.print(f"  [dim]fundamentals: {best.fundamental_detail}[/dim]")
    console.print(f"  [dim]position size if taken: risk_per_trade "
                  f"{cfg.risk.risk_per_trade * 100:.2f}% of equity / stop "
                  f"{best.risk_pct * 100:.2f}% = "
                  f"{cfg.risk.risk_per_trade / best.risk_pct * 100:.1f}% of equity notional, "
                  f"capped at {cfg.risk.max_position_pct * 100:.0f}%.[/dim]")

    if b.rejected_fundamental:
        console.print(f"\n[dim]Screened out on fundamentals "
                      f"({len(b.rejected_fundamental)}):[/dim]")
        for rej in b.rejected_fundamental[:top]:
            console.print(f"  [dim]{rej['symbol']:<14} {rej['status']:<8} - "
                          f"{rej['detail']}[/dim]")
    if b.rejected_technical:
        console.print(f"\n[dim]Rejected on cost ({len(b.rejected_technical)}):[/dim]")
        for rej in b.rejected_technical[:top]:
            console.print(f"  [dim]{rej['symbol']:<14} {rej['side']:<5} R:R "
                          f"{rej['rr']:.2f}  breakeven "
                          f"{rej['breakeven_win_rate'] * 100:.0f}%  - "
                          f"{'; '.join(rej['reasons'])}[/dim]")

    if not no_journal:
        jp = append_journal(b, REPO_ROOT / cfg.output.dir)
        console.print(f"\n[dim]journaled: {jp}[/dim]")
        console.print("  [dim]a recommendation you cannot look back at is unfalsifiable. "
                      "Once enough bars have printed, score it:[/dim]")
        console.print(f"    [dim]tvlab review --market {mkt} --style {b.style}[/dim]")


def _mcap(v: Optional[float], symbol: str) -> str:
    """Market cap in the listing currency, abbreviated.

    A bare number here is unreadable (5000000000000) and a USD-normalised one would
    be a claim about an exchange rate this function has not seen, so it is scaled
    and left in the currency the scanner reported.
    """
    if v is None or not np.isfinite(v):
        return "-"
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if abs(v) >= div:
            return f"{v / div:,.1f}{suf}"
    return f"{v:,.0f}"


# ---------------------------------------------------------------------- review
@cli.command(name="review")
@click.option("--market", default=None)
@click.option("--style", default=None)
@click.option("--config", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--set", "set_pairs", multiple=True, metavar="KEY=VALUE")
@click.option("--data-source", default=None,
              help="synthetic | csv | ccxt | yfinance | tvscreener | nse | yahoo_chart | "
                      "nse_delivery")
@click.option("--timeframe", default=None,
              help="replay every run at this timeframe instead of the one it recorded")
@click.option("--horizon", type=int, default=90, show_default=True,
              help="bars to give each idea before marking it to market")
@click.option("--entry-tolerance", type=float, default=0.005, show_default=True,
              metavar="FRACTION",
              help="how far the fetched bars may miss the journaled entry price "
                   "before the idea is unscorable rather than scored")
@click.option("--days", type=int, default=None,
              help="review only the most recent N journal runs")
@click.option("--top", type=int, default=40, show_default=True,
              help="how many scored rows to print")
@click.option("--json", "as_json", is_flag=True, default=False,
              help="emit the summary as JSON instead of a table")
def review_journal(market, style, config, set_pairs, data_source, timeframe,
                   horizon, entry_tolerance, days, top, as_json) -> None:
    """Score the journal: what the daily shortlists actually did.

    ``tvlab daily`` appends every shortlist to ``output/daily/journal.jsonl``. This
    command replays each of those suggestions against the bars that followed it and
    reports what happened, in R - the same unit the suggestion was quoted in.

    Each idea becomes one of five things, and the distinction is the point:

    \b
    take_profit   the target was reached
    stop_loss     the stop was reached
    time_exit     the horizon elapsed with neither level touched, marked to market
    open          not enough bars yet - still running, counted as neither win nor loss
    unscorable    no prices, no stop, or the prices fetched are not the ones this idea
                  was based on

    Counting an idea that is still running as a loss, or one that could not be priced
    as a failure, is how a review turns into a number that flatters or damns the
    strategy for reasons that have nothing to do with it.

    \b
    What the numbers mean
    ---------------------
    ``win rate`` is reported against the breakeven implied by the *realised* payoff,
    not the one quoted when the idea was suggested. A shortlist promising 3:1 needs a
    28% win rate; the same shortlist whose winners time-exit at +0.5R needs 55%. If
    winners stopped paying what was promised, the summary says so explicitly rather
    than passing a losing book.

    ``expectancy`` is the bottom line: mean R per suggestion after costs. It assumes
    nothing about the shape of the payoff, so it stays meaningful when the win rate
    does not.

    \b
    On synthetic data
    -----------------
    The default source generates a fixed 4000-bar window ending years in the past.
    Every suggestion is made on its final bar, so there is no future to replay and
    every idea comes back ``open`` or ``unscorable``. That is the honest answer: a
    generator with no bars after today cannot be reviewed, and a win rate computed
    against it would measure the generator, not a market. Run this against a live or
    CSV source that has actually accumulated history since you started journaling.

    \b
    Exit codes
    ----------
    0  the journal was read and scored, including when nothing could be scored
    2  no prices could be fetched for any symbol - a data failure, not a verdict
    """
    from .data.store import DataStore
    from .screener import SCAN_BARS
    from .screener.daily import journal_path, read_journal
    from .screener.review import review as score_journal, store_fetcher

    cfg = _cfg(market, style, config, set_pairs, data_source)
    out_dir = REPO_ROOT / cfg.output.dir
    jp = journal_path(out_dir)
    # `cfg.style` is None unless a style was named, and printing a suggested command
    # containing "--style None" hands the user something they cannot paste. Same
    # convention as `daily.py` and the other commands.
    style_name = cfg.style or style or "default"

    entries = list(reversed(read_journal(out_dir, limit=days or 10_000_000)))
    if not entries:
        console.print(f"\n[bold]Nothing to review yet.[/bold]")
        console.print(f"  [dim]no journal at {jp}[/dim]")
        console.print("\n  Run the daily briefing first - it is what writes the journal:")
        console.print(f"    [dim]tvlab daily --market {cfg.universe.market} "
                      f"--style {style_name}[/dim]")
        console.print("  [dim]Then come back after enough bars have printed for the ideas "
                      "to have resolved. A review run the same morning it was suggested "
                      "has nothing to say.[/dim]")
        return

    # Each run carries the timeframe it was made under. Honouring it matters because
    # the journal accumulates across config changes, and silently changing the
    # timeframe would change what "90 bars" means.
    for run in entries:
        if timeframe:
            run["timeframe"] = timeframe
        elif not run.get("timeframe"):
            run["timeframe"] = cfg.timeframe.execution

    store = DataStore(cfg)
    fetch_errors: List[str] = []
    no_future: Dict[str, str] = {}

    # The anchoring lives in screener.review.store_fetcher rather than here, because
    # GET /api/review needs identical logic and two copies of price anchoring is how a
    # terminal and a browser end up reporting different outcomes for the same journal.
    fetch = store_fetcher(store, scan_bars=SCAN_BARS, errors=fetch_errors,
                          no_future=no_future)

    summary = score_journal(entries, fetch, horizon_bars=horizon,
                            provenance=cfg.data.source,
                            entry_tolerance=entry_tolerance,
                            as_of=datetime.now(timezone.utc).date().isoformat())

    if as_json:
        console.print_json(json.dumps(summary.to_dict(), default=str))
        return

    n_runs = len(entries)
    console.print(f"\n[bold]Journal review[/bold] - {summary.as_of}  "
                  f"[dim]{cfg.universe.market} / {style_name} / source "
                  f"{cfg.data.source}[/dim]")
    console.print(f"  {n_runs} run(s) since {entries[0].get('as_of')}  ·  "
                  f"{summary.n_suggestions} suggestion(s)  ·  horizon {horizon} bars  ·  "
                  f"entry tolerance {entry_tolerance * 100:.2f}%")
    console.print(f"  [bold]{summary.coverage}[/bold]")

    if cfg.data.source == "synthetic":
        # Two different facts, and only the second is always true. Whether the
        # generated window happens to contain bars after a given suggestion depends on
        # the date the suggestion was journaled under, so asserting "there are no bars
        # after any suggestion" would be a claim this code has not checked - the same
        # class of unbacked assertion the rest of this repo keeps retracting.
        nothing_scored = summary.n_scored == 0
        if nothing_scored:
            console.print("\n  [yellow]Synthetic source: the generated window has no bars "
                          "after these suggestions, so nothing could be scored. A "
                          "generator that ends before the journal does cannot be "
                          "reviewed.[/yellow]")
            if no_future:
                sym, why = next(iter(no_future.items()))
                console.print(f"  [dim]e.g. {sym}: {why}[/dim]")
        console.print("  [yellow]Synthetic source: any win rate computed here measures "
                      "the data generator, not a market. The bars are reproducible from "
                      "a seed and contain no information about real order flow.[/yellow]")

    if fetch_errors:
        console.print(f"\n  [red]{len(fetch_errors)} fetch failure(s) - these symbols "
                      f"are unscorable, not losing:[/red]")
        for e in fetch_errors[:5]:
            console.print(f"    [red]{e}[/red]")
        if len(fetch_errors) > 5:
            console.print(f"    [dim]... and {len(fetch_errors) - 5} more[/dim]")

    scored = [r for r in summary.rows if r.scored]
    if scored:
        t = Table(title=f"scored suggestions - {len(scored)} of {summary.n_suggestions}")
        for col, just in (("date", "left"), ("symbol", "left"), ("side", "left"),
                          ("entry", "right"), ("exit", "right"), ("outcome", "left"),
                          ("R", "right"), ("net R", "right"), ("bars", "right"),
                          ("max adv", "right"), ("max fav", "right")):
            t.add_column(col, justify=just)
        for r in scored[:top]:
            colour = "green" if r.is_win else "red"
            t.add_row(
                r.as_of, r.symbol, r.side,
                f"{r.entry:,.4g}", f"{r.exit_price:,.4g}",
                f"[{colour}]{r.outcome}[/]",
                f"[{colour}]{r.r_multiple:+.2f}[/]",
                f"[{colour}]{r.net_r:+.2f}[/]",
                str(r.bars_observed),
                f"{r.max_adverse_r:+.2f}", f"{r.max_favourable_r:+.2f}",
            )
        console.print(t)
        if len(scored) > top:
            console.print(f"  [dim]... and {len(scored) - top} more scored rows[/dim]")

    unscored = [r for r in summary.rows if not r.scored and r.outcome != "open"]
    if unscored:
        console.print(f"\n[dim]Unscorable ({len(unscored)}) - excluded from every rate "
                      f"below:[/dim]")
        for r in unscored[:top]:
            console.print(f"  [dim]{r.as_of}  {r.symbol:<14} {r.note}[/dim]")

    if summary.n_open:
        console.print(f"\n[dim]Still open ({summary.n_open}) - not enough bars have "
                      f"printed to judge these yet:[/dim]")
        for r in [r for r in summary.rows if r.outcome == "open"][:top]:
            console.print(f"  [dim]{r.as_of}  {r.symbol:<14} {r.note}[/dim]")

    # ---- the verdict, and the reasons not to read too much into it
    if summary.n_scored == 0:
        console.print("\n[bold yellow]Nothing could be scored.[/bold yellow]")
        console.print("  [dim]No win rate, no expectancy - because there is no outcome "
                      "to measure yet. This is not a verdict on the strategy.[/dim]")
    else:
        console.print(f"\n[bold]Outcome over {summary.n_scored} scored suggestion(s)"
                      f"[/bold]  [dim](of {summary.n_suggestions} journaled)[/dim]")
        for k in ("take_profit", "stop_loss", "time_exit"):
            if summary.by_outcome.get(k):
                console.print(f"  {k:<12} {summary.by_outcome[k]}")

        wr = summary.win_rate or 0.0
        be = summary.realised_breakeven
        if summary.n_wins == 0:
            # A required win rate above 100% is arithmetically what a book with no
            # winners implies, but printing it as a threshold invites the reader to
            # think a slightly better win rate would have passed. Say the fact instead.
            console.print(f"  win rate     [red]0.0%[/] [dim](n={summary.n_scored})"
                          f"[/dim]  [red]not one suggestion reached its target "
                          f"or closed in profit[/red]")
        elif summary.clears_breakeven is None:
            console.print(f"  win rate     [yellow]{wr * 100:.1f}%[/yellow] "
                          f"[dim]- no comparison possible[/dim]")
        else:
            c = "green" if summary.clears_breakeven else "red"
            verb = "clears" if summary.clears_breakeven else "does NOT clear"
            console.print(f"  win rate     [{c}]{wr * 100:.1f}%[/] "
                          f"[dim](n={summary.n_scored})[/]  [{c}]{verb}[/] the "
                          f"{be * 100:.1f}% this payoff requires")

        exp_c = "green" if (summary.expectancy_r or 0) > 0 else "red"
        console.print(f"  expectancy   [{exp_c}]{summary.expectancy_r:+.3f} R[/] per "
                      f"suggestion, after costs")
        console.print(f"  payoff       promised "
                      f"{(summary.quoted_rr or 0):.2f}R:1, realised "
                      f"{(summary.realised_payoff_r or 0):.2f}R:1")
        if summary.payoff_diverged:
            # Divergence has two causes with different meanings, and only one of them
            # is about winners underpaying.
            if summary.n_wins == 0:
                console.print("  [yellow]! there were no winners at all, so the quoted "
                              "breakeven rate has nothing to apply to[/yellow]")
            else:
                console.print("  [yellow]! winners did not pay what was promised, so the "
                              "quoted breakeven rate does not apply to this book[/yellow]")

        console.print(f"\n  [dim]n={summary.n_scored}. A win rate on a handful of "
                      f"suggestions is a description of those suggestions, not an "
                      f"estimate of an edge: the default study behind this ranking "
                      f"measured 31 trades before it was declared NOT VALIDATED. "
                      f"Score this again in a few months.[/dim]")

    if summary.provenance == "synthetic":
        console.print("  [dim]provenance: SYNTHETIC - any number above measures the "
                      "data generator, not a market.[/dim]")

    # A total fetch failure is a data outage and gets the same exit code `daily` uses,
    # because the remedy is the opposite of "wait and see".
    if summary.n_suggestions and summary.n_scored == 0 and summary.n_open == 0 \
            and fetch_errors and not scored:
        raise SystemExit(2)


# ------------------------------------------------------------------------ scan
@cli.command()
@click.option("--market", default=None)
@click.option("--style", default=None)
@click.option("--config", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--set", "set_pairs", multiple=True, metavar="KEY=VALUE")
@click.option("--symbols", default=None)
@click.option("--data-source", default=None,
              type=click.Choice(["synthetic", "csv", "ccxt", "yfinance", "tvscreener",
                                  "nse", "yahoo_chart", "nse_delivery", "dhan"]))
@click.option("--screener", is_flag=True,
              help="build the universe from the TradingView screener first")
@click.option("--timeframe", default=None)
@click.option("--top", type=int, default=20)
@click.option("--trendlines", is_flag=True, default=False,
              help="also fit diagonal support/resistance (~27 ms per symbol)")
@click.option("--universe", type=click.Choice(["auto", "config", "source"]), default="auto",
              show_default=True,
              help="auto: use the source's listing when it can enumerate the exchange")
@click.option("--max-symbols", type=int, default=None,
              help="cap the universe built from the source (0 = no cap)")
@click.option("--workers", type=int, default=8, show_default=True,
              help="concurrent symbol fetches (1 = strictly sequential)")
def scan(market, style, config, set_pairs, symbols, data_source, screener, timeframe, top,
         trendlines, universe, max_symbols, workers) -> None:
    """Screen a universe and report the current setup state per symbol.

    For each symbol this reports the higher-timeframe trend, whether a liquidity
    sweep fired recently, whether price is inside an unmitigated FVG or order
    block, and the resulting signal. It is a *read-out of now*, not a forecast:
    a shortlist to look at, not a list of orders to place.

    The scanning itself lives in :mod:`tvlab.screener`, shared with the
    dashboard's ``/api/scan`` so the two cannot drift apart.
    """
    from .data.store import DataStore
    from .pipeline import build_strategy
    from .screener import rank, scan_universe, summarize

    cfg = _cfg(market, style, config, set_pairs, data_source)
    tf = timeframe or cfg.timeframe.execution

    syms, universe_note = _resolve_universe(cfg, symbols, universe, max_symbols)
    if screener:
        try:
            from .data.tv_screener_source import TvScreenerSource

            src = TvScreenerSource(market=cfg.universe.market)
            syms = src.symbols(min_volume=cfg.universe.min_quote_volume,
                               max_symbols=cfg.universe.max_symbols)
            universe_note = f"{len(syms)} symbol(s) from the TradingView screener"
        except Exception as exc:  # noqa: BLE001
            console.print(f"[yellow]screener unavailable ({exc}); using {universe_note}[/yellow]")

    store = DataStore(cfg)
    strat = build_strategy(cfg)
    # The whole resolved universe is scanned. This used to be `syms[:top * 2]`,
    # which silently truncated the universe to twice the number of table rows the
    # user asked to *display* - so a 502-name market was screened as 40 names and
    # the report still said "0 live signal(s)" as though the market had been read.
    rows, errors = scan_universe(store, cfg, syms, strat=strat, timeframe=tf,
                                 with_trendlines=trendlines, workers=workers)

    console.print(f"[dim]universe: {universe_note}[/dim]")
    t = Table(title=f"Scan - {cfg.strategy.name} on {tf} ({cfg.universe.market})")
    cols = ["symbol", "last", "chg %", "trend", "ADX", "RSI", "ATR %",
            "sweep", "sweep age", "FVG/OB", "signal", "stop", "target", "R:R"]
    if trendlines:
        cols += ["support %", "resist %", "channel %"]
    for col in cols:
        t.add_column(col, justify="left" if col == "symbol" else "right")
    #: padding for the short NO DATA / FAILED rows. Derived from the column count
    #: rather than hardcoded: it was a literal 11, which silently misaligns the
    #: table the moment a column is added.
    pad = len(cols) - 3

    _trend_markup = {1: "[green]UP[/green]", -1: "[red]DOWN[/red]", 0: "flat"}
    _signal_markup = {1: "[green]LONG[/green]", -1: "[red]SHORT[/red]", 0: "-"}

    # Display order is the ranking, truncated to --top; the SCAN itself was over
    # every symbol. Separating "how many rows fit on a terminal" from "how much of
    # the market was examined" is the whole point: the two were the same number.
    ordered = rank(rows, live_only=False, fee_bps=cfg.costs.fee_bps,
                   slippage_bps=cfg.costs.slippage_bps,
                   min_stop_distance_pct=cfg.risk.min_stop_distance_pct)
    shown = ordered[:top] if top and top > 0 else ordered
    for r in shown:
        if r.bars < 2:
            t.add_row(r.symbol, "NO DATA", (r.warnings or [""])[0][:70], *[""] * pad)
            continue
        t.add_row(
            r.symbol, f"{r.last:,.4g}", f"{r.change_pct:+.2f}",
            _trend_markup.get(r.trend, "flat"),
            f"{r.adx:.1f}" if np.isfinite(r.adx) else "-",
            f"{r.rsi:.1f}" if np.isfinite(r.rsi) else "-",
            f"{r.atr_pct:.2f}" if np.isfinite(r.atr_pct) else "-",
            r.sweep or "-",
            f"{r.sweep_age:.0f}" if r.sweep_age is not None else "-",
            r.zones,
            _signal_markup.get(r.signal, "-"),
            f"{r.stop:,.4g}" if r.stop is not None else "-",
            f"{r.target:,.4g}" if r.target is not None else "-",
            f"{r.reward_risk:.2f}" if r.reward_risk is not None else "-",
            *([_pct(r.support_pct), _pct(r.resistance_pct), _pct(r.channel_pct)]
              if trendlines else []),
        )
    for sym, err in errors.items():
        t.add_row(sym, "FAILED", err[:70], *[""] * pad)

    console.print(t)
    if len(shown) < len(rows):
        console.print(f"[dim]showing the {len(shown)} most relevant of {len(rows)} scanned "
                      f"row(s); --top {len(rows)} to see all[/dim]")

    s = summarize(rows, errors)
    console.print(f"\n[bold]{s['live']} live signal(s)[/bold] of {s['scanned']} symbols scanned"
                  + (f" ({s['failed']} failed)" if s["failed"] else "") + ".")
    for r in rank(rows, fee_bps=cfg.costs.fee_bps, slippage_bps=cfg.costs.slippage_bps,
                  min_stop_distance_pct=cfg.risk.min_stop_distance_pct):
        side = "LONG " if r.signal > 0 else "SHORT"
        rr = f"  R:R {r.reward_risk:.2f}" if r.reward_risk is not None else ""
        console.print(f"  {side} {r.symbol}{rr}")
    if s["scanned"] == 0 and s["failed"]:
        # Same trap as `suggest`: "nothing fired" is a claim about the market, and
        # it is only licensed if the market was observed. With every symbol failing
        # there is no observation to report, and the reassuring line below would
        # turn a data outage into a quiet-market verdict.
        console.print("[bold red]  Nothing was scanned - this is a data failure, not a "
                      "market verdict.[/bold red]")
        console.print(f"[red]  All {s['failed']} symbol(s) failed to load; see the FAILED "
                      f"rows above.[/red]")
        console.print(f"  [yellow]Retry once bars load:[/yellow] [dim]tvlab data "
                      f"--market {cfg.universe.market} --data-source {cfg.data.source} "
                      f"--limit 50[/dim]")
        raise SystemExit(2)
    if not s["live"]:
        console.print("  No symbol satisfies bias + sweep + confirmation right now. "
                      "That is the normal state - this setup should not fire often."
                      + (f" (based on {s['scanned']} of {s['scanned'] + s['failed']} "
                         f"symbols - the rest failed to load)" if s["failed"] else ""))
    if s["failed"]:
        console.print(f"[yellow]  {s['failed']} symbol(s) could not be scanned; "
                      f"see the FAILED rows above.[/yellow]")


# -------------------------------------------------------------------- backtest
@cli.command()
@click.option("--market", default=None)
@click.option("--style", default=None)
@click.option("--config", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--set", "set_pairs", multiple=True, metavar="KEY=VALUE")
@click.option("--symbols", default=None)
@click.option("--strategy", "strategy_name", default=None)
@click.option("--data-source", default=None,
              type=click.Choice(["synthetic", "csv", "ccxt", "yfinance", "tvscreener",
                                  "nse", "yahoo_chart", "nse_delivery", "dhan"]))
@click.option("--timeframe", default=None)
@click.option("--limit", type=int, default=None)
@click.option("--out", type=click.Path(path_type=Path), default=None)
def backtest(market, style, config, set_pairs, symbols, strategy_name, data_source,
             timeframe, limit, out) -> None:
    """Single-pass backtest across the universe (no walk-forward, no nulls)."""
    from .backtest.metrics import format_metrics
    from .data.store import DataStore
    from .pipeline import run_study
    from .report import write_report

    cfg = _cfg(market, style, config, set_pairs, data_source)
    if strategy_name:
        cfg = cfg.merge({"strategy.name": strategy_name})
    if timeframe:
        cfg = cfg.merge({"timeframe.execution": timeframe})
    if limit:
        cfg = cfg.merge({"data.synthetic_bars": limit})

    store = DataStore(cfg)
    study = run_study(cfg, symbols=_symbols_arg(cfg, symbols), store=store)

    console.print(f"\n[bold]{study.strategy_name}[/bold] on {cfg.universe.market} "
                  f"{cfg.timeframe.execution} - {len(study.symbols)} symbols\n")
    console.print(format_metrics(study.portfolio_metrics or {}))
    console.print()

    t = Table(title="Per symbol")
    for col in ("symbol", "return %", "maxDD %", "sharpe", "trades", "win %", "PF", "avg R"):
        t.add_column(col, justify="left" if col == "symbol" else "right")
    for _, row in study.per_symbol.iterrows():
        t.add_row(str(row["symbol"]), _f(row["return_pct"]), _f(row["max_dd_pct"]),
                  _f(row["sharpe"]), str(int(row["trades"] or 0)),
                  _f((row["win_rate"] or 0) * 100), _f(row["profit_factor"]), _f(row["avg_r"], 3))
    console.print(t)

    if study.benchmark:
        bm = study.benchmark["metrics"]
        console.print(f"\nbenchmark buy&hold {study.benchmark['symbol']}: "
                      f"{bm.get('total_return_pct', float('nan')):.2f}% return, "
                      f"{bm.get('max_drawdown_pct', float('nan')):.2f}% DD")

    if out:
        paths = write_report(study, Path(out), data_provenance="backtest command (no validation)")
        console.print(f"\nreport -> {paths['markdown']}")


# ----------------------------------------------------------------------- study
@cli.command()
@click.option("--market", default=None)
@click.option("--style", default=None)
@click.option("--config", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--set", "set_pairs", multiple=True, metavar="KEY=VALUE")
@click.option("--symbols", default=None)
@click.option("--strategy", "strategy_name", default=None)
@click.option("--data-source", default=None,
              type=click.Choice(["synthetic", "csv", "ccxt", "yfinance", "tvscreener",
                                  "nse", "yahoo_chart", "nse_delivery", "dhan"]))
@click.option("--out", type=click.Path(path_type=Path), default=None)
@click.option("--no-walk-forward", is_flag=True)
@click.option("--no-monte-carlo", is_flag=True)
@click.option("--no-nulls", is_flag=True, help="skip the permutation/random-entry tests")
@click.option("--no-costs", is_flag=True, help="skip the cost-sensitivity sweep")
@click.option("--recovery", is_flag=True, help="also run the pattern-recovery test")
@click.option("--xval", is_flag=True, help="cross-check SMC vs the vendored reference")
@click.option("--sims", type=int, default=None, help="Monte Carlo simulations")
@click.option("--allocation", type=click.Choice(["equal", "inverse_vol"]), default="equal",
              help="how capital is split across symbols before the curves are combined")
def study(market, style, config, set_pairs, symbols, strategy_name, data_source, out,
          no_walk_forward, no_monte_carlo, no_nulls, no_costs, recovery, xval, sims,
          allocation) -> None:
    """The full run: backtest + walk-forward + Monte Carlo + validity checks + report."""
    from .backtest.metrics import format_metrics
    from .study import run_full_study

    cfg = _cfg(market, style, config, set_pairs, data_source)
    if strategy_name:
        # --strategy was accepted but never applied, so `study --strategy orb`
        # silently ran the configured default. Merging here also rebuilds
        # params_for, so the new strategy starts from its own defaults.
        cfg = cfg.merge({"strategy.name": strategy_name})
    if out is None:
        out = Path(cfg.output.dir) / f"{cfg.strategy.name}_{cfg.universe.market}_{cfg.timeframe.execution}"

    _print_market_clock(cfg)

    with console.status("running full study (backtest, walk-forward, Monte Carlo, null tests)..."):
        full = run_full_study(
            cfg, symbols=_symbols_arg(cfg, symbols), out_dir=Path(out),
            source=data_source,
            do_walk_forward=False if no_walk_forward else None,
            do_monte_carlo=False if no_monte_carlo else None,
            do_nulls=not no_nulls, do_cost_sensitivity=not no_costs,
            do_recovery=recovery, do_cross_validation=xval, n_sims=sims,
            allocation_scheme=allocation,
        )

    v = full.verdict()
    colour = {"PASSES ON THIS DATA": "green", "PARTIAL": "yellow",
              "NOT VALIDATED": "red"}.get(v["verdict"], "white")
    console.print(f"\n[bold {colour}]VERDICT: {v['verdict']}[/bold {colour}]")
    console.print(v["headline"])
    console.print()

    t = Table(title="Validity checks")
    t.add_column("#", justify="right")
    t.add_column("Check")
    t.add_column("Result", justify="center")
    t.add_column("Detail")
    for i, c in enumerate(v["checks"], 1):
        mark = "[green]PASS[/green]" if c["passed"] else (
            "[red]FAIL[/red]" if c["passed"] is False else "n/a")
        t.add_row(str(i), c["check"], mark, c["detail"])
    console.print(t)

    console.print("\n[bold]Portfolio results[/bold]")
    console.print(format_metrics(full.study.portfolio_metrics or {}))

    if full.walk_forward is not None:
        ws = full.walk_forward.summary()
        console.print("\n[bold]Walk-forward (out of sample)[/bold]")
        console.print(f"  windows profitable   {ws['windows_profitable']}/{ws['n_windows']}")
        console.print(f"  OOS return           {ws['oos_return_pct']:.2f}%")
        console.print(f"  OOS max drawdown     {ws['oos_max_dd_pct']:.2f}%")
        console.print(f"  OOS Sharpe           {ws['oos_sharpe']:.2f}")
        console.print(f"  OOS profit factor    {ws['oos_profit_factor']:.2f}")
        console.print(f"  total trials         {ws['total_trials']}")

    if full.monte_carlo is not None:
        ms = full.monte_carlo.summary()
        if "error" not in ms:
            console.print("\n[bold]Monte Carlo[/bold]")
            console.print(f"  P(final return < 0)  {ms['prob_loss']:.1%}")
            console.print(f"  median final return  {ms['final_return_pct']['median']:.2f}%")
            console.print(f"  95th pct max DD      {ms['max_drawdown_pct']['p95']:.2f}%")
            for k, val in ms["ruin_probabilities"].items():
                console.print(f"  P({k.replace('dd_exceeds_','DD >= ').replace('pct','%')})"
                              f"{'':<6}{val:.1%}")

    if full.nulls:
        console.print("\n[bold]Null tests[/bold]")
        for k, d in full.nulls.items():
            if not isinstance(d, dict):
                continue
            pv = d.get("p_value", float("nan"))
            console.print(f"  {k:<20} p={pv:.3f}  actual={d.get('actual', float('nan')):.2f} "
                          f"null_mean={d.get('null_mean', float('nan')):.2f}  -> {d.get('verdict')}")

    console.print(f"\n[bold]Report:[/bold] {full.outputs.get('markdown', '(not written)')}")
    for k, p in full.outputs.items():
        if k != "markdown":
            console.print(f"  {k:<12} {p}")
    console.print(f"\ntimings: " + ", ".join(f"{k}={v_:.1f}s" for k, v_ in full.timings.items()))


# --------------------------------------------------------------------- compare
@cli.command()
@click.option("--market", default=None)
@click.option("--style", default=None)
@click.option("--config", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--set", "set_pairs", multiple=True, metavar="KEY=VALUE")
@click.option("--symbols", default=None)
@click.option("--data-source", default=None,
              type=click.Choice(["synthetic", "csv", "ccxt", "yfinance", "tvscreener",
                                  "nse", "yahoo_chart", "nse_delivery", "dhan"]))
@click.option("--strategies", default=None,
              help="comma-separated; default is all registered")
def compare(market, style, config, set_pairs, symbols, data_source, strategies) -> None:
    """Run every strategy on the same data and rank them.

    Always include the baselines. If your new setup cannot beat buy-and-hold and
    a Donchian breakout on the same sample, it is not a setup.
    """
    from .data.store import DataStore
    from .pipeline import run_study
    from .strategy import available

    cfg = _cfg(market, style, config, set_pairs, data_source)
    names = ([s.strip() for s in strategies.split(",")] if strategies
             else available())
    store = DataStore(cfg)
    syms = _symbols_arg(cfg, symbols)

    rows = []
    for name in names:
        try:
            c = cfg.merge({"strategy.name": name})
            st = run_study(c, symbols=syms, store=store, with_benchmark=False)
            m = st.portfolio_metrics or {}
            rows.append({
                "strategy": name,
                "return_pct": m.get("total_return_pct"),
                "cagr_pct": m.get("cagr_pct"),
                "max_dd_pct": m.get("max_drawdown_pct"),
                "sharpe": m.get("sharpe"),
                "sortino": m.get("sortino"),
                "calmar": m.get("calmar"),
                "trades": m.get("n_trades"),
                "win_rate": m.get("win_rate"),
                "profit_factor": m.get("profit_factor"),
                "avg_r": m.get("avg_r"),
                "dsr": (m.get("deflated_sharpe") or {}).get("dsr"),
                "long/short": f"{m.get('long_trades', 0)}/{m.get('short_trades', 0)}",
            })
        except Exception as exc:  # noqa: BLE001
            rows.append({"strategy": name, "return_pct": None,
                         "error": f"{type(exc).__name__}: {exc}"})

    df = pd.DataFrame(rows)
    if "sharpe" in df:
        df = df.sort_values("sharpe", ascending=False, na_position="last")

    t = Table(title=f"Strategy comparison - {cfg.universe.market} {cfg.timeframe.execution}, "
                    f"{len(syms)} symbols")
    for col in df.columns:
        t.add_column(str(col), justify="left" if col in ("strategy", "long/short") else "right")
    for _, row in df.iterrows():
        t.add_row(*[_cell(row[c]) for c in df.columns])
    console.print(t)
    console.print("\nRead this table with the cost-sensitivity and null tests, not alone. "
                  "On synthetic data a trend-follower wins by construction.")


# -------------------------------------------------------------------- variants
@cli.command()
@click.option("--market", default=None)
@click.option("--style", default=None)
@click.option("--config", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--set", "set_pairs", multiple=True, metavar="KEY=VALUE")
@click.option("--symbols", default=None)
@click.option("--data-source", default=None,
              type=click.Choice(["synthetic", "csv", "ccxt", "yfinance", "tvscreener",
                                  "nse", "yahoo_chart", "nse_delivery", "dhan"]))
@click.option("--preset", type=click.Choice(["orb"]), default="orb", show_default=True,
              help="built-in variant suite to evaluate")
@click.option("--walk-forward", is_flag=True, help="also score primary symbol OOS walk-forward")
@click.option("--out", type=click.Path(path_type=Path), default=None,
              help="optional CSV path to save the variant comparison table")
def variants(market, style, config, set_pairs, symbols, data_source, preset,
             walk_forward, out) -> None:
    """Run controlled strategy variants on identical data with DSR trial correction."""
    from .data.base import market_session
    from .variants import orb_improvement_variants, run_variants

    cfg = _cfg(market, style, config, set_pairs, data_source)
    syms = _symbols_arg(cfg, symbols)
    sess_tz, exit_tod = market_session(cfg.universe.market)
    specs = (orb_improvement_variants(session_tz=sess_tz, exit_tod=exit_tod)
             if preset == "orb" else [])

    with console.status(f"running {len(specs)} {preset} variants across {len(syms)} symbol(s)..."):
        df = run_variants(cfg, specs, symbols=syms, source=data_source,
                          use_walk_forward=walk_forward)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    display_cols = [c for c in df.columns if c != "description"]
    # A variant table is one label plus a dozen numbers. Diagnostics go first,
    # then the derived ratios, then the deltas; trades and fees survive longest
    # because a return nobody paid for is not a return. Ties drop right to left.
    drop_rank = {
        "wf_windows": 4, "oos_return_pct": 4, "trials": 4, "error": 4,
        "delta_pf": 3, "profit_factor": 3, "avg_r": 3, "win_rate": 3,
        "delta_sharpe": 2, "delta_ret_pct": 2,
        "max_dd_pct": 1, "dsr": 1,
    }
    _print_fitted(
        f"Variant study ({preset}) - {cfg.universe.market} {cfg.timeframe.execution} "
        f"[{len(specs)} trials]",
        [(str(c), "left" if c in ("variant", "wf_windows", "error") else "right",
          drop_rank.get(str(c), 0)) for c in display_cols],
        [[_cell(row[c]) for c in display_cols] for _, row in df.iterrows()],
        hint="`--out FILE` writes every column",
    )
    console.print("\n[dim]All DSR values are penalized for the full variant trial count "
                  f"(N={len(specs)}). Keep only variants that improve OOS / DSR in isolation.[/dim]")


# --------------------------------------------------------------------- options
@cli.group("options", invoke_without_command=True)
@click.option("--market", default="indian_equities", show_default=True)
@click.option("--style", default="intraday", show_default=True)
@click.option("--config", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--set", "set_pairs", multiple=True, metavar="KEY=VALUE")
@click.option("--symbols", default=None)
@click.option("--strategy", "strategy_name", default="orb", show_default=True)
@click.option("--data-source", default=None,
              type=click.Choice(["synthetic", "csv", "ccxt", "yfinance", "tvscreener",
                                  "nse", "yahoo_chart", "nse_delivery", "dhan"]))
@click.option("--max-chase", type=float, default=0.75, show_default=True,
              help="ORB breakout chase cap as multiple of opening range width (0 disables)")
@click.option("--stop-mode", default="midpoint_on_wide", show_default=True,
              type=click.Choice(["opposite", "midpoint", "midpoint_on_wide"]),
              help="ORB underlying stop mode (midpoint cuts failed breakouts earlier)")
@click.option("--no-htf", is_flag=True, help="disable daily HTF trend alignment on ORB")
@click.option("--risk-pct", type=float, default=0.02, show_default=True,
              help="fraction of capital risked per option trade")
@click.option("--capital", type=float, default=500_000.0, show_default=True,
              help="initial account capital in INR for rupee-cost & CAGR sweeps")
@click.option("--include-delivery", is_flag=True,
              help="attach NSE delivery % so delivery-filtered sweeps activate")
@click.option("--out", type=click.Path(path_type=Path), default=None,
              help="optional CSV path to save the option sweep table")
@click.option("--premium-grid", is_flag=True,
              help="run the 3x3 premium stop/target grid as 9 separate trials")
@click.option("--walk-forward", "walk_forward", is_flag=True,
              help="score each config on stitched out-of-sample windows instead of the full sample")
@click.option("--config-name", default=None,
              help="with --walk-forward, run only this sweep config (single-hypothesis check)")
@click.pass_context
def options_cmd(ctx, market, style, config, set_pairs, symbols, strategy_name,
                data_source, max_chase, stop_mode, no_htf, risk_pct, capital,
                include_delivery, premium_grid, walk_forward, config_name, out) -> None:
    """Black-Scholes option-buying sweep and live CE/PE scanner."""
    if ctx.invoked_subcommand is not None:
        return
    from .backtest.options_sim import default_option_sweep, run_option_study

    cfg = _cfg(market, style, config, set_pairs, data_source)
    overrides: Dict[str, Any] = {
        "backtest.initial_capital": capital,
        "risk.risk_per_trade": risk_pct,
    }
    if strategy_name:
        overrides["strategy.name"] = strategy_name
        if strategy_name == "orb" and cfg.universe.market == "indian_equities":
            overrides.setdefault("strategy.params.session_tz", "Asia/Kolkata")
            overrides.setdefault("strategy.params.min_range_pct", 0.005)
            overrides.setdefault("strategy.params.max_entry_tod", "11:30")
            overrides.setdefault("strategy.params.stop_mode", stop_mode)
            overrides.setdefault("strategy.params.use_bias", not no_htf)
            if max_chase > 0:
                overrides.setdefault("strategy.params.max_chase_ratio", max_chase)
    cfg = cfg.merge(overrides)
    syms = _symbols_arg(cfg, symbols)

    from .backtest.options_sim import premium_exit_grid

    pool = premium_exit_grid() if premium_grid else default_option_sweep()
    configs = pool
    if config_name:
        configs = [c for c in pool if c.name == config_name]
        if not configs:
            raise click.BadParameter(
                f"no option config named {config_name!r}; available: "
                + ", ".join(c.name for c in pool),
                param_hint="--config-name",
            )

    mode = "walk-forward OOS" if walk_forward else "in-sample sweep"
    with console.status(f"running option {mode} on {len(syms)} symbol(s)..."):
        if walk_forward:
            from .backtest.walkforward import run_option_walk_forward_study

            df = run_option_walk_forward_study(
                cfg, symbols=syms, source=data_source, configs=configs,
                include_delivery=include_delivery,
            )
        else:
            df = run_option_study(cfg, symbols=syms, source=data_source,
                                  include_delivery=include_delivery, configs=configs)

    if df.empty:
        console.print("[yellow]No option config produced a usable curve; nothing to show.[/yellow]")
        return

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    title_prefix = "Option walk-forward OOS" if walk_forward else "Option buying sweep"
    t = Table(title=f"{title_prefix} ({cfg.strategy.name}) - {cfg.universe.market} "
                    f"{cfg.timeframe.execution} [{len(syms)} symbols]")
    for col in df.columns:
        t.add_column(str(col), justify="left" if col in ("config", "hold_bars") else "right")
    for _, row in df.iterrows():
        t.add_row(*[_cell(row[c]) for c in df.columns])
    console.print(t)
    if walk_forward:
        console.print("\n[dim]Every row is a FIXED config scored only on its stitched test "
                      "windows; DSR is charged with the full table's trial count. "
                      "Training windows are evaluated for selection but never reported.[/dim]")
    else:
        console.print("\n[dim]Modelled via causal trailing 20d RV x iv_markup and Black-Scholes Gamma/Theta; "
                      "rupee rows include INR 20/order + statutory charges.[/dim]")


# -------------------------------------------------------------------- validate
@cli.command()
@click.option("--market", default=None)
@click.option("--style", default=None)
@click.option("--config", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--set", "set_pairs", multiple=True, metavar="KEY=VALUE")
@click.option("--symbols", default=None)
@click.option("--data-source", default=None)
@click.option("--sweeps", type=int, default=25, help="injected events for the recovery test")
def validate(market, style, config, set_pairs, symbols, data_source, sweeps) -> None:
    """Run the validity checks only: lookahead audit + pattern recovery + xval."""
    from .data.store import DataStore
    from .data.synthetic import basket
    from .indicators import reference
    from .pipeline import build_strategy
    from .validation import lookahead as LA
    from .validation import recovery as RC

    cfg = _cfg(market, style, config, set_pairs, data_source)
    store = DataStore(cfg)
    syms = _symbols_arg(cfg, symbols) or ["BTC/USDT"]
    sym = syms[0]
    df = store.ohlcv(sym, cfg.timeframe.execution, limit=2000)
    bias = store.bias_frame(sym)
    strat = build_strategy(cfg)
    L = int(strat.params.get("swing_length", 12))

    console.print(f"\n[bold]Lookahead audit[/bold] - {sym}, {len(df)} bars")
    strats = [strat]
    for extra in ("ema_pullback", "donchian_breakout"):
        if extra != cfg.strategy.name:
            strats.append(build_strategy(cfg, extra))
    la = LA.run_all(df, bias=bias, strategies=strats, swing_length=L)
    t = Table()
    for col in ("target", "columns", "cuts", "leaks", "result"):
        t.add_column(col, justify="left" if col in ("target", "result") else "right")
    for name, d in la.items():
        if not isinstance(d, dict) or "columns_checked" not in d:
            continue
        t.add_row(name, str(d.get("columns_checked")), str(len(d.get("cuts_tested", []))),
                  str(d.get("n_leaks")),
                  "[green]OK[/green]" if d.get("ok") else "[red]LEAK[/red]")
    console.print(t)
    console.print(f"overall: {'[green]PASS[/green]' if la.get('ok') else '[red]FAIL[/red]'}")

    console.print(f"\n[bold]Cross-validation vs vendored smartmoneyconcepts[/bold]")
    try:
        xv = reference.run_all(df, swing_length=L)
        for key in ("swings", "fvg"):
            d = xv.get(key)
            if isinstance(d, dict) and "match_rate" in d:
                console.print(f"  {key:<8} ours={d['ours']:<5} theirs={d['theirs']:<5} "
                              f"matched={d['matched']:<5} ({d['match_rate']:.1%}, "
                              f"lag {d['lag_bars']} bars)")
        inv = xv.get("invariants", {})
        console.print(f"  invariants: rsi in range={inv.get('rsi_in_range')}, "
                      f"adx in range={inv.get('adx_in_range')}, "
                      f"atr>=0={inv.get('atr_nonneg')}")
    except Exception as exc:  # noqa: BLE001
        console.print(f"  [yellow]skipped: {exc}[/yellow]")

    console.print(f"\n[bold]Pattern recovery[/bold] - {sweeps} injected liquidity sweeps")
    rdf = basket([sym], n_bars=min(2500, max(len(df), 800)),
                 timeframe=cfg.timeframe.execution,
                 seed=cfg.data.synthetic_seed + 777, inject_sweeps=sweeps)[sym]
    rbias = store.bias_frame(sym, source="synthetic")
    r1 = RC.run_smc_recovery(rdf, swing_length=L, tolerance=6)
    r2 = RC.run_smc_recovery(rdf, swing_length=L, tolerance=6, use_strategy=True,
                             strategy=strat, bias=rbias)
    t2 = Table()
    for col in ("detector", "injected", "detected", "recall", "precision", "F1",
                "side acc", "latency", "eligible recall", "blocked"):
        t2.add_column(col, justify="left" if col == "detector" else "right")
    for label, r in (("raw SMC", r1), (f"{strat.name} entries", r2)):
        t2.add_row(label, str(r.injected), str(r.detected), _p(r.recall), _p(r.precision),
                   _p(r.f1), _p(r.side_accuracy), _f(r.mean_latency, 2),
                   _p(r.eligible_recall) if np.isfinite(r.eligible_recall) else "-",
                   str(r.blocked_by_filter))
    console.print(t2)
    for r in (r1, r2):
        for w in r.warnings:
            console.print(f"  [yellow]![/yellow] {w}")

    console.print(f"\n[bold]Swing-length sensitivity[/bold] (same truth, different parameter)")
    sens = RC.sweep_size_sensitivity(
        lambda _L: basket([sym], n_bars=min(2500, max(len(df), 800)),
                          timeframe=cfg.timeframe.execution,
                          seed=cfg.data.synthetic_seed + 777, inject_sweeps=sweeps)[sym],
        swing_lengths=(6, 8, 12, 16, 20),
    )
    console.print(sens.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    best = sens.loc[sens["f1"].idxmax()] if len(sens) else None
    if best is not None:
        console.print(f"\nbest F1 at swing_length={int(best['swing_length'])} "
                      f"(F1={best['f1']:.3f}, recall={best['recall']:.2f}, "
                      f"precision={best['precision']:.2f})")


# ----------------------------------------------------------------------- serve
@cli.command()
@click.option("--market", default=None)
@click.option("--style", default=None)
@click.option("--config", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--set", "set_pairs", multiple=True, metavar="KEY=VALUE")
@click.option("--data-source", default=None)
@click.option("--host", default="0.0.0.0", show_default=True)
@click.option("--port", type=int, default=8000, show_default=True)
@click.option("--symbols", default=None)
def serve(market, style, config, set_pairs, data_source, host, port, symbols) -> None:
    """Serve the dashboard: interactive lightweight-charts + backtest results."""
    import uvicorn

    from .dashboard.app import create_app

    cfg = _cfg(market, style, config, set_pairs, data_source)
    if symbols:
        cfg = cfg.merge({"universe.symbols": [s.strip() for s in symbols.split(",")]})
    app = create_app(cfg)
    console.print(f"\n[bold]dashboard[/bold] -> http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


# ----------------------------------------------------------------------- utils
def _f(v: Any, dp: int = 2) -> str:
    try:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "-"
        return f"{float(v):,.{dp}f}"
    except (TypeError, ValueError):
        return str(v)


def _p(v: Any) -> str:
    try:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "-"
        return f"{float(v) * 100:.1f}%"
    except (TypeError, ValueError):
        return str(v)


def _catch_data_error(fn):
    """Turn a DataError into a readable one-line failure.

    NSE serves 403s, HTML interstitials and changed field names as a matter of
    course, and Yahoo rate-limits. Those are expected operating conditions for
    this command group, so they should read as a message with a hint, not as a
    traceback that buries the cause.
    """
    import functools

    from .data.base import DataError

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except DataError as exc:
            from .execution.openalgo import OpenAlgoError

            console.print(f"[red]{exc}[/red]")
            if not isinstance(exc, OpenAlgoError):
                console.print("[dim]NSE and Yahoo are undocumented public endpoints: they rate-limit, "
                              "serve an HTML interstitial when they want a browser cookie, and change "
                              "field names without notice. Retry, run from a residential connection, "
                              "or fall back to --data-source synthetic.[/dim]")
            sys.exit(1)

    return wrapper


def _nse_src(cfg: AppConfig, index: Optional[str] = None):
    """Build an :class:`~tvlab.data.nse.NseSource`, failing with guidance."""
    from .data.nse import NseSource

    return NseSource(index=index or cfg.universe.nse_index, market=cfg.universe.market)


@cli.group()
def nse() -> None:
    """India: NSE session clock, index breadth, liquidity and universe.

    Reads NSE's own public JSON APIs plus Yahoo's public chart endpoint. No
    vendor, no API key and no ``yfinance`` install - only the standard library.
    The machine running this must be able to reach ``nseindia.com`` and
    ``query1.finance.yahoo.com``.

    These commands describe the market as it is. None of them is a signal, a
    tip or a prediction, and nothing here has been validated as profitable:
    ``tvlab study --market indian_equities`` is the command that decides whether
    a rule set deserves money, and today it says NOT VALIDATED.
    """


@nse.command("session")
@click.option("--market", default="indian_equities", show_default=True)
@click.option("--style", default="intraday", show_default=True)
@click.option("--config", default=None, type=click.Path(exists=True))
@click.option("--index", default=None, help="NSE index to read the universe from")
@_catch_data_error
def nse_session(market, style, config, index) -> None:
    """Is the NSE cash market open right now, and for how much longer?

    Answers from NSE's published holiday calendar, not just the weekday - so a
    market holiday is reported as closed instead of looking like a quiet session.
    """
    from .data.nse import IST, SESSION_END_MIN, SESSION_START_MIN

    cfg = _cfg(market, style, config, ())
    src = _nse_src(cfg, index)
    now = datetime.now(IST)
    open_now = src.is_session_open(now)
    left = src.minutes_to_close(now)

    console.print(f"[bold]NSE cash session[/bold]  {now:%A %d %b %Y %H:%M:%S} IST")
    console.print(f"  regular hours   {SESSION_START_MIN // 60:02d}:{SESSION_START_MIN % 60:02d}"
                  f" - {SESSION_END_MIN // 60:02d}:{SESSION_END_MIN % 60:02d} IST")
    console.print(f"  market open     [bold {'green' if open_now else 'red'}]{'YES' if open_now else 'NO'}[/]")
    if open_now and left is not None:
        note = ""
        if left <= 15:
            note = "  [red]- closing auction territory; a same-day trade here has almost no time to work[/]"
        elif left <= 60:
            note = "  [yellow]- under an hour left[/]"
        console.print(f"  minutes to close  {left}{note}")
    elif now.weekday() >= 5:
        console.print("  [dim]weekend[/dim]")
    else:
        try:
            hol = src.trading_holidays()
            if now.date() in hol:
                console.print(f"  [yellow]market holiday[/yellow]")
        except Exception:  # noqa: BLE001
            pass


@nse.command("breadth")
@click.option("--market", default="indian_equities", show_default=True)
@click.option("--style", default="intraday", show_default=True)
@click.option("--config", default=None, type=click.Path(exists=True))
@click.option("--index", default=None)
@_catch_data_error
def nse_breadth(market, style, config, index) -> None:
    """Every NSE index: level, change, advances/declines and PE.

    Breadth is the read that matters most for an intraday long-only mandate.
    ``allow_short`` is false for Indian equities, so on a day when declines
    outnumber advances there is no trade to take - and that is knowable before
    the open rather than after the loss.
    """
    cfg = _cfg(market, style, config, ())
    df = _nse_src(cfg, index).indices()

    t = Table(title="NSE index breadth", show_lines=False)
    for col, justify in (("index", "left"), ("last", "right"), ("pct_change", "right"),
                         ("advances", "right"), ("declines", "right"), ("breadth", "right"),
                         ("pe", "right")):
        t.add_column(col, justify=justify)
    for _, r in df.iterrows():
        b = r.get("breadth")
        colour = "green" if (b or 0) > 0.1 else ("red" if (b or 0) < -0.1 else "yellow")
        t.add_row(str(r["index"]), _cell(r["last"]), _cell(r["pct_change"]),
                  str(int(r["advances"])), str(int(r["declines"])),
                  f"[{colour}]{_cell(b)}[/]", _cell(r["pe"]))
    console.print(t)

    nifty = df[df["index"].str.upper().str.startswith("NIFTY 50")]
    if not nifty.empty:
        b = nifty.iloc[0].get("breadth")
        if b is not None and not pd.isna(b):
            if b > 0.2:
                read = "advances dominate - a long-only intraday mandate has room to work"
            elif b < -0.2:
                read = "[red]declines dominate - with allow_short=false there is no intraday trade here[/red]"
            else:
                read = "mixed breadth - index moves are being driven by a few weights, not the market"
            console.print(f"\nNIFTY 50 breadth {b:+.2f}: {read}")


@nse.command("liquidity")
@click.option("--market", default="indian_equities", show_default=True)
@click.option("--style", default="intraday", show_default=True)
@click.option("--config", default=None, type=click.Path(exists=True))
@click.option("--index", default="NIFTY 500", show_default=True,
              help='NSE index, or "SECURITIES IN F&O"')
@click.option("--top", default=25, show_default=True)
@_catch_data_error
def nse_liquidity(market, style, config, index, top) -> None:
    """The most tradeable names right now, ranked by traded value.

    Ranked by rupees traded, not by share volume. A ₹21 stock with 90 million
    shares traded is a smaller position than a ₹2,950 stock with 8 million -
    ranking on volume alone sends you into the name you cannot exit.
    """
    cfg = _cfg(market, style, config, ())
    snap = _nse_src(cfg, index).snapshot(index)
    if snap.empty:
        console.print("[yellow]NSE returned no EQ-series rows for that index[/yellow]")
        return

    snap = snap.head(top)
    t = Table(title=f"NSE liquidity - top {len(snap)} of {index} by traded value")
    for col, justify in (("symbol", "left"), ("ltp", "right"), ("pct_change", "right"),
                         ("day_low", "right"), ("day_high", "right"),
                         ("traded_value_cr", "right"), ("range_pct", "right")):
        t.add_column(col, justify=justify)
    for _, r in snap.iterrows():
        lo, hi, ltp = r["low"], r["high"], r["ltp"]
        rng = (hi - lo) / lo * 100 if lo and hi and lo > 0 else float("nan")
        pct = r["pct_change"]
        colour = "green" if (pct or 0) > 0 else ("red" if (pct or 0) < 0 else "white")
        t.add_row(str(r["symbol"]), _cell(ltp), f"[{colour}]{_cell(pct)}[/]",
                  _cell(lo), _cell(hi), f"{(r['traded_value'] or 0) / 1e7:,.1f}", _cell(rng))
    console.print(t)
    console.print("\n[dim]traded_value_cr is in crore rupees. range_pct is today's high-low as a "
                  "percent of the low - the room a same-day trade actually has.[/dim]")


@nse.command("universe")
@click.option("--market", default="indian_equities", show_default=True)
@click.option("--style", default="intraday", show_default=True)
@click.option("--config", default=None, type=click.Path(exists=True))
@click.option("--top", default=0, help="keep only the N most liquid names (0 = all)")
@_catch_data_error
def nse_universe(market, style, config, top) -> None:
    """List the live NSE universe: Nifty 500 members plus every F&O security.

    This replaces a hand-typed symbol list with whatever NSE publishes today.
    Pass ``--top N`` to rank by traded value first, which is what you want
    before feeding names into ``tvlab scan``.
    """
    cfg = _cfg(market, style, config, ())
    src = _nse_src(cfg)
    syms = src.list_symbols()
    console.print(f"{len(syms)} symbols (Nifty 500 CSV + NSE F&O list)")

    if top:
        from .data.nse import top_by_liquidity

        try:
            syms = top_by_liquidity(syms, src.snapshot("NIFTY 500"), top)
            console.print(f"narrowed to the {len(syms)} most liquid by traded value")
        except Exception as exc:  # noqa: BLE001
            console.print(f"[yellow]could not rank by liquidity ({exc}); showing the first {top}[/yellow]")
            syms = syms[:top]

    console.print(", ".join(syms))
    console.print("\n[dim]To use these: tvlab scan --market indian_equities --style intraday "
                  "--data-source nse --symbols " + ",".join(syms[:6]) + ",...[/dim]")


@nse.command("holidays")
@click.option("--market", default="indian_equities", show_default=True)
@click.option("--style", default="intraday", show_default=True)
@click.option("--config", default=None, type=click.Path(exists=True))
@click.option("--index", default=None)
@click.option("--days", default=180, show_default=True, help="look ahead this many days")
@_catch_data_error
def nse_holidays(market, style, config, index, days) -> None:
    """Upcoming NSE cash-market trading holidays.

    Matters for backtests as much as for planning: a bar series with holiday
    gaps will show ATR and ADX artefacts at the seams if the calendar is ignored.
    """
    from .data.nse import IST

    cfg = _cfg(market, style, config, ())
    hol = sorted(_nse_src(cfg, index).trading_holidays())
    today = datetime.now(IST).date()
    upcoming = [d for d in hol if today <= d <= today + timedelta(days=days)]
    if not upcoming:
        console.print(f"[dim]no NSE trading holidays in the next {days} days[/dim]")
        return
    t = Table(title=f"NSE trading holidays - next {days} days")
    t.add_column("date", justify="left")
    t.add_column("weekday", justify="left")
    for d in upcoming:
        t.add_row(d.isoformat(), d.strftime("%A"))
    console.print(t)


@nse.command("spark")
@click.option("--symbols", required=True, help="comma-separated NSE symbols or indices")
@click.option("--interval", default="1m", show_default=True, help="bar interval (1m, 5m, 15m, 1d)")
@click.option("--range", "range_str", default="1d", show_default=True, help="Yahoo range window (1d, 5d)")
@click.option("--json", "as_json", is_flag=True, help="emit machine-readable JSON")
@_catch_data_error
def nse_spark(symbols, interval, range_str, as_json) -> None:
    """Batch-fetch live quotes & intraday closes via Yahoo's spark endpoint (20/call)."""
    import json as _json

    cfg = _cfg("indian_equities", "intraday", None, ())
    syms = [s.strip() for s in symbols.split(",") if s.strip()]
    res = _nse_src(cfg).spark(syms, interval=interval, range_str=range_str)
    if as_json:
        out = {
            k: {
                "yahoo_symbol": v.get("yahoo_symbol"),
                "ltp": v.get("ltp"),
                "prev_close": v.get("prev_close"),
                "pct_change": v.get("pct_change"),
                "bars": int(len(v["closes"])) if v.get("closes") is not None else 0,
            }
            for k, v in res.items()
        }
        click.echo(_json.dumps(out, indent=2))
        return

    t = Table(title=f"Yahoo batch spark ({len(res)}/{len(syms)} symbols)")
    for col, justify in (("symbol", "left"), ("yahoo_ticker", "left"), ("ltp", "right"),
                         ("prev_close", "right"), ("chg%", "right"), ("bars", "right")):
        t.add_column(col, justify=justify)
    for s in syms:
        r = res.get(s) or {}
        pct = r.get("pct_change")
        colour = "green" if (pct or 0) > 0 else ("red" if (pct or 0) < 0 else "white")
        t.add_row(
            s, str(r.get("yahoo_symbol") or "-"), _cell(r.get("ltp")),
            _cell(r.get("prev_close")), f"[{colour}]{_cell(pct)}[/]",
            str(len(r["closes"])) if r.get("closes") is not None else "0",
        )
    console.print(t)


@nse.command("news")
@click.argument("symbol", required=False, default=None)
@click.option("--sector", default=None, help="sector query (e.g. Pharma, Defence, Bank)")
@click.option("--days", default=14, show_default=True, help="lookback window in days")
@click.option("--limit", default=10, show_default=True, help="max headlines to display")
@click.option("--json", "as_json", is_flag=True, help="emit machine-readable JSON")
@_catch_data_error
def nse_news(symbol, sector, days, limit, as_json) -> None:
    """Recent India Google News RSS headlines tagged RESULTS / POLICY / NEWS."""
    import json as _json
    from .data.news import fetch_market_news, fetch_sector_news, fetch_stock_news, summarize_news_catalysts

    if symbol:
        items = fetch_stock_news(symbol, days=days, limit=limit)
        heading = f"Google News RSS — {symbol.upper()}"
    elif sector:
        items = fetch_sector_news(sector, days=days, limit=limit)
        heading = f"Google News RSS — Sector: {sector}"
    else:
        items = fetch_market_news(days=days, limit=limit)
        heading = "Google News RSS — India Market"

    summary = summarize_news_catalysts(items)
    if as_json:
        click.echo(_json.dumps({
            "alert": summary.alert,
            "top_tag": summary.top_tag,
            "results_count": summary.results_count,
            "policy_count": summary.policy_count,
            "headlines": items,
        }, indent=2))
        return

    if not items:
        console.print("[dim]no recent headlines matched[/dim]")
        return
    if summary.alert:
        console.print(f"[yellow]Catalyst Alert:[/yellow] {summary.alert}\n")
    t = Table(title=heading)
    for col, justify in (("tag", "center"), ("age_h", "right"), ("source", "left"), ("headline", "left")):
        t.add_column(col, justify=justify)
    for it in items:
        tag = it.get("tag") or "NEWS"
        col = "bold red" if tag == "POLICY" else ("bold cyan" if tag == "RESULTS" else "dim")
        age = f"{it['age_hours']:.0f}h" if it.get("age_hours") is not None else "-"
        t.add_row(f"[{col}]{tag}[/]", age, str(it.get("source") or "-"), str(it.get("title") or ""))
    console.print(t)


@nse.command("sectors")
@click.option("--cached", is_flag=True, help="reuse cached daily index bars")
@click.option("--json", "as_json", is_flag=True, help="emit machine-readable JSON")
@_catch_data_error
def nse_sectors(cached, as_json) -> None:
    """NSE sector rotation vs NIFTY 50 across 1D, 1W, 1M and 3M windows."""
    import json as _json
    from .data.store import DataStore
    from .screener.sector import compute_sector_rs

    cfg = _cfg("indian_equities", "position", None, ())
    st = DataStore(cfg)
    src = _nse_src(cfg)
    rows = compute_sector_rs(st, nse_source=src, use_cache=cached)
    if as_json:
        click.echo(_json.dumps(rows, indent=2))
        return

    t = Table(title="NSE Sector Relative Strength vs NIFTY 50")
    for col, justify in (("sector", "left"), ("status", "center"),
                         ("ret_1d%", "right"), ("rs_1d%", "right"),
                         ("ret_1w%", "right"), ("rs_1w%", "right"),
                         ("ret_1m%", "right"), ("rs_1m%", "right")):
        t.add_column(col, justify=justify)
    for r in rows:
        st_lbl = str(r["status"])
        st_col = "green" if st_lbl == "LEADING" else ("red" if st_lbl == "LAGGING" else "yellow")
        t.add_row(
            r["sector"], f"[{st_col}]{st_lbl}[/]",
            _cell(r["ret_1d"]), _cell(r["rs_vs_nifty_1d"]),
            _cell(r["ret_1w"]), _cell(r["rs_vs_nifty_1w"]),
            _cell(r["ret_1m"]), _cell(r["rs_vs_nifty_1m"]),
        )
    console.print(t)


@nse.command("filing")
@click.argument("symbol")
@click.option("--json", "as_json", is_flag=True, help="emit machine-readable JSON")
@_catch_data_error
def nse_filing(symbol, as_json) -> None:
    """Direct NSE quote, 8-quarter integrated filings, D/E & ICR, and recent news."""
    import json as _json
    from .data.news import fetch_stock_news, summarize_news_catalysts

    cfg = _cfg("indian_equities", "position", None, ())
    src = _nse_src(cfg)
    sym = symbol.replace(".NS", "").upper().strip()
    quote = src.symbol_quote(sym)
    quarters = src.quarterly_filings(sym, limit=8)
    ratios = src.balance_sheet_ratios(sym)
    headlines = fetch_stock_news(sym, company=quote.get("company_name"), days=14, limit=5)
    news_sum = summarize_news_catalysts(headlines)

    if as_json:
        click.echo(_json.dumps({
            "quote": quote,
            "balance_sheet_ratios": ratios,
            "quarterly_filings": quarters,
            "news_alert": news_sum.alert,
            "headlines": headlines,
        }, indent=2))
        return

    mcap_cr = round(float(quote["market_cap"]) / 1e7, 1) if quote.get("market_cap") else None
    console.print(
        f"[bold cyan]{quote.get('symbol')}[/bold cyan] — {quote.get('company_name')}\n"
        f"  Classification: {quote.get('macro') or '-'} / {quote.get('sector') or '-'} / "
        f"{quote.get('basic_industry') or quote.get('industry') or '-'}\n"
        f"  LTP: ₹{_cell(quote.get('ltp'))} ({_cell(quote.get('pct_change'))}%) | "
        f"MCap: ₹{_cell(mcap_cr)} Cr | PE: {_cell(quote.get('pe'))} (Sector {_cell(quote.get('sector_pe'))}) | "
        f"Delivery%: {_cell(quote.get('delivery_pct'))}%\n"
        f"  Balance Sheet (as of {ratios.get('as_of') or '-'}): "
        f"D/E={_cell(ratios.get('debt_to_equity'))} | ICR={_cell(ratios.get('interest_coverage'))}"
    )
    if quarters:
        qt = Table(title=f"{sym} Recent Quarterly Filings (Rs Crore)")
        for col, justify in (("quarter", "left"), ("kind", "left"), ("income_cr", "right"),
                             ("pbt_cr", "right"), ("profit_cr", "right"), ("eps", "right")):
            qt.add_column(col, justify=justify)
        for q in quarters:
            qt.add_row(q["label"], q["kind"] or "-", _cell(q["income_cr"]),
                       _cell(q["pbt_cr"]), _cell(q["profit_cr"]), _cell(q["eps"]))
        console.print(qt)
    if news_sum.alert:
        console.print(f"[yellow]News Catalyst Alert:[/yellow] {news_sum.alert}")


# --------------------------------------------------------------- option chain
#: Where the forward-collected chain panel lives, relative to the repo root, so
#: a cron job, an interactive shell and the dashboard all mean the same file.
DEFAULT_CHAIN_PANEL = "data/option_chain/chain_features.parquet"
DEFAULT_LTP_PANEL = "data/option_chain/ltp_features.parquet"


def _chain_client():
    """Build the chain client. A function so tests can replace it wholesale.

    ``ChainHttp`` resolves its fetcher lazily for the same reason ``nse.Http``
    does: a fetcher bound at import time cannot be patched, and the tests would
    go to the network while appearing to be offline.
    """
    from .data.option_chain import ChainHttp

    return ChainHttp()


def _chain_symbols(cfg: AppConfig, symbols: Optional[str], limit: int
                   ) -> Tuple[List[str], str]:
    """The names to snapshot, and a one-line statement of where they came from.

    The default is NSE's own F&O list, because those are exactly the securities
    with listed options. Today's *candidates* would be the wrong panel: they are
    the names that already passed the filter, so a chain feature measured only
    on them could not be tested for selection - the sample would already be the
    answer.
    """
    if symbols:
        syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
        note = "--symbols"
    else:
        try:
            rows = _nse_src(cfg).market_watch("SECURITIES IN F&O")
            syms = sorted({str(r["symbol"]).upper() for r in rows if r.get("symbol")})
            note = f"{len(syms)} NSE F&O securities"
        except Exception as exc:  # noqa: BLE001 - the config list still works
            syms = list(cfg.universe.symbols)
            note = f"config list ({type(exc).__name__}) - F&O list unreachable"
    if limit:
        syms = syms[:limit]
    return syms, note


@cli.group()
def chain():
    """India: the option chain, recorded daily because it cannot be backfilled.

    NSE publishes a live chain and no history, so any chain filter can only ever
    be tested against snapshots taken forward from today. That is what this
    group is for: ``snapshot`` writes the raw measurements, and nothing here is
    wired into scoring or into ``suggest``.

    The reason for the caution is measured, not assumed. On 2026-11-25 the
    popular readings failed first contact: the "call wall" was the next 50-point
    strike 12 times out of 15, holding a few hundred lots against five figures
    of traded volume, and a "no call wall below target" rule vetoed 15 of 15
    ranked longs. The chain's one genuinely useful number is the expected move
    (ATM IV over the hold), and that was 0.91x 20-day realized volatility -
    i.e. already in the bars, where it can be backtested.
    """


def _plain(v: Any) -> Any:
    """pandas' nullable dtypes hand back ``pd.NA``, which ``_cell`` would print
    as the literal text "<NA>" in a column where every other cell says "-".
    """
    try:
        return None if v is None or pd.isna(v) else v
    except (TypeError, ValueError):
        return v


@chain.command("snapshot")
@click.option("--market", default="indian_equities", show_default=True)
@click.option("--style", default="position", show_default=True)
@click.option("--config", default=None, type=click.Path(exists=True))
@click.option("--symbols", default=None,
              help="comma-separated; default is every NSE F&O security")
@click.option("--limit", type=int, default=0, show_default=True,
              help="snapshot the first N symbols (0 = the whole list)")
@click.option("--min-dte", type=int, default=21, show_default=True,
              help="nearest expiry at least this many days out")
@click.option("--out", type=click.Path(path_type=Path), default=None,
              help=f"parquet panel (default: {DEFAULT_CHAIN_PANEL})")
@click.option("--dry-run", is_flag=True, help="print today's rows, write nothing")
@_catch_data_error
def chain_snapshot(market, style, config, symbols, limit, min_dte, out, dry_run) -> None:
    """Append today's chain features to the panel: one row per symbol per day.

    Re-running the same day replaces that day's rows rather than adding a second
    copy, so an intraday retry is safe. The write is atomic, and a panel this
    command cannot read is refused rather than overwritten - NSE has no history
    to rebuild it from.
    """
    from .data.nse import IST
    from .data.option_chain import append_rows, snapshot_symbol

    cfg = _cfg(market, style, config, ())
    syms, note = _chain_symbols(cfg, symbols, limit)
    path = Path(out) if out else REPO_ROOT / DEFAULT_CHAIN_PANEL
    today = datetime.now(IST).date()

    console.print(f"snapshotting {len(syms)} symbol(s) from {note} "
                  f"for {today.isoformat()} ({min_dte}+ DTE)")
    http = _chain_client()
    rows: List[Dict[str, Any]] = []
    for i, sym in enumerate(syms, 1):
        rows.append(snapshot_symbol(http, sym, today=today, min_dte=min_dte))
        if i % 25 == 0 or i == len(syms):
            ok = sum(1 for r in rows if r["ok"])
            console.print(f"  {i}/{len(syms)} · {ok} with a usable chain")

    ok = sum(1 for r in rows if r["ok"])
    failed = [r["symbol"] for r in rows if not r["ok"]]
    t = Table(title=f"option chain - {today.isoformat()}")
    for col, justify in (("symbol", "left"), ("spot", "right"), ("pcr", "right"),
                         ("wall %", "right"), ("atm iv", "right"), ("dte", "right"),
                         ("note", "left")):
        t.add_column(col, justify=justify)
    for r in rows:
        t.add_row(r["symbol"], _cell(_plain(r["spot"])), _cell(_plain(r["pcr"])),
                  _pct(_plain(r["call_wall_dist_pct"])), _cell(_plain(r["atm_iv"])),
                  _cell(_plain(r["dte"])), r["error"] or "")
    console.print(t)

    if dry_run:
        console.print(f"\n[dim]--dry-run: {ok}/{len(rows)} usable, nothing written[/dim]")
        return

    panel = append_rows(path, rows)
    console.print(f"\n[bold]{ok}/{len(rows)} with a usable chain[/bold] - {path} now holds "
                  f"{len(panel)} row(s) across {panel['as_of'].nunique()} day(s)")
    if failed:
        console.print(f"[yellow]{len(failed)} without one: {', '.join(failed[:8])}"
                      f"{' …' if len(failed) > 8 else ''}[/yellow]")
    console.print("[dim]the point of the panel is a testable sample, not a filter: "
                  "test it against forward returns before it touches a pick[/dim]")


@chain.command("show")
@click.option("--panel", "panel_path", default=None,
              type=click.Path(path_type=Path), help=f"default: {DEFAULT_CHAIN_PANEL}")
@click.option("--top", default=20, show_default=True, help="rows of the latest day to print")
@_catch_data_error
def chain_show(panel_path, top) -> None:
    """What the panel has accumulated, and the latest day in one table."""
    from .data.option_chain import load_panel

    path = Path(panel_path) if panel_path else REPO_ROOT / DEFAULT_CHAIN_PANEL
    panel = load_panel(path)
    if panel.empty:
        console.print(f"[yellow]{path} is empty[/yellow] - run `tvlab chain snapshot` first")
        return

    usable = panel[panel["ok"].astype(bool)]
    latest = str(panel["as_of"].max())
    days = panel["as_of"].nunique()
    console.print(f"[bold]{path}[/bold]  {len(panel)} rows · {days} day(s) · "
                  f"{len(usable)} usable ({len(usable) / len(panel):.0%}) · "
                  f"{panel['symbol'].nunique()} symbols")
    console.print(f"latest {latest}: {int((panel['as_of'] == latest).sum())} row(s)")

    day = panel[panel["as_of"] == latest].head(top)
    t = Table(title=f"chain features - {latest}")
    for col, justify in (("symbol", "left"), ("spot", "right"), ("pcr", "right"),
                         ("wall %", "right"), ("put %", "right"),
                         ("atm iv", "right"), ("dte", "right")):
        t.add_column(col, justify=justify)
    for _, r in day.iterrows():
        t.add_row(str(r["symbol"]), _cell(_plain(r["spot"])), _cell(_plain(r["pcr"])),
                  _pct(_plain(r["call_wall_dist_pct"])),
                  _pct(_plain(r["put_wall_dist_pct"])),
                  _cell(_plain(r["atm_iv"])), _cell(_plain(r["dte"])))
    console.print(t)
    console.print("[dim]a chain feature is not a signal until the panel shows it predicts "
                  "forward returns; six months of rows is the minimum honest sample[/dim]")


def _chain_returns(cfg: AppConfig, panel, horizon: int, workers: int):
    """Forward returns for every panel row, from the bars the store already has.

    A function rather than an inline loop so the CLI tests can supply returns
    without 218 Yahoo requests - the same injection point ``_chain_client``
    provides for the snapshot side.
    """
    from concurrent.futures import ThreadPoolExecutor

    from .chain_study import forward_returns
    from .data.nse import IST
    from .data.store import DataStore

    store = DataStore(cfg)
    syms = sorted({str(s) for s in panel["symbol"]})
    # 150 calendar days before the oldest snapshot: the store refuses a window
    # under 60 bars, and the 20-day realised-vol feature needs its own run-up on
    # top of the forward window. Asking for exactly the panel span returns a
    # DataError on day one of every study.
    start = (date.fromisoformat(str(panel["as_of"].min())) - timedelta(days=150)).isoformat()
    end = (datetime.now(IST).date() + timedelta(days=1)).isoformat()

    def one(sym: str):
        try:
            return sym, store.ohlcv(sym, "1d", start=start, end=end)
        except Exception as exc:  # noqa: BLE001 - one missing symbol, not a dead study
            console.print(f"[yellow]no bars for {sym}: {exc}[/yellow]")
            return sym, None

    bars = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for sym, df in pool.map(one, syms):
            if df is not None and not df.empty:
                bars[sym] = df
    return forward_returns(panel, bars, horizon=horizon, market=cfg.universe.market)


@chain.command("study")
@click.option("--market", default="indian_equities", show_default=True)
@click.option("--style", default="position", show_default=True)
@click.option("--config", default=None, type=click.Path(exists=True))
@click.option("--panel", "panel_path", default=None,
              type=click.Path(path_type=Path), help=f"default: {DEFAULT_CHAIN_PANEL}")
@click.option("--horizon", type=int, default=20, show_default=True,
              help="forward return window, in trading days")
@click.option("--min-days", type=int, default=40, show_default=True,
              help="days of cross-section required before any verdict")
@click.option("--min-names", type=int, default=20, show_default=True,
              help="names a day needs to count as a cross-section")
@click.option("--features", default=None, help="comma-separated subset of panel columns")
@click.option("--workers", type=int, default=8, show_default=True)
@_catch_data_error
def chain_study_cmd(market, style, config, panel_path, horizon, min_days,
                    min_names, features, workers) -> None:
    """Test the panel: do chain features predict forward returns?

    Win rate cannot be tested at this strategy's trade frequency - ~19 trades a
    year, and ~290 per arm to resolve a 19% -> 30% shift. Forward returns can: 218
    names a day is a dense cross-section, and it answers the question that matters
    first, which is whether a high reading of a feature across today's names says
    anything about how those names do over the next N days.

    No verdict is given before --min-days of usable cross-sections exist, and
    the command says that rather than printing a number a reader would inevitably
    treat as one. The bar fetch is skipped entirely while no panel day is old
    enough to have a forward return yet.
    """
    from .chain_study import forward_window_open, study
    from .data.nse import IST
    from .data.option_chain import load_panel

    cfg = _cfg(market, style, config, ())
    path = Path(panel_path) if panel_path else REPO_ROOT / DEFAULT_CHAIN_PANEL
    panel = load_panel(path)
    if panel.empty:
        console.print(f"[yellow]{path} is empty[/yellow] - run `tvlab chain snapshot` first")
        return

    chosen = [f.strip() for f in features.split(",") if f.strip()] if features else None
    console.print(f"[bold]{path}[/bold]  {len(panel)} rows · {panel['as_of'].nunique()} day(s) "
                  f"· {panel['symbol'].nunique()} symbols · horizon {horizon}d")

    dropped: Dict[str, int] = {}
    if forward_window_open(panel, horizon, datetime.now(IST).date()):
        console.print(f"fetching daily bars for {panel['symbol'].nunique()} symbols …")
        returns, dropped = _chain_returns(cfg, panel, horizon, workers)
        console.print(f"  {len(returns)} panel row(s) have a closed {horizon}-day window")
    else:
        console.print("[yellow]no panel day is old enough to have a "
                      f"{horizon}-day forward return yet[/yellow]")
        returns = panel.iloc[0:0].assign(fwd_ret=None, rv20=None, entry_date=None)

    res = study(panel, returns, horizon=horizon, min_days=min_days,
                min_names=min_names, features=chosen, dropped=dropped)

    # Column widths are chosen so the full feature name fits in an 80-column
    # terminal: rich truncates cells, and "iv_rv_rat…" is unreadable. The label
    # for each feature lives in --json output and in the module's FEATURES table.
    t = Table(title=f"chain features vs {horizon}-day forward returns")
    t.add_column("feature", justify="left", no_wrap=True, min_width=19)
    for col in ("days", "n", "mean IC", "t", "same sign", "Q5-Q1"):
        t.add_column(col, justify="right")
    # A one-character marker instead of a word: at 80 columns a "no sample" cell
    # wraps onto a second line and turns eight rows into sixteen.
    t.add_column("*", justify="center")
    for r in res.results:
        t.add_row(r.feature, str(r.days), str(r.rows),
                  "-" if not np.isfinite(r.mean_ic) else f"{r.mean_ic:+.3f}",
                  "-" if not np.isfinite(r.ic_t) else f"{r.ic_t:+.2f}",
                  "-" if not np.isfinite(r.consistency) else f"{r.consistency:.0%}",
                  "-" if not np.isfinite(r.quintile_spread) else f"{r.quintile_spread * 100:+.2f}%",
                  "[bold]*[/bold]" if r.notable else "")
    console.print(t)
    if not any(r.has_sample for r in res.results):
        console.print("[dim]no feature had a day with enough names to form a "
                      "cross-section yet - the '*' column marks a candidate feature[/dim]")

    colour = "yellow" if res.insufficient else ("green" if res.candidates else "white")
    console.print(f"\n[{colour}]{res.verdict}[/{colour}]")
    for note in res.notes:
        console.print(f"[dim]- {note}[/dim]")
    console.print("[dim]mean IC is the average daily cross-sectional Spearman rank correlation; "
                  "days are treated as independent, so |t| is a screening statistic, not a "
                  "p-value. Eight features are tested at once: the bar is |t| >= 3.[/dim]")
    if res.insufficient:
        console.print(f"[dim]the panel needs {res.min_days - res.evaluated_days} more usable "
                      f"day(s) before this command will judge anything[/dim]")


@chain.command("ltp")
@click.option("--symbols", default="NIFTY", show_default=True,
              help="comma-separated symbols (index or F&O names, e.g. NIFTY,BANKNIFTY)")
@click.option("--min-dte", type=int, default=0, show_default=True,
              help="minimum DTE for expiry selection (0 = current weekly/monthly)")
@click.option("--out", type=click.Path(path_type=Path), default=None,
              help=f"parquet panel (default: {DEFAULT_LTP_PANEL})")
@click.option("--dry-run", is_flag=True, help="print live LTP Calculator read-out, write nothing")
@_catch_data_error
def chain_ltp(symbols, min_dte, out, dry_run) -> None:
    """Record-only LTP Calculator metrics (S/R, WTT/WTB, COA, EOR/EOS).

    Observational only until 40+ sessions of panel data exist to test against
    actual returns; never modifies orb or suggest rankings on its own.
    """
    from .data.nse import IST
    from .data.option_chain import append_ltp_rows, leg_suggestion, snapshot_ltp

    syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    path = Path(out) if out else REPO_ROOT / DEFAULT_LTP_PANEL
    today = datetime.now(IST).date()

    http = _chain_client()
    rows = [snapshot_ltp(http, sym, today=today, min_dte=min_dte) for sym in syms]

    t = Table(title=f"LTP Calculator snapshot (record-only) - {today.isoformat()}")
    for col, justify in (("symbol", "left"), ("spot", "right"), ("sup", "right"),
                         ("res", "right"), ("sup_state", "center"),
                         ("res_state", "center"), ("coa", "center"),
                         ("eos", "right"), ("eor", "right"), ("note", "left")):
        t.add_column(col, justify=justify)
    for r in rows:
        t.add_row(
            str(r["symbol"]), _cell(_plain(r["spot"])),
            _cell(_plain(r["sup_strike"])), _cell(_plain(r["res_strike"])),
            str(r["sup_state"] or "-"), str(r["res_state"] or "-"),
            str(r["coa_regime"] or "-"),
            _cell(_plain(r["eos"])), _cell(_plain(r["eor"])),
            r["error"] or "",
        )
    console.print(t)

    # The read-out goes under the table rather than in a column: ten columns
    # already overflow an 80-column terminal, and a clipped header is exactly
    # how a direction gets read without its trigger.
    console.print("[bold]Call/Put read-out[/bold] [dim](a rule over these levels, not "
                  "a tested edge)[/dim]")
    for r in rows:
        s = leg_suggestion(r if r["ok"] else None)
        if s["trigger"] is not None and s["invalidate"] is not None:
            tail = (f"trigger {s['trigger']:,.2f} ({s['trigger_dist_pct']:+.2f}%), "
                    f"invalidate {s['invalidate']:,.2f}")
        else:
            tail = f"{s['regime'] or 'no regime'} - no directional leg"
        console.print(f"  [bold]{r['symbol']}[/bold] {s['action']} {s['status']} - {tail}")

    if dry_run:
        console.print("[dim]--dry-run: nothing written[/dim]")
        return

    panel = append_ltp_rows(path, rows)
    ok = sum(1 for r in rows if r["ok"])
    console.print(f"[bold]{ok}/{len(rows)} usable[/bold] - {path} now holds "
                  f"{len(panel)} row(s) across {panel['as_of'].nunique()} day(s)")


@options_cmd.command("scan")
@click.option("--market", default="indian_equities", show_default=True)
@click.option("--style", default="intraday", show_default=True)
@click.option("--config", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--symbols", default=None,
              help="comma-separated NSE symbols (default: top 15 liquid F&O names)")
@click.option("--max-entry-r", type=float, default=0.35, show_default=True,
              help="rule 1: max R extension above ORB breakout")
@click.option("--min-wall-dist", type=float, default=1.5, show_default=True,
              help="rule 2: min % distance to STRONG option wall")
@click.option("--no-htf", is_flag=True, help="disable rule 3 daily HTF alignment")
@click.option("--min-vol", type=int, default=3000, show_default=True,
              help="rule 4: min option volume")
@click.option("--min-oi", type=int, default=2000, show_default=True,
              help="rule 4: min option open interest")
@click.option("--max-spread", type=float, default=0.60, show_default=True,
              help="rule 4: max bid-ask spread %")
@click.option("--max-iv-rv", type=float, default=1.05, show_default=True,
              help="rule 5: max ATM IV / RV20 ratio")
@click.option("--max-iv-pctile", type=float, default=None,
              help="opt-in S1 gate: max ATM IV percentile rank (0..1) vs trailing chain panel")
@click.option("--min-top-lots", type=float, default=2.0, show_default=True,
              help="rule 4b: min top-book depth in lots (when bid/ask qty & lot size available)")
@click.option("--max-cost-pct", type=float, default=3.0, show_default=True,
              help="rule 4d: max estimated rupee RT charges as % of 1-lot premium")
@click.option("--max-delivery", type=float, default=None,
              help="opt-in rule 6: veto names with yesterday delivery % above this cap")
@click.option("--losing-time-stop", type=float, default=0.0, show_default=True,
              help="opt-in fraction of remaining session after which losing options exit early")
@click.option("--max-chase", type=float, default=0.75, show_default=True,
              help="ORB breakout-bar chase cap as multiple of opening range width (0 disables)")
@click.option("--stop-mode", default="midpoint_on_wide", show_default=True,
              type=click.Choice(["opposite", "midpoint", "midpoint_on_wide"]),
              help="ORB underlying stop mode")
@click.option("--min-dte-index", type=int, default=5, show_default=True,
              help="minimum DTE for index contracts (5 avoids <4 DTE gamma whipsaws)")
@click.option("--min-rv20", type=float, default=11.0, show_default=True,
              help="minimum causal 20d RV% (0 disables)")
@click.option("--max-idx-rv20", type=float, default=22.0, show_default=True,
              help="maximum causal 20d RV% on indices (0 disables)")
@click.option("--engine", default="orb", show_default=True,
              type=click.Choice(["orb", "donchian", "both"]),
              help="setup engine ('both' checks ORB plus 14-DTE index Donchian breakouts)")
@click.option("--confirm-close", is_flag=True,
              help="require candle close beyond opening range (fewer, higher-winrate entries)")
@click.option("--risk-pct", type=float, default=0.02, show_default=True,
              help="fraction of capital risked per option trade for lot sizing")
@click.option("--max-prem-pct", type=float, default=0.15, show_default=True,
              help="max fraction of capital deployed per option position")
@click.option("--capital", type=float, default=100_000.0, show_default=True,
              help="account capital in INR used for lot sizing and cost% estimates")
@click.option("--chain-source", default="auto", show_default=True,
              type=click.Choice(["auto", "nse", "dhan"]),
              help="option-chain feed source (auto falls back to Dhan if env credentials set)")
@click.option("--top-fo", type=int, default=100, show_default=True,
              help="scan NIFTY + top N liquid NSE F&O stocks when --symbols omitted (0 uses static 16)")
@click.option("--no-delivery", is_flag=True, help="skip prior-session NSE delivery % lookup")
@click.option("--no-sector", is_flag=True, help="skip sector relative strength lookup")
@click.option("--no-news", is_flag=True, help="skip Google News RSS catalyst check")
@click.option("--cached", is_flag=True, help="reuse cached 5m/1d bars instead of live fetch")
@click.option("--weak", is_flag=True,
              help="relaxed liquidity/spread thresholds for monthly stock options + liquid 0.45-0.70 delta strike picker (default: strict strong mode)")
@click.option("--approved-only", is_flag=True,
              help="show only approved setups with complete entry and exit plan")
@click.option("--json", "as_json", is_flag=True, help="emit machine-readable JSON")
@click.option("--log", "log_to", type=click.Path(path_type=Path),
              default=DEFAULT_SCAN_LOG, show_default=False,
              help="append every candidate (approved or vetoed) to this JSONL forward log "
                   "(default: data/scan_log.jsonl under the repo root)")
@click.option("--no-log", is_flag=True, help="do not write the forward scan log")
@_catch_data_error
def options_scan(market, style, config, symbols, max_entry_r, min_wall_dist,
                 no_htf, min_vol, min_oi, max_spread, max_iv_rv, max_iv_pctile,
                 min_top_lots, max_cost_pct, max_delivery, losing_time_stop, max_chase,
                 stop_mode, min_dte_index, min_rv20, max_idx_rv20, engine,
                 confirm_close, risk_pct, max_prem_pct, capital,
                 chain_source, top_fo, no_delivery, no_sector, no_news, cached, weak,
                 approved_only, as_json, log_to, no_log) -> None:
    """Scan live NSE F&O stocks and NIFTY for option-buying setups."""
    import json as _json
    from click.core import ParameterSource

    from .screener.options_scan import OptionFilterConfig, scan_live_options

    cfg = _cfg(market, style, config, ())
    syms = [s.strip() for s in symbols.split(",") if s.strip()] if symbols else None
    common_kw: Dict[str, Any] = {
        "max_chase_ratio": max_chase if max_chase > 0 else None,
        "stop_mode": stop_mode,
        "min_dte_index": min_dte_index,
        "min_rv20_pct": min_rv20 if min_rv20 > 0 else None,
        "max_rv20_pct_index": max_idx_rv20 if max_idx_rv20 > 0 else None,
        "confirm_close": confirm_close,
        "max_entry_r": max_entry_r,
        "min_strong_wall_dist_pct": min_wall_dist,
        "require_htf_alignment": not no_htf,
        "max_iv_rv_ratio": max_iv_rv,
        "max_iv_pctile": max_iv_pctile,
        "min_top_book_lots": min_top_lots,
        "max_cost_pct_of_prem": max_cost_pct,
        "max_prev_delivery_pct": max_delivery,
        "losing_time_stop_fraction": losing_time_stop,
        "capital": capital,
        "risk_per_trade": risk_pct,
        "max_premium_pct": max_prem_pct,
        "include_delivery": not no_delivery,
        "include_sector_rs": (not cached) and (not no_sector),
        "include_news": (not cached) and (not no_news),
    }
    if weak:
        ctx = click.get_current_context(silent=True)
        def _explicit(param: str) -> bool:
            return ctx is not None and ctx.get_parameter_source(param) == ParameterSource.COMMANDLINE
        if _explicit("min_vol"):
            common_kw["min_option_volume"] = min_vol
            common_kw["stock_min_option_volume"] = min_vol
        if _explicit("min_oi"):
            common_kw["min_option_oi"] = min_oi
            common_kw["stock_min_option_oi"] = min_oi
        if _explicit("max_spread"):
            common_kw["max_spread_pct"] = max_spread
            common_kw["stock_max_spread_pct"] = max_spread
        rules = OptionFilterConfig.weak(**common_kw)
    else:
        rules = OptionFilterConfig(
            min_option_volume=min_vol,
            min_option_oi=min_oi,
            max_spread_pct=max_spread,
            **common_kw,
        )
    http = _chain_client()
    with console.status("scanning live option-buying setups..."):
        rows, errors = scan_live_options(
            cfg, syms, http=http, rules=rules, use_cache=cached,
            chain_source=chain_source, signal_engine=engine,
            top_fo=0 if cached else top_fo,
        )

    if not no_log and rows:
        n_logged = append_scan_log(log_to, rows, tier="WEAK" if weak else "STRONG")
        if n_logged and not as_json:
            console.print(
                f"[dim]{n_logged} candidate row(s) appended to {log_to} - "
                f"`veto_audit` scores these against forward returns later[/dim]"
            )

    if as_json:
        out_payload: Dict[str, Any] = {
            "approved": [r.to_dict() for r in rows if r.approved],
            "errors": errors,
        }
        if not approved_only:
            out_payload["all"] = [r.to_dict() for r in rows]
        click.echo(_json.dumps(out_payload, indent=2, default=str))
        return

    approved = [r for r in rows if r.approved]
    vetoed = [r for r in rows if not r.approved]

    def _contract_lbl(r) -> str:
        if r.strike is None or not r.option_type:
            return "-"
        k_lbl = int(r.strike) if float(r.strike).is_integer() else r.strike
        return f"{r.expiry or ''} {k_lbl} {r.option_type}".strip()

    def _opt_price_lbl(r) -> str:
        if r.option_ltp is None:
            return "-"
        if r.bid and r.ask:
            return f"{r.option_ltp:,.2f} ({r.bid:,.2f}/{r.ask:,.2f})"
        return f"{r.option_ltp:,.2f}"

    def _lots_depth_lbl(r) -> str:
        if r.recommended_lots is not None and r.top_book_lots is not None:
            return f"{r.recommended_lots}L ({r.top_book_lots:.1f}L)"
        if r.recommended_lots is not None:
            return f"{r.recommended_lots}L"
        if r.top_book_lots is not None:
            return f"- ({r.top_book_lots:.1f}L)"
        return "-"

    def _zone_lbl(lo, hi, prefix: str = "") -> str:
        if lo is None or hi is None:
            return "-"
        return f"{prefix}{lo:,.2f}-{hi:,.2f}"

    def _flow_lbl(r) -> str:
        wf = getattr(r, "wall_flow", None)
        pcr_o = getattr(r, "oi_pcr", None)
        pcr_v = getattr(r, "vol_pcr", None)
        if not wf and pcr_o is None:
            return "-"
        pcr_txt = f"{pcr_o:.2f}" if pcr_o is not None else "-"
        if pcr_v is not None:
            pcr_txt = f"{pcr_txt}/{pcr_v:.2f}"
        return f"{wf or '-'} ({pcr_txt})"

    cols = (
        ("symbol", "left", 0), ("action", "center", 0), ("contract", "left", 0),
        ("opt_ltp (bid/ask)", "right", 0), ("buy_limit", "right", 0),
        ("delta", "right", 1), ("iv/rv", "right", 1),
        ("spread%", "right", 1), ("curR", "right", 0),
        ("spot_stop", "right", 2), ("prem_stop", "right", 1), ("prem_tgt", "right", 2),
        ("flow (pcr oi/vol)", "left", 2), ("lots(depth)", "right", 3), ("cost%", "right", 3),
    )
    body = []
    for r in approved:
        sym_lbl = r.symbol if getattr(r, "setup", "ORB") == "ORB" else f"{r.symbol} ({r.setup})"
        sl_px = r.entry_prem_stop if r.entry_prem_stop is not None else r.premium_stop
        tp_px = r.entry_prem_target if r.entry_prem_target is not None else r.premium_target
        body.append([
            sym_lbl, f"[bold green]{r.action}[/bold green]", _contract_lbl(r),
            _opt_price_lbl(r), _cell(r.opt_entry_limit),
            _cell(r.delta), _cell(r.iv_rv_ratio),
            _cell(r.spread_pct), _pct(r.cur_r),
            _cell(r.underlying_stop), _cell(sl_px), _cell(tp_px),
            _flow_lbl(r), _lots_depth_lbl(r), _cell(r.cost_pct_of_prem),
        ])
    _print_fitted(
        f"Approved option-buying picks ({len(approved)}/{len(rows)})", cols, body,
        hint="`--json` prints every field",
    )

    if approved:
        _print_option_execution_plans(approved, title="Execution Plan (Approved):")

    if vetoed and not approved_only:
        cols = (
            ("symbol", "left", 0), ("action", "center", 0), ("contract", "left", 0),
            ("opt_ltp", "right", 0), ("buy_limit", "right", 0),
            ("prem_stop", "right", 2), ("prem_tgt", "right", 2),
            ("curR", "right", 1), ("iv/rv", "right", 2), ("vetoes", "left", -1),
        )
        body = []
        for r in vetoed:
            sl_px = r.entry_prem_stop if r.entry_prem_stop is not None else r.premium_stop
            tp_px = r.entry_prem_target if r.entry_prem_target is not None else r.premium_target
            body.append([
                r.symbol, r.action, _contract_lbl(r),
                _cell(r.option_ltp), _cell(r.opt_entry_limit),
                _cell(sl_px), _cell(tp_px),
                _pct(r.cur_r), _cell(r.iv_rv_ratio), ", ".join(r.vetoes),
            ])
        _print_fitted("Filtered / vetoed candidates (with contract & option price)",
                      cols, body, hint="`--json` prints every field", wrap=("vetoes",))
    if not approved and not approved_only:
        near_miss = [
            r for r in vetoed
            if r.option_ltp is not None and r.vetoes
            and all(v.startswith("extended_entry") for v in r.vetoes)
        ]
        if near_miss:
            console.print("\n[yellow]No fresh entries passed all rules right now; "
                          "pullback watchlist (only vetoed for extension):[/yellow]")
            for r in near_miss[:3]:
                sl_px = r.entry_prem_stop if r.entry_prem_stop is not None else r.premium_stop
                tp_px = r.entry_prem_target if r.entry_prem_target is not None else r.premium_target
                console.print(
                    f"  • [bold]{r.symbol} {r.action}[/bold]: {_contract_lbl(r)} "
                    f"(now ₹{_cell(r.option_ltp)}, Delta {_cell(r.delta)}, IV/RV {_cell(r.iv_rv_ratio)}) | "
                    f"BUY LIMIT on pullback @ ₹{_cell(r.opt_entry_limit)} (opt zone ₹{_zone_lbl(r.opt_entry_low, r.opt_entry_high)}, "
                    f"spot {_zone_lbl(r.spot_entry_low, r.spot_entry_high)}) | "
                    f"EXIT: SL spot={_cell(r.underlying_stop)} OR opt=₹{_cell(sl_px)} | TGT opt=₹{_cell(tp_px)} or 15:25 IST"
                f" | limit: {r.opt_fill_status or 'unknown'}"
                )
    if errors:
        console.print(f"[yellow]errors ({len(errors)}): {errors}[/yellow]")


@options_cmd.command("audit")
@click.option("--log", "log_to", type=click.Path(path_type=Path),
              default=DEFAULT_SCAN_LOG, show_default=False,
              help="JSONL scan log written by `tvlab options scan`")
@click.option("--market", default="indian_equities", show_default=True)
@click.option("--style", default="intraday", show_default=True)
@click.option("--data-source", default=None,
              help="override bar source when fetching session closes (default: nse / yahoo_chart)")
@click.option("--cached", is_flag=True, help="use cached bars only (no network)")
@click.option("--json", "as_json", is_flag=True, help="emit machine-readable JSON")
@_catch_data_error
def options_audit(log_to, market, style, data_source, cached, as_json) -> None:
    """Score logged scan vetoes against directional session-close forward returns."""
    import json as _json
    from .data.store import DataStore
    from .screener.options_scan import INDEX_YF_MAP
    from .screener.scan_log import (
        forward_bp_from_bars,
        load_scan_log,
        plan_fill_rate,
        veto_audit,
    )

    log_df = load_scan_log(log_to)
    if log_df.empty:
        console.print(f"[yellow]{log_to} has no rows[/yellow] - run `tvlab options scan` first")
        return

    cfg = _cfg(market, style, None, (), data_source)
    store = DataStore(cfg)
    syms = sorted({str(s).strip() for s in log_df["symbol"].dropna() if str(s).strip()})
    bars_by_symbol: Dict[str, pd.DataFrame] = {}
    for sym in syms:
        is_idx = sym in INDEX_YF_MAP
        yf_sym = INDEX_YF_MAP.get(sym, f"{sym}.NS")
        src = data_source or ("yahoo_chart" if is_idx else "nse")
        try:
            bars_by_symbol[sym] = store.ohlcv(yf_sym, cfg.timeframe.execution,
                                              use_cache=cached, source=src)
        except Exception:  # noqa: BLE001
            continue

    fwd = forward_bp_from_bars(log_df, bars_by_symbol)
    audit = veto_audit(log_df, fwd)
    fill = plan_fill_rate(log_df)

    if as_json:
        click.echo(_json.dumps({
            "rows": int(len(log_df)),
            "sessions": int(log_df["session"].nunique()),
            "scored_pairs": int(len(fwd)),
            "plan_fill_rate": fill,
            "veto_audit": audit.to_dict(orient="records"),
        }, indent=2, default=str))
        return

    console.print(
        f"[bold]Scan log audit[/bold] - {len(log_df)} row(s) across "
        f"{log_df['session'].nunique()} session(s), {len(fwd)} directional pair(s) scored"
    )
    console.print(
        f"Limit fill rate: {fill['filled']}/{fill['passive_plans']} passive plans "
        f"({fill['fill_rate_pct']}%)"
    )
    if audit.empty:
        console.print("[yellow]No veto rows could be paired with session bars.[/yellow]")
        return

    t = Table(title="Veto audit (delta_bp = vetoed_mean_bp - passed_mean_bp)")
    for col in audit.columns:
        t.add_column(col, justify="left" if col == "veto" else "right")
    for _, r in audit.iterrows():
        t.add_row(*[_cell(r[c]) for c in audit.columns])
    console.print(t)


def _pct(v: Optional[float]) -> str:
    """Signed percentage, or '-' when the value is missing.

    Missing is common and meaningful here: a symbol can have a fitted support and
    no resistance above price, and rendering that as 0.00 would claim the market
    is sitting exactly on a line it is nowhere near.
    """
    if v is None or not np.isfinite(v):
        return "-"
    return f"{v:+.2f}"


def _cell(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return "-" if not np.isfinite(v) else f"{v:,.3f}"
    if isinstance(v, (np.integer,)):
        return str(int(v))
    if isinstance(v, (np.floating,)):
        return "-" if not np.isfinite(v) else f"{float(v):,.3f}"
    return str(v)


def _text_width(text: str) -> int:
    """Rendered width of a cell; markup such as ``[bold]`` takes no columns."""
    return len(Text.from_markup(text).plain)


def _print_fitted(
    title: str,
    columns: Sequence[Tuple[str, str, int]],
    rows: Sequence[Sequence[str]],
    *,
    hint: str,
    wrap: Sequence[str] = (),
) -> None:
    """Print a table that stays readable at the terminal's real width.

    Rich can only wrap or truncate a table wider than the console, and numeric
    columns have to be ``no_wrap`` (a wrapped "1.17" splits into two rows), so it
    truncates every cell at once: a 14-column scan table at 80 columns renders as
    "co…". Each column therefore carries a drop rank. The highest rank goes
    first, and the table sheds columns until it fits rather than shredding all of
    them; rank 0 columns are dropped only as a last resort, right to left, and a
    negative rank never drops. ``wrap`` names columns allowed to wrap - long
    prose such as the veto list - are counted at their longest unbreakable
    piece, so they absorb the squeeze instead of pushing neighbours out.
    """
    def _natural(index: int, name: str) -> int:
        """Width of the widest cell; a folding column counts its longest piece."""
        cells = [row[index] for row in rows]
        if name in wrap:
            # rich breaks on spaces, so the ', '-joined items are the units it
            # cannot split: more of them breaks the list over lines, it does not
            # widen the column.
            cells = [piece for cell in cells for piece in cell.split(', ')]
        return max([_text_width(name)] + [_text_width(c) for c in cells])

    natural = [_natural(i, c[0]) for i, c in enumerate(columns)]
    hidden: List[str] = []
    while True:
        shown = [i for i, c in enumerate(columns) if c[0] not in hidden]
        if len(shown) <= 1:
            break
        # rich pads each column by one space either side and draws a border
        # between columns and at both edges.
        if sum(natural[i] + 2 for i in shown) + len(shown) + 1 <= console.width:
            break
        droppable = [i for i in shown if columns[i][2] >= 0]
        if not droppable:
            break
        # a negative rank never drops; ties drop from the right
        hidden.append(columns[max(reversed(droppable), key=lambda i: columns[i][2])][0])
    t = Table(title=title)
    for name, justify, _rank in columns:
        if name not in hidden:
            # a long token such as "low_option_volume(1826<3000)" has no space
            # to break on, so fold it rather than truncate the veto list.
            t.add_column(name, justify=justify, no_wrap=name not in wrap,
                         overflow="fold" if name in wrap else "ellipsis")
    for row in rows:
        t.add_row(*[cell for cell, col in zip(row, columns) if col[0] not in hidden])
    console.print(t)
    if hidden:
        console.print(f"[dim]{console.width} columns: hid {', '.join(hidden)}; {hint}[/dim]")


def _print_market_clock(cfg: AppConfig) -> None:
    """State the clock and annualisation an MCX result rests on before printing it.

    A session strategy's numbers are only meaningful against the session they were
    measured in, and MCX is the market where the default assumption is wrong twice
    over: the session is 14.5 hours rather than 6.25, and the close is 23:30 rather
    than 15:30. Printing both, next to the contracts actually loaded, is what makes
    a report checkable instead of merely plausible.
    """
    from .data.base import MARKET_HOURS_PER_YEAR, bars_per_year, market_clock, normalise_market
    from .data.mcx import parse_contract

    if normalise_market(cfg.universe.market) != "mcx":
        return
    tz, open_min, exit_min = market_clock(cfg.universe.market)
    if tz is None or open_min is None or exit_min is None:
        return
    cls = normalise_market(cfg.universe.market)
    bpy = bars_per_year(cfg.timeframe.execution, cfg.universe.market)
    hours = MARKET_HOURS_PER_YEAR[cls] / 252.0
    def _hm(minute: int) -> str:
        return f"{minute // 60:02d}:{minute % 60:02d}"

    # the session ends on the bar AFTER the last one a trade may hold
    console.print(
        f"[bold]Market[/bold] {cfg.universe.market} ({cfg.universe.exchange}, "
        f"{cfg.universe.quote_currency}) - session {_hm(open_min)}-{_hm(exit_min + 5)} "
        f"{tz}, flat by {_hm(exit_min)}"
    )
    console.print(
        f"       annualisation {bpy:,.0f} {cfg.timeframe.execution} bars/yr "
        f"({hours:g}h x 252 sessions)"
    )
    contracts = [c for c in (parse_contract(s) for s in cfg.universe.symbols) if c]
    if contracts:
        console.print("       contracts " + ", ".join(
            f"{c.symbol} -> {c.label}" for c in contracts))
    else:
        console.print(
            "[yellow]       no symbol parses as an MCX contract (e.g. GOLD27FEB); "
            "the universe looks like underlyings or continuous series[/yellow]"
        )
    console.print()


@cli.group("delivery")
def delivery() -> None:
    """Weekly fundamental shortlist & 1W-1M Top-500 equity delivery swing tools."""


@delivery.command("weekly")
@click.option("--min-mcap", type=float, default=3000.0, show_default=True,
              help="min market cap in INR crores")
@click.option("--min-roe", type=float, default=10.0, show_default=True,
              help="min ROE %")
@click.option("--blackout-days", type=int, default=7, show_default=True,
              help="exclude stocks reporting earnings within N days")
@click.option("--out", "out_path", type=click.Path(path_type=Path), default=None,
              help="watchlist JSON path (default: data/watchlists/nifty500_delivery_weekly.json)")
@click.option("--json", "as_json", is_flag=True, help="emit machine-readable JSON")
@_catch_data_error
def delivery_weekly(min_mcap, min_roe, blackout_days, out_path, as_json) -> None:
    """Refresh the weekly sector-aware NIFTY 500 fundamental watchlist."""
    import json as _json
    from .screener.delivery_swing import (
        DEFAULT_WEEKLY_WATCHLIST,
        DeliveryWatchlistConfig,
        refresh_weekly_watchlist,
    )

    wcfg = DeliveryWatchlistConfig(
        min_market_cap_cr=min_mcap,
        min_roe_pct=min_roe,
        earnings_blackout_days=blackout_days,
    )
    target = out_path or DEFAULT_WEEKLY_WATCHLIST
    with console.status("refreshing NIFTY 500 weekly fundamental watchlist..."):
        payload = refresh_weekly_watchlist(cfg=wcfg, out_path=target)

    if as_json:
        click.echo(_json.dumps(payload, indent=2, default=str))
        return

    console.print(
        f"[bold green]Weekly Watchlist Updated[/bold green] ({payload['as_of_date']} -> valid until {payload['valid_until']})"
    )
    console.print(
        f"  {payload['nse_index']}: {payload['passed_count']} / {payload['snapshots_fetched']} passed "
        f"(Finance={payload['finance_passed']}, Non-Finance={payload['non_finance_passed']})"
    )
    console.print(f"  Saved: {target}")
    if payload.get("veto_summary"):
        console.print(f"  Filtered out: {payload['veto_summary']}")


@delivery.command("scan")
@click.option("--symbols", default=None,
              help="comma-separated NSE symbols (default: cached weekly NIFTY 500 shortlist)")
@click.option("--capital", type=float, default=100_000.0, show_default=True,
              help="account capital in INR used for slot sizing")
@click.option("--max-slots", type=int, default=8, show_default=True,
              help="max open portfolio positions (slot = capital / max_slots)")
@click.option("--max-per-sector", type=int, default=2, show_default=True,
              help="max picks selected from the same sector")
@click.option("--min-turnover", type=float, default=15.0, show_default=True,
              help="min 20d median daily traded value in INR crores")
@click.option("--max-gap", type=float, default=1.5, show_default=True,
              help="max % open gap above ref close for next-session entry")
@click.option("--refresh-weekly", is_flag=True,
              help="force-refresh the weekly NIFTY 500 fundamental watchlist first")
@click.option("--live-bar", is_flag=True,
              help="include today's forming daily bar before 15:30 IST (default: completed sessions only)")
@click.option("--cached", is_flag=True, help="reuse cached 1d bars instead of network fetch")
@click.option("--approved-only", is_flag=True,
              help="show only approved setups with complete entry and exit plan")
@click.option("--json", "as_json", is_flag=True, help="emit machine-readable JSON")
@_catch_data_error
def delivery_scan(symbols, capital, max_slots, max_per_sector, min_turnover,
                  max_gap, refresh_weekly, live_bar, cached, approved_only, as_json) -> None:
    """Scan Top-500 delivery universe for 1W-1M Donchian(20)+RS20+Breadth & SMC Sweep setups."""
    import json as _json
    from .screener.delivery_swing import DeliveryScanConfig, scan_delivery_swing

    cfg = _cfg("indian_equities", "position", None, ())
    syms = [s.strip() for s in symbols.split(",") if s.strip()] if symbols else None
    scfg = DeliveryScanConfig(
        min_turnover_cr=min_turnover,
        max_open_gap_pct=max_gap,
        capital=capital,
        max_slots=max_slots,
        max_per_sector=max_per_sector,
    )
    with console.status("scanning Top-500 1W-1M delivery swing setups..."):
        rows, meta = scan_delivery_swing(
            cfg, syms, use_cache=cached, refresh_weekly=refresh_weekly,
            scan_cfg=scfg, include_live_bar=live_bar,
        )

    if as_json:
        out_payload: Dict[str, Any] = {
            "approved": [r.to_dict() for r in rows if r.approved],
            "selected": [r.to_dict() for r in rows if r.portfolio_selected],
            "meta": meta,
        }
        if not approved_only:
            out_payload["all"] = [r.to_dict() for r in rows]
        click.echo(_json.dumps(out_payload, indent=2, default=str))
        return

    b_pct = meta.get("breadth_pct")
    b_str = f"{b_pct:.1f}%" if b_pct is not None else "-"
    b_tag = "[green]ON (>=45%)[/green]" if meta.get("breadth_ok") else "[yellow]OFF (<45%, SMC_SWEEP only)[/yellow]"
    basis = "LIVE forming bar" if meta.get("live_bar") else "last completed daily close"
    console.print(
        f"[bold]1W-1M Delivery Swing Scan[/bold] | Bar: {meta.get('as_of_date') or '-'} ({basis}) | "
        f"Loaded: {meta.get('universe_loaded', 0)} stocks | Market Breadth: {b_str} -> Donchian {b_tag}"
    )

    approved = [r for r in rows if r.approved]
    vetoed = [r for r in rows if not r.approved]

    def _make_rows(items):
        out = []
        for r in items:
            tag = "* PICK" if r.portfolio_selected else ("OK" if r.approved else "-")
            rs_lbl = f"{r.rs_pct:.0f}%" if r.rs_pct is not None else "-"
            out.append([
                f"{tag} {r.symbol}" if tag != "-" else r.symbol,
                r.setup,
                r.sector[:18],
                rs_lbl,
                f"{r.close:,.2f}",
                f"{r.entry_ref:,.2f}..{r.entry_max_open:,.2f}",
                f"{r.stop_price:,.2f} (-{r.stop_pct:.1f}%)",
                f"{r.target_price:,.2f} (+{r.target_pct:.1f}%)",
                f"{r.max_hold_days}d",
                f"{r.recommended_shares} ({r.slot_notional_inr:,.0f})",
                ", ".join(r.vetoes) or "APPROVED",
            ])
        return out

    cols = [
        ("Symbol", "left", -1),
        ("Setup", "left", 1),
        ("Sector", "left", 3),
        ("RS%", "right", 0),
        ("Close", "right", -1),
        ("Next-Open Zone", "right", 0),
        ("Stop Loss", "right", 0),
        ("Target 2.5R", "right", 0),
        ("MaxHold", "right", 2),
        ("Qty (Slot INR)", "right", 2),
        ("Status / Vetoes", "left", 1),
    ]
    if approved:
        _print_fitted(
            f"APPROVED 1W-1M Delivery Signals ({len(approved)} total; '* PICK' respects {max_slots} slots & max {max_per_sector}/sector)",
            cols, _make_rows(approved), wrap={"Status / Vetoes"}, hint="pass --json for full rows",
        )
        _print_delivery_execution_plans(approved, title="Delivery Execution Plan (Approved):")
    else:
        console.print("[yellow]No approved 1W-1M delivery setups on this scan.[/yellow]")

    if vetoed and not approved_only:
        _print_fitted(
            f"Watchlist / Vetoed Breakouts ({len(vetoed)})",
            cols, _make_rows(vetoed[:20]), wrap={"Status / Vetoes"}, hint="pass --json for all vetoed rows",
        )


def _print_option_execution_plans(
    items: Sequence[Any],
    *,
    title: str = "Execution Plan (Approved):",
    tier_map: Optional[Mapping[Tuple[str, str], str]] = None,
) -> None:
    """Print complete entry, stop, target, and square-off details for approved options."""
    console.print(f"\n[green]{title}[/green]")
    for r in items:
        k_lbl = int(r.strike) if (r.strike is not None and float(r.strike).is_integer()) else r.strike
        c_lbl = f"{r.expiry or ''} {k_lbl or '-'} {r.option_type or ''}".strip()
        sl_px = r.entry_prem_stop if r.entry_prem_stop is not None else r.premium_stop
        tp_px = r.entry_prem_target if r.entry_prem_target is not None else r.premium_target
        lots_txt = f" | Qty={r.recommended_lots} lots" if r.recommended_lots else ""
        tier = (tier_map or {}).get((r.symbol, r.setup))
        tier_txt = f"[{tier}] " if tier else ""
        opt_zone = (
            f"₹{r.opt_entry_low:,.2f}-{r.opt_entry_high:,.2f}"
            if (r.opt_entry_low is not None and r.opt_entry_high is not None) else "-"
        )
        zone_lbl = (
            "breakout opt zone"
            if (r.cur_r is not None and r.cur_r < 0 and r.opt_entry_limit is not None
                and r.opt_entry_low is not None and r.opt_entry_limit < r.opt_entry_low)
            else "opt zone"
        )
        spot_zone = (
            f"{r.spot_entry_low:,.2f}-{r.spot_entry_high:,.2f}"
            if (r.spot_entry_low is not None and r.spot_entry_high is not None) else "-"
        )
        flow_txt = f" | flow={r.wall_flow}" if getattr(r, "wall_flow", None) else ""
        coa_txt = f" | COA={r.coa_regime}" if getattr(r, "coa_regime", None) else ""
        pcr_txt = f" (OI PCR={r.oi_pcr:.2f})" if getattr(r, "oi_pcr", None) is not None else ""
        sec_lbl = ""
        if getattr(r, "sector", None) and getattr(r, "sector_status", None):
            rs1w = getattr(r, "sector_rs_1w", None)
            rs_part = f", {rs1w:+.1f}% vs Nifty 1W" if rs1w is not None else ""
            sec_lbl = f" | Sector: {r.sector} ({r.sector_status}{rs_part})"
        console.print(
            f"  • {tier_txt}[bold]{r.symbol} {r.action}[/bold]: {c_lbl} (LTP ₹{_cell(r.option_ltp)}, Δ={_cell(r.delta)}, IV/RV={_cell(r.iv_rv_ratio)}){sec_lbl}\n"
            f"    ENTRY: BUY LIMIT @ ₹{_cell(r.opt_entry_limit)} ({zone_lbl} {opt_zone}, spot {spot_zone}, {r.opt_fill_status or 'unknown'}){lots_txt}\n"
            f"    EXIT:  SL spot={_cell(r.underlying_stop)} OR opt=₹{_cell(sl_px)} | TGT opt=₹{_cell(tp_px)} or 15:25 IST{flow_txt}{coa_txt}{pcr_txt}"
        )
        if getattr(r, "news_alert", None):
            console.print(f"    [yellow]NEWS GUARD: {r.news_alert}[/yellow]")


def _print_high_execution_plans(
    items: Sequence[Any],
    *,
    title: str = "High-Convexity Option Execution Plan (-high):",
) -> None:
    """Print entry limit, -35% SL, +50% TGT1 scale-out, and +90% TGT2 runner for -high picks."""
    console.print(f"\n[green]{title}[/green]")
    for r in items:
        k_lbl = int(r.strike) if (r.strike is not None and float(r.strike).is_integer()) else r.strike
        c_lbl = f"{r.expiry or ''} {k_lbl or '-'} {r.option_type or 'CE'}".strip()
        lots_txt = f" | Qty={r.recommended_lots} lots" if r.recommended_lots else ""
        rs_txt = f"RS {r.rs_pct:.0f}%" if r.rs_pct is not None else "RS -"
        sec_lbl = ""
        if getattr(r, "sector", None) and getattr(r, "sector_status", None):
            rs1w = getattr(r, "sector_rs_1w", None)
            rs_part = f", {rs1w:+.1f}% vs Nifty 1W" if rs1w is not None else ""
            sec_lbl = f" | Sector: {r.sector} ({r.sector_status}{rs_part})"
        console.print(
            f"  • [HIGH] [bold]{r.symbol} {r.action}[/bold] ({r.trigger}, {rs_txt}): {c_lbl} "
            f"(LTP ₹{_cell(r.option_ltp)}, Bid/Ask ₹{_cell(r.bid)}/₹{_cell(r.ask)}, spr={_cell(r.spread_pct)}%, "
            f"Vol={r.option_volume:,d}, OI={r.option_oi:,d}, Δ={_cell(r.delta)}, IV/RV={_cell(r.iv_rv_ratio)}){sec_lbl}\n"
            f"    ENTRY: BUY LIMIT @ ₹{_cell(r.opt_entry_limit)} (Spot ₹{r.spot:,.2f}){lots_txt}\n"
            f"    EXIT:  SL spot={_cell(r.spot_stop)} OR opt=₹{_cell(r.prem_stop)} (-35%) | "
            f"TGT1 (+50%)=₹{_cell(r.prem_target1)} | TGT2 (+90%)=₹{_cell(r.prem_target2)} | "
            f"flow={r.wall_flow or '-'} (OI PCR={_cell(r.oi_pcr)})"
        )
        if getattr(r, "news_alert", None):
            console.print(f"    [yellow]NEWS GUARD: {r.news_alert}[/yellow]")


def _print_delivery_execution_plans(
    items: Sequence[Any],
    *,
    title: str = "Delivery Swing Execution Plan (Approved):",
    overlay_map: Optional[Mapping[str, Any]] = None,
) -> None:
    """Print complete next-open entry zone, ATR stop, 2.5R target, and hold horizon."""
    console.print(f"\n[green]{title}[/green]")
    for r in items:
        pick_lbl = "* PICK" if r.portfolio_selected else "APPROVED"
        rs_txt = f"RS {r.rs_pct:.0f}%" if r.rs_pct is not None else "RS -"
        exit_rule = "10d low trail / " if r.setup == "DONCHIAN_20" else ""
        qty_txt = f"Qty={r.recommended_shares} sh (₹{r.slot_notional_inr:,.0f}, est RT ₹{r.est_rt_cost_inr:,.0f})"
        sec_st = getattr(r, "sector_status", None)
        sec_rs = f" [{sec_st}]" if sec_st else ""
        console.print(
            f"  • [{pick_lbl}] [bold]{r.symbol}[/bold] ({r.setup}, {r.sector}{sec_rs}, {rs_txt})\n"
            f"    ENTRY: Next 09:15 Open <= ₹{r.entry_max_open:,.2f} (ref close ₹{r.close:,.2f}, cancel if gap > +1.5%) | {qty_txt}\n"
            f"    EXIT:  SL ₹{r.stop_price:,.2f} (-{r.stop_pct:.1f}%) | TGT ₹{r.target_price:,.2f} (+{r.target_pct:.1f}%, 2.5R) | {exit_rule}Max Hold {r.max_hold_days}d"
        )
        if getattr(r, "news_alert", None):
            console.print(f"    [yellow]NEWS GUARD: {r.news_alert}[/yellow]")
        ov = (overlay_map or {}).get(r.symbol)
        if ov and ov.fo_eligible and ov.option_ltp is not None:
            k_lbl = int(ov.strike) if (ov.strike is not None and float(ov.strike).is_integer()) else ov.strike
            sl_opt = round(ov.option_ltp * 0.60, 2)
            tgt_opt = round(ov.option_ltp * 2.00, 2)
            console.print(
                f"    F&O ALT: {ov.expiry or ''} {k_lbl} CE ({ov.dte or '-'}d) | LTP ₹{ov.option_ltp:,.2f} "
                f"(Δ={_cell(ov.delta)}, spr={_cell(ov.spread_pct)}%, IV/RV={_cell(ov.iv_rv_ratio)}, flow={ov.wall_flow or '-'}) | "
                f"Opt SL ₹{sl_opt:,.2f} / TGT ₹{tgt_opt:,.2f}"
            )


def _live_btst_feed(creds_file: Path):
    """The Fyers quote feed for the BTST watch, or ``None`` when it cannot sign in.

    The watch is informational, so a missing session falls back to the cached
    bars instead of failing the whole global scan.
    """
    from .data.fyers import load_quote_feed

    try:
        feed = load_quote_feed(creds_file=creds_file)
    except Exception as exc:  # noqa: BLE001 - the watch is optional, the scan is not
        console.print(f"BTST watch: no Fyers feed ({exc}); using cached bars")
        return None
    if feed.credentials is None:
        console.print("BTST watch: no Fyers credentials; using cached bars "
                      "(set FYERS_APP_ID/FYERS_SECRET_ID/FYERS_PIN or pass --fyers-creds)")
        return None
    if not feed.ensure_session():
        console.print("BTST watch: no Fyers session; using cached bars "
                      "(set FYERS_FY_ID/FYERS_PIN/FYERS_TOTP_SECRET, or run scripts/fyers_login.py)")
        return None
    return feed


@cli.command("global")
@click.option("--top-fo", type=int, default=100, show_default=True,
              help="NIFTY + top N liquid F&O names for intraday & high option scans")
@click.option("--capital", type=float, default=100_000.0, show_default=True,
              help="account capital in INR for lot & delivery slot sizing")
@click.option("--max-slots", type=int, default=8, show_default=True,
              help="max delivery swing slots (slot = capital / max_slots)")
@click.option("--max-per-sector", type=int, default=2, show_default=True,
              help="max delivery swing picks per sector")
@click.option("--refresh-weekly", is_flag=True,
              help="force-refresh weekly NIFTY 500 fundamental shortlist first")
@click.option("--live-bar", is_flag=True,
              help="include today's forming 1d candle before 15:30 IST in delivery swing")
@click.option("--with-btst", is_flag=True,
              help="include +1%..+8% F&O BTST watch (live Fyers quotes, else cached bars)")
@click.option("--fyers-creds", type=click.Path(path_type=Path),
              default=Path("data/cache/creds.env"), show_default=True,
              help="Fyers creds.env used for the live BTST watch quotes")
@click.option("--no-swing-options", is_flag=True,
              help="skip fetching monthly F&O option quotes for delivery picks")
@click.option("--approved-only", is_flag=True,
              help="omit watchlists and show only approved picks with Entry/Exit plans")
@click.option("--cached", is_flag=True, help="reuse cached OHLCV bars")
@click.option("--no-log", is_flag=True, help="do not append option scan rows to scan_log.jsonl")
@click.option("--out", "out_path", type=click.Path(path_type=Path), default=None,
              help="optional path to write consolidated JSON report")
@click.option("--json", "as_json", is_flag=True, help="emit machine-readable JSON")
@_catch_data_error
def global_scan_cmd(top_fo, capital, max_slots, max_per_sector, refresh_weekly,
                    live_bar, with_btst, no_swing_options, approved_only, cached, no_log,
                    out_path, as_json, fyers_creds) -> None:
    """Run all NSE option, LTP/COA flow, and Top-500 1W-1M delivery scanners in one pass."""
    import json as _json
    from .screener.global_scan import run_global_scan

    cfg_intra = _cfg("indian_equities", "intraday", None, ())
    cfg_deliv = _cfg("indian_equities", "position", None, ())
    http = _chain_client()
    # BTST is the one section measured on the closing print, so it is the one
    # that wants a live quote feed; without a session it keeps the cached bars.
    quote_feed = _live_btst_feed(fyers_creds) if (with_btst and not approved_only) else None

    with console.status("running global NSE scan (index COA + options strong/weak + Top-500 delivery)..."):
        report = run_global_scan(
            cfg_intra, cfg_deliv,
            http=http,
            top_fo=top_fo,
            capital=capital,
            max_slots=max_slots,
            max_per_sector=max_per_sector,
            refresh_weekly=refresh_weekly,
            include_live_bar=live_bar,
            with_btst=False if approved_only else with_btst,
            quote_feed=quote_feed,
            include_swing_options=not no_swing_options,
            use_cache=cached,
            include_sector_rs=not cached,
            include_news=not cached,
        )

    if not no_log:
        if getattr(report, "options_all_strong", None):
            append_scan_log(DEFAULT_SCAN_LOG, report.options_all_strong, tier="STRONG")
        if report.options_all_weak:
            append_scan_log(DEFAULT_SCAN_LOG, report.options_all_weak, tier="WEAK")
        if getattr(report, "high_all", None):
            append_scan_log(DEFAULT_SCAN_LOG, report.high_all, tier="HIGH")

    payload = report.to_dict()
    if approved_only:
        payload["options"].pop("short_covering", None)
        payload["options"].pop("near_misses", None)
        payload["options"].pop("high_near_misses", None)
        payload["btst_watch"] = []
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_json.dumps(payload, indent=2, default=str), encoding="utf-8")

    if as_json:
        click.echo(_json.dumps(payload, indent=2, default=str))
        return

    dm = report.delivery_meta or {}
    b_pct = dm.get("breadth_pct")
    b_lbl = f"{b_pct:.1f}% ({'ON >=45%' if dm.get('breadth_ok') else 'OFF <45%'})" if b_pct is not None else "-"
    console.print(
        f"\n[bold cyan]TVLAB GLOBAL NSE SCAN[/bold cyan] | As-of: {report.as_of_ist} IST | "
        f"NIFTY 500 Breadth: {b_lbl} | Errors: {len(report.errors)}"
    )

    # 1. Index LTP / COA / PCR
    if report.index_ltp:
        idx_cols = [
            ("Symbol", "left", -1), ("Exp (DTE)", "left", 2), ("Spot", "right", -1),
            ("Sup / Res", "center", 1), ("COA", "center", 2), ("EOS / EOR", "center", 2),
            ("PCR OI/Vol", "right", 0), ("ΔPE-ΔCE (Bias)", "left", 0),
        ]
        idx_rows = []
        for r in report.index_ltp:
            pcr_s = f"{r.get('oi_pcr') or '-'}/{r.get('vol_pcr') or '-'}"
            bias = r.get("net_writer_bias")
            note = r.get("writer_bias_note") or (
                "SUPPORTS CE/CAPS PE" if isinstance(bias, (int, float)) and bias > 0
                else ("CAPS CE/FAVORS PE" if isinstance(bias, (int, float)) and bias < 0 else "NEUTRAL")
            )
            bias_s = f"{int(bias):+,d} ({note})" if isinstance(bias, (int, float)) else "-"
            idx_rows.append([
                str(r.get("symbol") or "-"),
                f"{r.get('expiry') or '-'} ({r.get('dte') if r.get('dte') is not None else '-'}d)",
                _cell(r.get("spot")),
                f"{_cell(r.get('sup_strike'))} / {_cell(r.get('res_strike'))}",
                str(r.get("coa_regime") or "-"),
                f"{_cell(r.get('eos'))} / {_cell(r.get('eor'))}",
                pcr_s,
                bias_s,
            ])
        _print_fitted("1. Index Chain Positioning (NSE Indices)", idx_cols, idx_rows, hint="pass --json")

    if getattr(report, "sector_rs", None):
        leaders = [f"{r['sector']} ({r['rs_vs_nifty_1w']:+.1f}%)" for r in report.sector_rs if r.get("status") == "LEADING" and r.get("rs_vs_nifty_1w") is not None][:4]
        laggards = [f"{r['sector']} ({r['rs_vs_nifty_1w']:+.1f}%)" for r in reversed(report.sector_rs) if r.get("status") == "LAGGING" and r.get("rs_vs_nifty_1w") is not None][:4]
        if leaders or laggards:
            console.print(
                f"   [dim]Sector RS (1W vs NIFTY):[/dim] "
                f"[green]Leading:[/green] {', '.join(leaders) or '-'} | "
                f"[red]Lagging:[/red] {', '.join(laggards) or '-'}"
            )

    def _short_flow(wf: Optional[str]) -> str:
        return {
            "CALL_SHORT_COVERING": "CALL_COVER",
            "PUT_SHORT_COVERING": "PUT_COVER",
            "PUT_SUPPORT_BUILD": "PUT_BUILD",
            "CALL_WRITING_CAP": "CALL_CAP",
            "CALL_RESISTANCE_BUILD": "CALL_RES",
            "PUT_WRITING_FLOOR": "PUT_FLOOR",
            "CALL_UNWINDING": "CALL_UNW",
            "PUT_UNWINDING": "PUT_UNW",
        }.get(wf or "", wf or "-")

    # 2. Intraday Option Buying (Strong + Weak)
    opt_picks = [(r, "STRONG") for r in report.options_strong_approved] + [
        (r, "WEAK") for r in report.options_weak_approved
    ]
    if opt_picks:
        opt_cols = [
            ("Tier", "center", 0), ("Symbol", "left", -1), ("Action", "center", -1),
            ("Contract", "left", 0), ("LTP", "right", 0), ("Limit", "right", -1),
            ("Spot SL", "right", 1), ("Opt SL / TGT", "right", 0),
            ("IV/RV", "right", 2), ("curR", "right", 1), ("Flow (PCR)", "left", 0),
        ]
        opt_rows = []
        for r, tier in opt_picks:
            sl_px = r.entry_prem_stop if r.entry_prem_stop is not None else r.premium_stop
            tp_px = r.entry_prem_target if r.entry_prem_target is not None else r.premium_target
            k_lbl = int(r.strike) if (r.strike is not None and float(r.strike).is_integer()) else r.strike
            opt_rows.append([
                f"[bold green]{tier}[/bold green]" if tier == "STRONG" else f"[cyan]{tier}[/cyan]",
                r.symbol if r.setup == "ORB" else f"{r.symbol}({r.setup})",
                r.action,
                f"{r.expiry or ''} {k_lbl or '-'} {r.option_type or ''}".strip(),
                _cell(r.option_ltp),
                _cell(r.opt_entry_limit),
                _cell(r.underlying_stop),
                f"{_cell(sl_px)}/{_cell(tp_px)}",
                _cell(r.iv_rv_ratio),
                _pct(r.cur_r),
                f"{_short_flow(r.wall_flow)} ({_cell(r.oi_pcr)})",
            ])
        _print_fitted(
            f"2. Intraday Option-Buying Approved Picks (Strong={len(report.options_strong_approved)}, Weak={len(report.options_weak_approved)})",
            opt_cols, opt_rows, hint="pass --json",
        )
        _print_option_execution_plans(
            [r for r, _ in opt_picks],
            title="Intraday Option Execution Plan (Approved):",
            tier_map={(r.symbol, r.setup): tier for r, tier in opt_picks},
        )
    else:
        console.print("[yellow]2. Intraday Option Buying: 0 approved picks in both Strong and Weak modes.[/yellow]")

    if not approved_only and report.options_short_covering:
        sc_lbls = ", ".join(
            f"{c.symbol} {c.action} ({c.wall_flow}, curR={c.cur_r:+.2f}R)"
            for c in report.options_short_covering[:8] if c.cur_r is not None
        )
        if sc_lbls:
            console.print(f"   [dim]Short-Covering Watch:[/dim] {sc_lbls}")

    # 2b. High-Convexity Breakout Options (-high: RS>=90% + Call Short Covering)
    if getattr(report, "high_approved", None):
        h_cols = [
            ("Tier", "center", 0), ("Symbol", "left", -1), ("Trigger", "left", 1),
            ("RS%", "right", 0), ("Contract", "left", 0), ("Limit", "right", -1),
            ("Spread%", "right", 1), ("Vol / OI", "right", 1),
            ("SL / T1 / T2", "right", 0), ("IV/RV", "right", 2),
        ]
        h_rows = []
        for r in report.high_approved:
            k_lbl = int(r.strike) if (r.strike is not None and float(r.strike).is_integer()) else r.strike
            h_rows.append([
                "[bold magenta]HIGH[/bold magenta]",
                r.symbol, r.trigger, f"{r.rs_pct:.0f}%" if r.rs_pct is not None else "-",
                f"{r.expiry or ''} {k_lbl or '-'} {r.option_type or 'CE'}".strip(),
                _cell(r.opt_entry_limit), _cell(r.spread_pct),
                f"{r.option_volume:,d}/{r.option_oi:,d}",
                f"{_cell(r.prem_stop)}/{_cell(r.prem_target1)}/{_cell(r.prem_target2)}",
                _cell(r.iv_rv_ratio),
            ])
        _print_fitted(
            f"2b. High-Convexity Breakout Picks (-high: RS>=90% + CALL_SHORT_COVERING, {len(report.high_approved)} approved)",
            h_cols, h_rows, hint="pass --json",
        )
        _print_high_execution_plans(report.high_approved)
    else:
        console.print("[yellow]2b. High-Convexity Breakout (-high): 0 approved picks right now.[/yellow]")

    if not approved_only and getattr(report, "high_near_misses", None):
        nm_lbls = ", ".join(
            f"{c.symbol} (RS={c.rs_pct or 0:.0f}%, {c.trigger}, {c.wall_flow or '-'}, vetoes={','.join(c.vetoes[:2])})"
            for c in report.high_near_misses[:5]
        )
        if nm_lbls:
            console.print(f"   [dim]-high Near Misses:[/dim] {nm_lbls}")

    overlay_map = {o.symbol: o for o in report.swing_option_overlays}

    # 3. 1W-1M Top-500 Delivery Swing COMBO
    if report.delivery_selected:
        del_cols = [
            ("Pick", "left", -1), ("Setup", "left", 1), ("Sector", "left", 2),
            ("RS%", "right", 0), ("Close", "right", -1), ("NextOpen <= ", "right", 0),
            ("Stop Loss", "right", 0), ("Target 2.5R", "right", 0), ("Qty (Slot INR)", "right", 2),
        ]
        del_rows = [
            [
                f"* {r.symbol}", r.setup, r.sector[:18], f"{r.rs_pct:.0f}%" if r.rs_pct is not None else "-",
                f"{r.close:,.2f}", f"{r.entry_max_open:,.2f}",
                f"{r.stop_price:,.2f} (-{r.stop_pct:.1f}%)",
                f"{r.target_price:,.2f} (+{r.target_pct:.1f}%)",
                f"{r.recommended_shares} ({r.slot_notional_inr:,.0f})",
            ]
            for r in report.delivery_selected
        ]
        _print_fitted(
            f"3. 1W-1M Top-500 Delivery Swing Picks (Bar: {dm.get('as_of_date') or '-'}, {len(report.delivery_selected)} selected / {len(report.delivery_selected) + len(report.delivery_approved)} approved)",
            del_cols, del_rows, hint="pass --json",
        )
        _print_delivery_execution_plans(
            report.delivery_selected,
            title="Delivery Swing Execution Plan (* PICK):",
            overlay_map=overlay_map,
        )
    else:
        console.print("[yellow]3. 1W-1M Top-500 Delivery Swing: 0 selected picks right now.[/yellow]")

    # 4. Swing-to-Options F&O Overlay
    fo_ov = [o for o in report.swing_option_overlays if o.fo_eligible and o.option_ltp is not None]
    if fo_ov:
        ov_cols = [
            ("Symbol", "left", -1), ("Contract (DTE)", "left", 0), ("Opt LTP", "right", -1),
            ("Delta", "right", 1), ("Spread%", "right", 1), ("Vol / OI", "right", 1),
            ("IV/RV", "right", 1), ("Flow (OI PCR)", "left", 1),
        ]
        ov_rows = [
            [
                o.symbol,
                f"{o.expiry or ''} {int(o.strike) if o.strike else '-'} CE ({o.dte or '-'}d)",
                _cell(o.option_ltp), _cell(o.delta), _cell(o.spread_pct),
                f"{o.option_volume:,d}/{o.option_oi:,d}",
                _cell(o.iv_rv_ratio), f"{o.wall_flow or '-'} ({_cell(o.oi_pcr)})",
            ]
            for o in fo_ov
        ]
        _print_fitted("4. Monthly F&O Option Quotes on Delivery Picks", ov_cols, ov_rows, hint="pass --json")

    if not approved_only and with_btst and report.btst_watch:
        bt_cols = [("Symbol", "left", -1), ("Prev Close", "right", 0), ("Current", "right", 0), ("Chg%", "right", -1), ("Time", "center", 1)]
        bt_rows = [[b["symbol"], _cell(b["prev_close"]), _cell(b["current"]), f"{b['chg_pct']:+.2f}%", b["as_of_ist"]] for b in report.btst_watch[:10]]
        _print_fitted("5. BTST +1%..+8% F&O Watch (Futures cost-test only; skip Cash Delivery)", bt_cols, bt_rows, hint="pass --json")


@cli.command("high")
@click.option("--symbols", default=None, help="comma-separated F&O symbols (default: top --top-fo F&O by traded value)")
@click.option("--top-fo", type=int, default=100, show_default=True,
              help="top N active NSE F&O stocks to screen for RS >= 90% leaders (0 = all F&O)")
@click.option("--rs-min", type=float, default=90.0, show_default=True,
              help="minimum cross-sectional RS percentile across active F&O stocks")
@click.option("--min-vol", type=int, default=1000, show_default=True,
              help="minimum option contract traded volume")
@click.option("--min-oi", type=int, default=150, show_default=True,
              help="minimum option open interest")
@click.option("--max-spread", type=float, default=2.0, show_default=True,
              help="max option bid-ask spread %% of LTP")
@click.option("--max-iv-rv", type=float, default=1.15, show_default=True,
              help="max ATM IV / RV20 ratio")
@click.option("--allow-no-covering", is_flag=True,
              help="do not require CALL_SHORT_COVERING (include PUT_SUPPORT_BUILD breakouts)")
@click.option("--capital", type=float, default=100_000.0, show_default=True)
@click.option("--cached", is_flag=True, help="reuse cached 1d/5m bars")
@click.option("--approved-only", is_flag=True, help="omit near-misses / vetoed rows")
@click.option("--log", "log_to", type=click.Path(path_type=Path),
              default=DEFAULT_SCAN_LOG, show_default=False,
              help="append evaluated HIGH setups to this JSONL forward log")
@click.option("--no-log", is_flag=True, help="do not write the forward scan log")
@click.option("--out", "out_path", type=click.Path(path_type=Path), default=None,
              help="optional path to write JSON output")
@click.option("--json", "as_json", is_flag=True, help="emit machine-readable JSON")
@_catch_data_error
def high_scan_cmd(symbols, top_fo, rs_min, min_vol, min_oi, max_spread, max_iv_rv,
                  allow_no_covering, capital, cached, approved_only, log_to, no_log,
                  out_path, as_json) -> None:
    """High-convexity option breakout scanner (RS>=90% + Call Short Covering, Vol>=1000, Spr<=2%)."""
    import json as _json
    from .screener.high_scan import HighFilterConfig, scan_high_momentum

    cfg = _cfg("indian_equities", "intraday", None, ())
    syms = [s.strip() for s in symbols.split(",") if s.strip()] if symbols else None
    rules = HighFilterConfig(
        top_fo=top_fo,
        rs_min_pct=rs_min,
        min_option_volume=min_vol,
        min_option_oi=min_oi,
        max_spread_pct=max_spread,
        max_iv_rv_ratio=max_iv_rv,
        require_call_short_covering=not allow_no_covering,
        capital=capital,
        include_sector_rs=not cached,
        include_news=not cached,
    )
    http = _chain_client()
    with console.status("scanning active F&O RS>=90% breakouts & Call Short Covering (-high)..."):
        rows, errors = scan_high_momentum(
            cfg, syms, http=http, rules=rules, use_cache=cached,
        )

    if not no_log and rows:
        append_scan_log(log_to, rows, tier="HIGH")

    approved = [r for r in rows if r.approved]
    vetoed = [r for r in rows if not r.approved]
    payload: Dict[str, Any] = {
        "approved": [r.to_dict() for r in approved],
        "errors": errors,
    }
    if not approved_only:
        payload["all"] = [r.to_dict() for r in rows]
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_json.dumps(payload, indent=2, default=str), encoding="utf-8")
    if as_json:
        click.echo(_json.dumps(payload, indent=2, default=str))
        return

    console.print(
        f"\n[bold magenta]TVLAB -HIGH SCANNER[/bold magenta] | "
        f"RS>={rs_min:.0f}% Breakouts Evaluated: {len(rows)} | Approved: {len(approved)} | Errors: {len(errors)}"
    )
    if approved:
        cols = [
            ("Symbol", "left", -1), ("Trigger", "left", 1), ("RS%", "right", 0),
            ("Contract", "left", 0), ("LTP", "right", 0), ("Limit", "right", -1),
            ("Spread%", "right", 1), ("Vol / OI", "right", 1),
            ("SL / T1+50% / T2+90%", "right", 0), ("IV/RV", "right", 2), ("Flow", "left", 0),
        ]
        body = []
        for r in approved:
            k_lbl = int(r.strike) if (r.strike is not None and float(r.strike).is_integer()) else r.strike
            body.append([
                r.symbol, r.trigger, f"{r.rs_pct:.0f}%" if r.rs_pct is not None else "-",
                f"{r.expiry or ''} {k_lbl or '-'} {r.option_type or 'CE'}".strip(),
                _cell(r.option_ltp), _cell(r.opt_entry_limit), _cell(r.spread_pct),
                f"{r.option_volume:,d}/{r.option_oi:,d}",
                f"{_cell(r.prem_stop)}/{_cell(r.prem_target1)}/{_cell(r.prem_target2)}",
                _cell(r.iv_rv_ratio), str(r.wall_flow or "-"),
            ])
        _print_fitted(f"Approved -high Option Breakout Picks ({len(approved)}/{len(rows)})", cols, body, hint="pass --json")
        _print_high_execution_plans(approved)
    else:
        console.print("[yellow]No -high candidates passed all filters right now.[/yellow]")

    if vetoed and not approved_only:
        v_cols = [
            ("Symbol", "left", -1), ("Trigger", "left", 1), ("RS%", "right", 0),
            ("Contract", "left", 0), ("LTP", "right", 0), ("Vol / OI", "right", 1),
            ("Spread%", "right", 1), ("Flow", "left", 1), ("Vetoes", "left", -1),
        ]
        v_rows = []
        for r in vetoed:
            k_lbl = int(r.strike) if (r.strike is not None and float(r.strike).is_integer()) else r.strike
            v_rows.append([
                r.symbol, r.trigger, f"{r.rs_pct:.0f}%" if r.rs_pct is not None else "-",
                f"{r.expiry or ''} {k_lbl or '-'} {r.option_type or 'CE'}".strip() if r.strike else "-",
                _cell(r.option_ltp), f"{r.option_volume:,d}/{r.option_oi:,d}",
                _cell(r.spread_pct), str(r.wall_flow or "-"), ", ".join(r.vetoes),
            ])
        _print_fitted("RS>=90% Breakout Near-Misses / Vetoed", v_cols, v_rows, hint="pass --json", wrap=("Vetoes",))


@cli.command("approved")
@click.option("--top-fo", type=int, default=100, show_default=True,
              help="NIFTY + top N liquid F&O names for intraday & high option scans")
@click.option("--capital", type=float, default=100_000.0, show_default=True,
              help="account capital in INR for lot & delivery slot sizing")
@click.option("--max-slots", type=int, default=8, show_default=True,
              help="max delivery swing slots (slot = capital / max_slots)")
@click.option("--max-per-sector", type=int, default=2, show_default=True,
              help="max delivery swing picks per sector")
@click.option("--strong-only", is_flag=True,
              help="exclude Weak intraday option tier; keep Strong options + delivery picks")
@click.option("--no-high", is_flag=True,
              help="exclude -high option breakout scanner picks")
@click.option("--all-approved", is_flag=True,
              help="include extra approved delivery setups beyond max-slots * PICK limit")
@click.option("--refresh-weekly", is_flag=True,
              help="force-refresh weekly NIFTY 500 fundamental shortlist first")
@click.option("--live-bar", is_flag=True,
              help="include today's forming 1d candle before 15:30 IST in delivery swing")
@click.option("--no-swing-options", is_flag=True,
              help="skip fetching monthly F&O option quotes for delivery picks")
@click.option("--cached", is_flag=True, help="reuse cached OHLCV bars")
@click.option("--no-log", is_flag=True, help="do not append option scan rows to scan_log.jsonl")
@click.option("--out", "out_path", type=click.Path(path_type=Path), default=None,
              help="optional path to write approved-only JSON report")
@click.option("--json", "as_json", is_flag=True, help="emit machine-readable JSON")
@_catch_data_error
def approved_cmd(top_fo, capital, max_slots, max_per_sector, strong_only, no_high,
                 all_approved, refresh_weekly, live_bar, no_swing_options,
                 cached, no_log, out_path, as_json) -> None:
    """Scan all NSE setups and display ONLY approved stocks with full Entry/Exit details."""
    import json as _json
    from .screener.global_scan import run_global_scan

    cfg_intra = _cfg("indian_equities", "intraday", None, ())
    cfg_deliv = _cfg("indian_equities", "position", None, ())
    http = _chain_client()

    with console.status("scanning approved NSE stocks (options + Top-500 delivery)..."):
        report = run_global_scan(
            cfg_intra, cfg_deliv,
            http=http,
            top_fo=top_fo,
            capital=capital,
            max_slots=max_slots,
            max_per_sector=max_per_sector,
            refresh_weekly=refresh_weekly,
            include_live_bar=live_bar,
            with_btst=False,
            include_swing_options=not no_swing_options,
            use_cache=cached,
            include_sector_rs=not cached,
            include_news=not cached,
            include_high=not no_high,
        )

    if not no_log:
        if getattr(report, "options_all_strong", None):
            append_scan_log(DEFAULT_SCAN_LOG, report.options_all_strong, tier="STRONG")
        if report.options_all_weak:
            append_scan_log(DEFAULT_SCAN_LOG, report.options_all_weak, tier="WEAK")
        if not no_high and getattr(report, "high_all", None):
            append_scan_log(DEFAULT_SCAN_LOG, report.high_all, tier="HIGH")

    opt_picks = [(r, "STRONG") for r in report.options_strong_approved]
    if not strong_only:
        opt_picks.extend((r, "WEAK") for r in report.options_weak_approved)
    high_picks = [] if no_high else list(getattr(report, "high_approved", []) or [])

    del_picks = list(report.delivery_selected)
    if all_approved and report.delivery_approved:
        del_picks.extend(report.delivery_approved)

    del_syms = {r.symbol for r in del_picks}
    fo_ov = [
        o for o in report.swing_option_overlays
        if o.fo_eligible and o.option_ltp is not None and o.symbol in del_syms
    ]
    overlay_map = {o.symbol: o for o in fo_ov}
    dm = report.delivery_meta or {}

    payload = {
        "as_of_ist": report.as_of_ist,
        "breadth_pct": dm.get("breadth_pct"),
        "breadth_ok": dm.get("breadth_ok"),
        "options_approved": [{**r.to_dict(), "tier": tier} for r, tier in opt_picks],
        "options_high_approved": [{**r.to_dict(), "tier": "HIGH"} for r in high_picks],
        "delivery_approved": [r.to_dict() for r in del_picks],
        "swing_option_overlays": [o.to_dict() for o in fo_ov],
        "errors": report.errors,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_json.dumps(payload, indent=2, default=str), encoding="utf-8")

    if as_json:
        click.echo(_json.dumps(payload, indent=2, default=str))
        return

    b_pct = dm.get("breadth_pct")
    b_lbl = f"{b_pct:.1f}% ({'ON >=45%' if dm.get('breadth_ok') else 'OFF <45%'})" if b_pct is not None else "-"
    console.print(
        f"\n[bold cyan]TVLAB APPROVED STOCKS ONLY[/bold cyan] | As-of: {report.as_of_ist} IST | "
        f"NIFTY 500 Breadth: {b_lbl} | Options={len(opt_picks)} | High={len(high_picks)} | Delivery={len(del_picks)}"
    )

    if not opt_picks and not high_picks and not del_picks:
        console.print("[yellow]No approved stocks passed all filters right now.[/yellow]")
        if report.errors:
            console.print(f"[dim]Scan errors ({len(report.errors)}): {report.errors[:3]}[/dim]")
        return

    if opt_picks:
        opt_cols = [
            ("Tier", "center", 0), ("Symbol", "left", -1), ("Action", "center", -1),
            ("Contract", "left", 0), ("LTP", "right", 0), ("Entry Limit", "right", -1),
            ("Spot SL", "right", 1), ("Opt SL / TGT", "right", 0),
            ("Qty", "right", 2), ("Flow (PCR)", "left", 1),
        ]
        opt_rows = []
        for r, tier in opt_picks:
            sl_px = r.entry_prem_stop if r.entry_prem_stop is not None else r.premium_stop
            tp_px = r.entry_prem_target if r.entry_prem_target is not None else r.premium_target
            k_lbl = int(r.strike) if (r.strike is not None and float(r.strike).is_integer()) else r.strike
            opt_rows.append([
                f"[bold green]{tier}[/bold green]" if tier == "STRONG" else f"[cyan]{tier}[/cyan]",
                r.symbol if r.setup == "ORB" else f"{r.symbol}({r.setup})",
                r.action,
                f"{r.expiry or ''} {k_lbl or '-'} {r.option_type or ''}".strip(),
                _cell(r.option_ltp),
                _cell(r.opt_entry_limit),
                _cell(r.underlying_stop),
                f"{_cell(sl_px)}/{_cell(tp_px)}",
                f"{r.recommended_lots}L" if r.recommended_lots else "-",
                f"{getattr(r, 'wall_flow', None) or '-'} ({_cell(getattr(r, 'oi_pcr', None))})",
            ])
        _print_fitted(
            f"1. Approved Intraday Options ({len(opt_picks)})",
            opt_cols, opt_rows, hint="pass --json",
        )
        _print_option_execution_plans(
            [r for r, _ in opt_picks],
            title="Intraday Option Execution Plan (Approved):",
            tier_map={(r.symbol, r.setup): tier for r, tier in opt_picks},
        )

    if high_picks:
        h_cols = [
            ("Tier", "center", 0), ("Symbol", "left", -1), ("Trigger", "left", 1),
            ("RS%", "right", 0), ("Contract", "left", 0), ("Limit", "right", -1),
            ("Spread%", "right", 1), ("SL / T1 / T2", "right", 0), ("Qty", "right", 2),
        ]
        h_rows = []
        for r in high_picks:
            k_lbl = int(r.strike) if (r.strike is not None and float(r.strike).is_integer()) else r.strike
            h_rows.append([
                "[bold magenta]HIGH[/bold magenta]",
                r.symbol, r.trigger, f"{r.rs_pct:.0f}%" if r.rs_pct is not None else "-",
                f"{r.expiry or ''} {k_lbl or '-'} {r.option_type or 'CE'}".strip(),
                _cell(r.opt_entry_limit), _cell(r.spread_pct),
                f"{_cell(r.prem_stop)}/{_cell(r.prem_target1)}/{_cell(r.prem_target2)}",
                f"{r.recommended_lots}L" if r.recommended_lots else "-",
            ])
        _print_fitted(f"1b. Approved -high Breakout Options ({len(high_picks)})", h_cols, h_rows, hint="pass --json")
        _print_high_execution_plans(high_picks)

    if del_picks:
        del_cols = [
            ("Pick", "left", -1), ("Setup", "left", 1), ("Sector", "left", 2),
            ("RS%", "right", 0), ("Close", "right", -1), ("NextOpen <=", "right", 0),
            ("Stop Loss", "right", 0), ("Target 2.5R", "right", 0),
            ("Hold", "right", 2), ("Qty (Slot INR)", "right", 2),
        ]
        del_rows = [
            [
                f"* {r.symbol}" if r.portfolio_selected else r.symbol,
                r.setup, r.sector[:18], f"{r.rs_pct:.0f}%" if r.rs_pct is not None else "-",
                f"{r.close:,.2f}", f"{r.entry_max_open:,.2f}",
                f"{r.stop_price:,.2f} (-{r.stop_pct:.1f}%)",
                f"{r.target_price:,.2f} (+{r.target_pct:.1f}%)",
                f"{r.max_hold_days}d",
                f"{r.recommended_shares} ({r.slot_notional_inr:,.0f})",
            ]
            for r in del_picks
        ]
        _print_fitted(
            f"2. Approved 1W-1M Delivery Swings (Bar: {dm.get('as_of_date') or '-'}, {len(del_picks)} picks)",
            del_cols, del_rows, hint="pass --json",
        )
        _print_delivery_execution_plans(
            del_picks,
            title="Delivery Swing Execution Plan (Approved):",
            overlay_map=overlay_map,
        )


@cli.command("scalp")
@click.option("--profile", type=click.Choice(["all", "index", "stocks"]), default="all", show_default=True)
@click.option("--phase0", is_flag=True, help="run Phase-0 structural tradability & cost-hurdle screen only")
@click.option("--top-fo", type=int, default=100, show_default=True,
              help="NIFTY + BANKNIFTY + top N liquid NSE F&O stocks")
@click.option("--symbols", default=None, help="comma-separated symbols override")
@click.option("--capital", type=float, default=200_000.0, show_default=True)
@click.option("--chain-source", type=click.Choice(["auto", "nse", "dhan"]), default="auto", show_default=True)
@click.option("--include-forming", is_flag=True, help="evaluate forming 5m bar too (default: closed bars only)")
@click.option("--no-events", is_flag=True, help="skip earnings blackout lookup")
@click.option("--cached", is_flag=True, help="reuse cached 5m OHLCV bars")
@click.option("--log", "log_to", type=click.Path(path_type=Path), default=DEFAULT_SCAN_LOG, show_default=False,
              help="append SCALP scan rows to scan_log.jsonl")
@click.option("--no-log", is_flag=True, help="do not append to scan_log.jsonl")
@click.option("--out", "out_path", type=click.Path(path_type=Path), default=None)
@click.option("--json", "as_json", is_flag=True)
@_catch_data_error
def scalp_cmd(profile, phase0, top_fo, symbols, capital, chain_source,
              include_forming, no_events, cached, log_to, no_log, out_path, as_json) -> None:
    """Run Phase-0 F&O tradability screen or live 30-min NSE option scalp scanner."""
    import json as _json
    from .screener.scan_log import append_scan_log
    from .screener.scalp_scan import ScalpScanConfig, scan_live_scalp
    from .screener.scalp_tradability import ScalpTradabilityConfig, screen_fo_tradability

    cfg_intra = _cfg("indian_equities", "intraday", None, ())
    sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else None

    if phase0:
        if sym_list is None and profile == "index":
            sym_list = ["NIFTY", "BANKNIFTY"]
        rows = screen_fo_tradability(
            symbols=sym_list,
            cfg=ScalpTradabilityConfig(),
            app_cfg=cfg_intra,
            top_fo=(top_fo if profile != "index" else 0),
            use_cache=cached,
            chain_source=chain_source,
        )
        payload = {"phase0_tradable": [r.to_dict() for r in rows]}
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(_json.dumps(payload, indent=2, default=str), encoding="utf-8")
        if as_json:
            click.echo(_json.dumps(payload, indent=2, default=str))
            return
        ok_rows = [r for r in rows if r.tradable]
        console.print(
            f"\n[bold cyan]PHASE-0 30M SCALP TRADABILITY SCREEN[/bold cyan] | "
            f"Tradable={len(ok_rows)}/{len(rows)} (min hurdle >= 2.0x rt_cost)"
        )
        t_cols = [
            ("Symbol", "left", -1), ("OK", "left", -1), ("ATR%", "right", 0),
            ("DTE", "right", 0), ("LTP", "right", 0), ("Spr%", "right", 0),
            ("Exp30m", "right", 0), ("Cost30m", "right", 0), ("Hurdle", "right", 0),
            ("OI", "right", 1), ("Reasons", "left", 2),
        ]
        t_rows = [
            [
                r.symbol, "YES" if r.tradable else "NO", f"{r.atr_pct:.3f}%",
                str(r.dte or "-"), f"{r.option_ltp:.1f}" if r.option_ltp else "-",
                f"{r.spread_pct:.2f}%" if r.spread_pct is not None else "-",
                f"{r.exp_prem_move:.2f}", f"{r.rt_cost_unit:.2f}", f"{r.hurdle_ratio:.2f}x",
                str(r.option_oi), ", ".join(r.reasons) or "PASS",
            ]
            for r in rows[:40]
        ]
        _print_fitted("Top 40 F&O Phase-0 Tradability Ranking", t_cols, t_rows, hint="pass --json")
        return

    res = scan_live_scalp(
        cfg_intra,
        sym_list,
        scan_cfg=ScalpScanConfig(
            profile=profile,
            top_fo=top_fo,
            closed_bars_only=not include_forming,
            deduplicate=False,
            include_events=not no_events,
        ),
        chain_source=chain_source,
        use_cache=cached,
        capital=capital,
    )
    if not no_log and res.candidates:
        append_scan_log(log_to, res.candidates, session="intraday", tier="SCALP")

    payload = {
        "as_of_ist": res.as_of_ist,
        "symbols_scanned": res.symbols_scanned,
        "ban_status": res.ban_status,
        "events_status": res.events_status,
        "candidates": [
            {
                **c.to_dict(),
                "scalp_meta": res.meta_by_key.get((c.symbol, c.setup, c.orb_time or ""), {}),
            }
            for c in res.candidates
        ],
        "errors": res.errors,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_json.dumps(payload, indent=2, default=str), encoding="utf-8")
    if as_json:
        click.echo(_json.dumps(payload, indent=2, default=str))
        return

    app_cands = [c for c in res.candidates if c.approved]
    console.print(
        f"\n[bold cyan]TVLAB 30M SCALP SCAN ({profile.upper()})[/bold cyan] | "
        f"As-of: {res.as_of_ist} | Scanned={res.symbols_scanned} | "
        f"Signals={len(res.candidates)} | Approved={len(app_cands)} | "
        f"Ban={res.ban_status} | Events={res.events_status}"
    )
    if not res.candidates:
        console.print("[yellow]No fresh 30m scalp signals on the latest closed bars.[/yellow]")
        return

    s_cols = [
        ("Symbol", "left", -1), ("Setup", "left", 1), ("Sig", "left", -1), ("Action", "left", -1),
        ("COA", "left", 1), ("Contract", "left", 0), ("LTP", "right", -1), ("Spr%", "right", 0),
        ("Hurdle", "right", 0), ("Status / Vetoes", "left", 2),
    ]
    s_rows = []
    for c in res.candidates[:40]:
        m = res.meta_by_key.get((c.symbol, c.setup, c.orb_time or ""), {})
        con = f"{int(c.strike)}{c.option_type}" if (c.strike and c.option_type) else "-"
        status = f"APPROVED ({c.recommended_lots or 1}x lot={c.lot_size or '-'})" if c.approved else ", ".join(c.vetoes[:2])
        s_rows.append([
            c.symbol, c.setup.replace("SCALP_", ""), c.orb_time or "-", c.action,
            str(c.coa_regime or "-"), con,
            f"{c.option_ltp:.2f}" if c.option_ltp else "-",
            f"{c.spread_pct:.2f}%" if c.spread_pct is not None else "-",
            f"{m.get('hurdle_ratio', 0.0):.2f}x", status,
        ])
    _print_fitted("30-Min Scalp Candidates (30m Hard Time Stop)", s_cols, s_rows, hint="pass --json")


@cli.command("scalp-report")
@click.option("--log", "log_to", type=click.Path(path_type=Path), default=DEFAULT_SCAN_LOG, show_default=False)
@click.option("--min-sessions", type=int, default=10, show_default=True)
@click.option("--min-trades", type=int, default=20, show_default=True)
@click.option("--strategy", default=None, help="optional OpenAlgo strategy prefix filter")
@click.option("--json", "as_json", is_flag=True)
@_catch_data_error
def scalp_report_cmd(log_to, min_sessions, min_trades, strategy, as_json) -> None:
    """Summarize Phase-3 paper-test readiness & SCALP analytics from scan_log + paper trades."""
    import json as _json
    from .screener.scalp_scan import summarize_scalp_paper_readiness

    rep = summarize_scalp_paper_readiness(
        scan_log_path=log_to,
        strategy_prefix=strategy,
        min_sessions=min_sessions,
        min_trades=min_trades,
    )
    if as_json:
        click.echo(_json.dumps(rep, indent=2, default=str))
        return
    verdict = "[bold green]READY FOR LIVE[/bold green]" if rep["phase3_ready"] else "[bold yellow]IN PAPER TESTING[/bold yellow]"
    console.print(
        f"\n[bold cyan]SCALP PHASE-3 PAPER SCORECARD[/bold cyan] | {verdict}\n"
        f"  Sessions: {rep['sessions_observed']}/{rep['min_sessions_required']} | "
        f"Closed Paper Trades: {rep['closed_trades']}/{rep['min_trades_required']}\n"
        f"  Logged Signals: {rep['logged_signals']} (Approved: {rep['approved_signals']}) | "
        f"Win Rate: {rep['win_rate']}% | PF: {rep['profit_factor']} | Net PnL: Rs {rep['net_pnl_inr']:,.2f}\n"
        f"  Hold Time: median {rep['median_hold_min']}m | max {rep['max_hold_min']}m | "
        f"<=35m cap: {rep['within_35m_cap_pct']}%"
    )
    if rep["setup_breakdown"]:
        console.print(f"  Setup Breakdown: {rep['setup_breakdown']}")
    if rep["coa_distribution"]:
        console.print(f"  COA Distribution: {rep['coa_distribution']}")
    if rep["top_vetoes"]:
        console.print(f"  Top Vetoes: {rep['top_vetoes']}")


# --------------------------------------------------------------- paper (OpenAlgo)
def _openalgo_client(host: Optional[str], api_key: Optional[str],
                     strategy: Optional[str], env_file: Optional[Path]):
    from .execution.openalgo import OpenAlgoClient, load_openalgo_config

    cfg = load_openalgo_config(host=host, api_key=api_key, strategy=strategy, env_file=env_file)
    return OpenAlgoClient(cfg)


@cli.group("paper")
def paper_cmd() -> None:
    """Paper trading via local OpenAlgo (marketcalls/openalgo) Analyzer Mode.

    Communicates over HTTP with your local OpenAlgo server (default
    ``http://127.0.0.1:5000/api/v1``) and verifies ``analyze_mode == true``
    before routing any order or square-off.

    Configure via ``OPENALGO_API_KEY`` / ``OPENALGO_HOST`` env vars or in
    ``data/cache/openalgo.env``.
    """


@paper_cmd.command("status")
@click.option("--host", default=None, help="OpenAlgo server URL (default http://127.0.0.1:5000)")
@click.option("--api-key", default=None, help="OpenAlgo app API key")
@click.option("--env-file", type=click.Path(path_type=Path), default=None)
@click.option("--json", "as_json", is_flag=True, help="emit machine-readable JSON")
@_catch_data_error
def paper_status(host, api_key, env_file, as_json) -> None:
    """Check OpenAlgo Analyzer Mode, paper funds, open positions and orders."""
    import json as _json

    client = _openalgo_client(host, api_key, None, env_file)
    st = client.analyzer_status()
    funds = client.funds()
    ob = client.orderbook()
    pos = client.positionbook()
    is_on = bool(st.get("analyze_mode")) or str(st.get("mode") or "").lower() == "analyze"

    if as_json:
        click.echo(_json.dumps({
            "host": client.config.host,
            "analyzer": st,
            "analyze_mode": is_on,
            "funds": funds,
            "positions": pos,
            "orderbook": ob,
        }, indent=2, default=str))
        return

    badge = "[bold green]ON (SANDBOX)[/bold green]" if is_on else "[bold red]OFF (LIVE MODE!)[/bold red]"
    console.print(f"[bold]OpenAlgo Status[/bold] ({client.config.host}) | Analyzer Mode: {badge}")
    if funds:
        cash = funds.get("availablecash") or funds.get("cash") or funds.get("net") or "-"
        m_used = funds.get("utilizeddebits") or funds.get("m2mrealized") or "-"
        console.print(f"  Funds: available={cash} | utilized/m2m={m_used}")
    orders = ob.get("orders") or []
    console.print(f"  Orders today: {len(orders)} | Positions: {len(pos)}")
    if not is_on:
        console.print("[yellow]Tip: run `tvlab paper enable` before sending paper orders.[/yellow]")


@paper_cmd.command("enable")
@click.option("--host", default=None)
@click.option("--api-key", default=None)
@click.option("--env-file", type=click.Path(path_type=Path), default=None)
@_catch_data_error
def paper_enable(host, api_key, env_file) -> None:
    """Turn ON OpenAlgo Analyzer Mode (sandbox.db) and verify it is active."""
    client = _openalgo_client(host, api_key, None, env_file)
    st = client.ensure_analyzer_mode(auto_enable=True)
    console.print(f"[bold green]OpenAlgo Analyzer Mode enabled[/bold green]: {st}")


@paper_cmd.command("scan-trade")
@click.option("--symbols", default=None, help="comma-separated symbols (default: live NIFTY + top F&O)")
@click.option("--top-fo", type=int, default=100, show_default=True)
@click.option(
    "--tier",
    type=click.Choice(["strong", "weak", "high", "scalp", "delivery", "swing_opt", "both", "all"]),
    default="weak",
    show_default=True,
    help="which scanner tier to convert into OpenAlgo paper orders (multi-tier/all uses one shared global pass)",
)
@click.option("--with-delivery", is_flag=True, help="also include approved Top-500 delivery picks")
@click.option("--product", type=click.Choice(["MIS", "NRML"]), default="MIS", show_default=True,
              help="NFO option product type")
@click.option("--market-order", is_flag=True, help="use MARKET instead of LIMIT @ opt_entry_limit")
@click.option("--max-orders", type=int, default=3, show_default=True, help="cap orders per run")
@click.option("--capital", type=float, default=100_000.0, show_default=True)
@click.option("--cached", is_flag=True, help="reuse cached OHLCV bars")
@click.option("--enable-analyzer", is_flag=True,
              help="automatically turn ON OpenAlgo Analyzer Mode if currently OFF")
@click.option("--execute", is_flag=True,
              help="actually POST orders to OpenAlgo Analyzer (omit for dry-run preview)")
@click.option("--allow-duplicate", is_flag=True,
              help="submit even if symbol+exchange already has an order/position today")
@click.option("--exit-mode", default="dynamic", show_default=True,
              help="exit arm(s): dynamic | static | off | ab (all 3 simultaneously) | comma list (e.g. dynamic,static)")
@click.option("--tag-exit-mode", is_flag=True,
              help="always append __<exit_mode> to strategy name even in single-mode runs")
@click.option("--exit-state", "exit_state_path", type=click.Path(path_type=Path), default=None,
              help="optional JSON path to persist open A/B arms for `tvlab paper watch`")
@click.option("--log", "log_to", type=click.Path(path_type=Path),
              default=DEFAULT_SCAN_LOG, show_default=False,
              help="append evaluated candidates by tier to scan_log.jsonl")
@click.option("--no-log", is_flag=True, help="do not write to scan_log.jsonl")
@click.option("--host", default=None)
@click.option("--api-key", default=None)
@click.option("--strategy", default=None)
@click.option("--env-file", type=click.Path(path_type=Path), default=None)
@click.option("--json", "as_json", is_flag=True, help="emit machine-readable JSON")
@_catch_data_error
def paper_scan_trade(symbols, top_fo, tier, with_delivery, product, market_order, max_orders,
                     capital, cached, enable_analyzer, execute, allow_duplicate,
                     exit_mode, tag_exit_mode, exit_state_path, log_to, no_log,
                     host, api_key, strategy, env_file, as_json) -> None:
    """Scan live setups and route approved picks to OpenAlgo Analyzer Mode.

    Every scanner tags its OpenAlgo orders with its tier suffix (``tvlab_strong``,
    ``tvlab_weak``, ``tvlab_high``, ``tvlab_delivery``, ``tvlab_swing_opt``) so
    ``tvlab paper report`` can compare performance across months of testing.
    Pass ``--exit-mode ab`` (or e.g. ``dynamic,static``) to fan each signal into
    separate ``__dynamic``, ``__static``, ``__off`` A/B strategy arms at once.

    Dry-run by default: prints exact OpenAlgo NFO/NSE payloads. Pass ``--execute``
    to submit into OpenAlgo's Analyzer sandbox (refuses if Analyzer Mode is OFF
    unless ``--enable-analyzer`` is also set).
    """
    import json as _json
    from .execution.exit_manager import ExitPolicyConfig, PositionExitManager, parse_exit_modes
    from .execution.openalgo import (
        OpenAlgoError,
        execute_paper_orders,
        order_from_delivery_candidate,
        order_from_option_candidate,
    )
    from .screener.options_scan import OptionFilterConfig, scan_live_options

    try:
        exit_modes = parse_exit_modes(exit_mode)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--exit-mode") from exc
    do_tag_mode = bool(tag_exit_mode) or (len(exit_modes) > 1)

    cfg_intra = _cfg("indian_equities", "intraday", None, ())
    syms = [s.strip() for s in symbols.split(",") if s.strip()] if symbols else None
    http = _chain_client()
    strat_name = strategy or "tvlab"
    pricetype = "MARKET" if market_order else "LIMIT"

    orders = []
    skipped: List[str] = []
    seen_syms: set = set()
    spot_by_underlying: Dict[str, float] = {}

    def _collect_opt(cands, lbl: str, *, require_approved: bool = True, ord_product: Optional[str] = None) -> None:
        for c in cands:
            if require_approved and not getattr(c, "approved", False):
                continue
            added_sym: Optional[str] = None
            spot_val = getattr(c, "spot", None)
            if spot_val is not None:
                spot_by_underlying[str(getattr(c, "symbol", "")).upper()] = float(spot_val)
            for em in exit_modes:
                try:
                    req = order_from_option_candidate(
                        c,
                        strategy=strat_name,
                        product=ord_product or product,
                        pricetype=pricetype,
                        tier=lbl,
                        exit_mode=(em if do_tag_mode else None),
                    )
                    if req.symbol in seen_syms:
                        break
                    orders.append(req)
                    added_sym = req.symbol
                except OpenAlgoError as exc:
                    skipped.append(str(exc))
            if added_sym is not None:
                seen_syms.add(added_sym)

    use_global_pass = bool(with_delivery) or tier in ("both", "all", "delivery", "swing_opt")
    with console.status("scanning live setups for OpenAlgo paper routing..."):
        if use_global_pass:
            from .screener.global_scan import run_global_scan

            cfg_deliv = _cfg("indian_equities", "position", None, ())
            rep = run_global_scan(
                cfg_intra, cfg_deliv,
                http=http, top_fo=top_fo, option_symbols=syms, capital=capital,
                use_cache=cached, include_sector_rs=not cached, include_news=not cached,
                include_swing_options=tier in ("swing_opt", "all"),
                include_high=tier in ("high", "all"),
            )
            if tier in ("strong", "both", "all"):
                if not no_log and getattr(rep, "options_all_strong", None):
                    append_scan_log(log_to, rep.options_all_strong, tier="STRONG")
                _collect_opt(rep.options_strong_approved, "STRONG")
            if tier in ("weak", "both", "all"):
                if not no_log and rep.options_all_weak:
                    append_scan_log(log_to, rep.options_all_weak, tier="WEAK")
                _collect_opt(rep.options_weak_approved, "WEAK")
            if tier in ("high", "all"):
                if not no_log and getattr(rep, "high_all", None):
                    append_scan_log(log_to, rep.high_all, tier="HIGH")
                _collect_opt(getattr(rep, "high_approved", []), "HIGH")
            if with_delivery or tier in ("delivery", "all"):
                for dc in rep.delivery_selected:
                    added_del: Optional[str] = None
                    for em in exit_modes:
                        try:
                            req = order_from_delivery_candidate(
                                dc,
                                strategy=strat_name,
                                product="CNC",
                                pricetype=pricetype,
                                tier="DELIVERY",
                                exit_mode=(em if do_tag_mode else None),
                            )
                            if req.symbol in seen_syms:
                                break
                            orders.append(req)
                            added_del = req.symbol
                        except OpenAlgoError as exc:
                            skipped.append(str(exc))
                    if added_del is not None:
                        seen_syms.add(added_del)
            if tier in ("swing_opt", "all"):
                swing_cands = [
                    ov for ov in (getattr(rep, "swing_option_overlays", []) or [])
                    if getattr(ov, "fo_eligible", False) and getattr(ov, "option_ltp", None) is not None
                ]
                _collect_opt(swing_cands, "SWING_OPT", require_approved=False, ord_product="NRML")
        elif tier == "strong":
            strong_c, _ = scan_live_options(
                cfg_intra, syms, http=http,
                rules=OptionFilterConfig(capital=capital, include_sector_rs=not cached, include_news=not cached),
                use_cache=cached, signal_engine="both", top_fo=0 if cached else top_fo,
            )
            if not no_log and strong_c:
                append_scan_log(log_to, strong_c, tier="STRONG")
            _collect_opt(strong_c, "STRONG")
        elif tier == "weak":
            weak_c, _ = scan_live_options(
                cfg_intra, syms, http=http,
                rules=OptionFilterConfig.weak(capital=capital, include_sector_rs=not cached, include_news=not cached),
                use_cache=cached, signal_engine="both",
                top_fo=0 if cached else top_fo,
            )
            if not no_log and weak_c:
                append_scan_log(log_to, weak_c, tier="WEAK")
            _collect_opt(weak_c, "WEAK")
        elif tier == "high":
            from .screener.high_scan import HighFilterConfig, scan_high_momentum

            high_c, _ = scan_high_momentum(
                cfg_intra, syms, http=http,
                rules=HighFilterConfig(
                    top_fo=top_fo, capital=capital,
                    include_sector_rs=not cached, include_news=not cached,
                ),
                use_cache=cached,
            )
            if not no_log and high_c:
                append_scan_log(log_to, high_c, tier="HIGH")
            _collect_opt(high_c, "HIGH")
        elif tier == "scalp":
            from .screener.scalp_scan import ScalpScanConfig, scan_live_scalp

            sc_res = scan_live_scalp(
                cfg_intra, syms, http=http,
                scan_cfg=ScalpScanConfig(
                    profile="all",
                    top_fo=0 if cached else top_fo,
                    deduplicate=False,
                ),
                use_cache=cached,
                capital=capital,
            )
            if not no_log and sc_res.candidates:
                append_scan_log(log_to, sc_res.candidates, tier="SCALP")
            _collect_opt(sc_res.candidates, "SCALP")

    orders = orders[: max(1, int(max_orders)) * max(1, len(exit_modes))]
    if not orders:
        if as_json:
            click.echo(_json.dumps({"orders": [], "skipped": skipped}))
        else:
            console.print("[yellow]No approved setups to route right now.[/yellow]")
            if skipped:
                console.print(f"[dim]Skipped: {skipped}[/dim]")
        return

    if execute:
        client = _openalgo_client(host, api_key, strat_name, env_file)
        results = execute_paper_orders(
            client, orders, dry_run=False,
            skip_duplicates=not allow_duplicate,
            auto_enable_analyzer=enable_analyzer,
        )
        if exit_state_path is not None:
            if tier == "scalp":
                from .screener.scalp_scan import exit_policy_from_scalp_preset

                ep_cfg = exit_policy_from_scalp_preset(mode_override=exit_modes[0])
            else:
                ep_cfg = ExitPolicyConfig(mode=exit_modes[0])
            mgr = PositionExitManager(
                ep_cfg,
                state_path=exit_state_path,
            )
            for req, r in zip(orders, results):
                if r.get("execution_status") == "SUBMITTED_ANALYZER":
                    und_key = (req.underlying or req.symbol).upper()
                    mgr.register_order(
                        req,
                        spot_entry=spot_by_underlying.get(und_key),
                        exit_mode=(None if do_tag_mode else exit_modes[0]),
                        entry_orderid=r.get("orderid"),
                        entry_pricetype=req.pricetype,
                    )
    else:
        results = [
            {**o.summary_dict(), "execution_status": "DRY_RUN", "orderid": None}
            for o in orders
        ]

    if as_json:
        click.echo(_json.dumps({"orders": results, "skipped": skipped}, indent=2, default=str))
        return

    mode_lbl = "EXECUTED (Analyzer Mode)" if execute else "DRY-RUN PREVIEW (pass --execute to send)"
    t = Table(title=f"OpenAlgo Paper Orders — {mode_lbl}")
    for col, justify in (("strategy", "left"), ("symbol", "left"), ("exch", "center"),
                         ("action", "center"), ("qty", "right"), ("type", "center"),
                         ("price", "right"), ("prod", "center"), ("sl/tgt", "right"), ("status", "left")):
        t.add_column(col, justify=justify)
    for r in results:
        st_txt = str(r["execution_status"])
        if r.get("orderid"):
            st_txt = f"{st_txt} (#{r['orderid']})"
        t.add_row(
            str(r.get("strategy") or strat_name),
            str(r["symbol"]), str(r["exchange"]), str(r["action"]),
            str(r["quantity"]), str(r["pricetype"]), _cell(r.get("price")),
            str(r["product"]), f"{_cell(r.get('option_stop'))}/{_cell(r.get('option_target'))}",
            st_txt,
        )
    console.print(t)
    if skipped:
        console.print(f"[dim]Skipped ({len(skipped)}): {skipped}[/dim]")


@paper_cmd.command("order")
@click.option("--symbol", required=True, help="OpenAlgo symbol (e.g. M&M29DEC263400CE or RELIANCE)")
@click.option("--exchange", type=click.Choice(["NFO", "NSE", "BSE", "BFO", "MCX"]), default="NFO", show_default=True)
@click.option("--action", type=click.Choice(["BUY", "SELL"]), default="BUY", show_default=True)
@click.option("--qty", type=int, required=True, help="total quantity in shares/units (lots * lot_size)")
@click.option("--pricetype", type=click.Choice(["LIMIT", "MARKET", "SL", "SL-M"]), default="LIMIT", show_default=True)
@click.option("--price", type=float, default=0.0, show_default=True)
@click.option("--trigger-price", type=float, default=0.0, show_default=True)
@click.option("--product", type=click.Choice(["MIS", "NRML", "CNC"]), default="MIS", show_default=True)
@click.option("--enable-analyzer", is_flag=True)
@click.option("--host", default=None)
@click.option("--api-key", default=None)
@click.option("--strategy", default=None)
@click.option("--env-file", type=click.Path(path_type=Path), default=None)
@_catch_data_error
def paper_manual_order(symbol, exchange, action, qty, pricetype, price, trigger_price,
                       product, enable_analyzer, host, api_key, strategy, env_file) -> None:
    """Place a single manual paper order in OpenAlgo Analyzer Mode."""
    from .execution.openalgo import OpenAlgoOrderRequest

    client = _openalgo_client(host, api_key, strategy, env_file)
    req = OpenAlgoOrderRequest(
        symbol=symbol.upper().strip(),
        exchange=exchange,
        action=action,
        quantity=qty,
        pricetype=pricetype,
        product=product,
        price=price,
        trigger_price=trigger_price,
        strategy=client.config.strategy,
    )
    resp = client.place_order(req, auto_enable_analyzer=enable_analyzer)
    console.print(f"[bold green]Submitted to OpenAlgo Analyzer[/bold green]: {resp}")


@paper_cmd.command("positions")
@click.option("--host", default=None)
@click.option("--api-key", default=None)
@click.option("--env-file", type=click.Path(path_type=Path), default=None)
@click.option("--json", "as_json", is_flag=True)
@_catch_data_error
def paper_positions(host, api_key, env_file, as_json) -> None:
    """Show open/closed paper positions in OpenAlgo Analyzer Mode."""
    import json as _json

    client = _openalgo_client(host, api_key, None, env_file)
    pos = client.positionbook()
    if as_json:
        click.echo(_json.dumps(pos, indent=2, default=str))
        return
    if not pos:
        console.print("[dim]no paper positions in OpenAlgo positionbook[/dim]")
        return
    t = Table(title="OpenAlgo Paper Positions")
    for col, justify in (("symbol", "left"), ("exch", "center"), ("prod", "center"),
                         ("qty", "right"), ("avg_px", "right"), ("ltp", "right"), ("pnl", "right")):
        t.add_column(col, justify=justify)
    for p in pos:
        t.add_row(
            str(p.get("symbol") or "-"),
            str(p.get("exchange") or "-"),
            str(p.get("product") or "-"),
            str(p.get("quantity") or p.get("netqty") or 0),
            _cell(p.get("average_price") or p.get("netprice")),
            _cell(p.get("ltp")),
            _cell(p.get("pnl") or p.get("m2m")),
        )
    console.print(t)


@paper_cmd.command("orders")
@click.option("--host", default=None)
@click.option("--api-key", default=None)
@click.option("--env-file", type=click.Path(path_type=Path), default=None)
@click.option("--json", "as_json", is_flag=True)
@_catch_data_error
def paper_orders(host, api_key, env_file, as_json) -> None:
    """Show today's paper orders from OpenAlgo orderbook."""
    import json as _json

    client = _openalgo_client(host, api_key, None, env_file)
    ob = client.orderbook()
    if as_json:
        click.echo(_json.dumps(ob, indent=2, default=str))
        return
    orders = ob.get("orders") or []
    if not orders:
        console.print("[dim]no paper orders in OpenAlgo orderbook today[/dim]")
        return
    t = Table(title="OpenAlgo Paper Orderbook")
    for col, justify in (("orderid", "left"), ("symbol", "left"), ("action", "center"),
                         ("qty", "right"), ("price", "right"), ("status", "left"), ("time", "left")):
        t.add_column(col, justify=justify)
    for o in orders:
        t.add_row(
            str(o.get("orderid") or "-"),
            str(o.get("symbol") or "-"),
            str(o.get("action") or "-"),
            str(o.get("quantity") or 0),
            _cell(o.get("price")),
            str(o.get("order_status") or "-"),
            str(o.get("timestamp") or "-"),
        )
    console.print(t)


@paper_cmd.command("close-all")
@click.option("--strategy", default=None,
              help="only square off positions tagged with this strategy (A/B __exit_mode variants included)")
@click.option("--all-tiers/--single", default=True, show_default=True,
              help="when --strategy is omitted, close every tvlab-prefixed tier/A-B variant")
@click.option("--force", is_flag=True,
              help="ALSO call OpenAlgo /closeposition, which squares off EVERY position in the account, "
                   "including strategies not opened by tvlab")
@click.option("--exit-state", "exit_state_path", type=click.Path(path_type=Path),
              default=Path("data/cache/paper_open_positions.json"), show_default=True,
              help="cancel any tracked resting SL-M orders & clear persisted watch state if present")
@click.option("--enable-analyzer", is_flag=True)
@click.option("--host", default=None)
@click.option("--api-key", default=None)
@click.option("--env-file", type=click.Path(path_type=Path), default=None)
@_catch_data_error
def paper_close_all(strategy, all_tiers, force, exit_state_path, enable_analyzer, host, api_key, env_file) -> None:
    """Square off tvlab paper positions without touching other strategies' positions.

    OpenAlgo's ``/closeposition`` ignores the strategy it is given and closes the
    whole account. tvlab therefore attributes open positions to strategies from
    the tradebook and exits each one individually with a tagged ``SELL MARKET``.
    Pass ``--force`` only when an account-wide square-off is really intended.
    """
    from .execution.exit_manager import PositionExitManager

    client = _openalgo_client(host, api_key, strategy, env_file)
    base = client.config.strategy or "tvlab"
    tagged_closed = []
    if exit_state_path is not None and exit_state_path.exists():
        mgr = PositionExitManager(state_path=exit_state_path)
        if mgr.positions:
            tagged_closed = mgr.close_all_eod(
                client, product=None, strategy=strategy,
                auto_enable_analyzer=enable_analyzer,
            )
            if strategy is None:
                mgr.reset()

    already_closed = {
        (
            str(e.get("strategy") or "").strip().lower(),
            str(e.get("symbol") or "").upper(),
            str(e.get("exchange") or "").upper(),
        )
        for e in tagged_closed
        if e.get("symbol") and e.get("strategy")
    }
    from .execution.report import load_historical_trades_for_attribution

    hist_trades = load_historical_trades_for_attribution()
    if strategy:
        scoped = client.close_strategy_positions(
            strategy=strategy, auto_enable_analyzer=enable_analyzer,
            exclude_positions=already_closed,
            historical_trades=hist_trades,
        )
    elif all_tiers:
        scoped = client.close_strategy_positions(
            strategy_prefix=base, auto_enable_analyzer=enable_analyzer,
            exclude_positions=already_closed,
            historical_trades=hist_trades,
        )
    else:
        scoped = client.close_strategy_positions(
            strategy=base, auto_enable_analyzer=enable_analyzer,
            exclude_positions=already_closed,
            historical_trades=hist_trades,
        )

    summary: Dict[str, Any] = {
        "strategy_scoped": scoped["executed"],
        "errors": scoped["errors"],
    }
    if tagged_closed:
        summary["tagged_eod"] = tagged_closed

    if force:
        summary["global_squareoff"] = client.close_position(
            strategy=strategy, auto_enable_analyzer=enable_analyzer,
        )
    elif scoped.get("truly_unattributed", scoped["unattributed"]):
        console.print(
            "[yellow]Left "
            f"{scoped.get('truly_unattributed', scoped['unattributed'])} unit(s) open that could not be attributed to a strategy. "
            "Re-run with --force to square off the entire OpenAlgo account.[/yellow]"
        )
    console.print(f"[bold green]Closed paper positions[/bold green]: {summary}")


def _make_watch_session(cfg_intra, wcfg, *, client, http, quote_feed):
    from .execution.watch import PaperWatchSession

    return PaperWatchSession(
        cfg_intra, wcfg, client=client, http=http, quote_feed=quote_feed,
    )


@paper_cmd.command("watch")
@click.option("--interval", type=int, default=60, show_default=True,
              help="poll interval in seconds (min 15s)")
@click.option("--top-fo", type=int, default=100, show_default=True,
              help="NIFTY + top N liquid F&O names")
@click.option("--tier", type=click.Choice(["strong", "weak", "high", "scalp", "both", "all"]),
              default="weak", show_default=True)
@click.option("--product", type=click.Choice(["MIS", "NRML"]), default="MIS", show_default=True)
@click.option("--market-order", is_flag=True, help="use MARKET instead of LIMIT @ opt_entry_limit")
@click.option("--chain-source", type=click.Choice(["auto", "nse", "dhan"]), default="auto", show_default=True)
@click.option("--max-orders-day", type=int, default=5, show_default=True)
@click.option("--max-orders-cycle", type=int, default=2, show_default=True)
@click.option("--capital", type=float, default=100_000.0, show_default=True)
@click.option("--execute", is_flag=True,
              help="submit approved picks to OpenAlgo Analyzer Mode (default: print suggestions only)")
@click.option("--enable-analyzer", is_flag=True,
              help="turn ON OpenAlgo Analyzer Mode automatically if OFF")
@click.option("--no-eod-close", is_flag=True,
              help="do not auto-close MIS positions at 15:15 IST")
@click.option("--force-global-close", is_flag=True,
              help="EOD fallback: call OpenAlgo /closeposition, which squares off EVERY account position "
                   "(default: only exits tagged positions tvlab can attribute to a strategy)")
@click.option("--exit-mode", default="dynamic", show_default=True,
              help="exit arm(s): dynamic | static | off | ab (all 3 A/B arms simultaneously) | comma list")
@click.option("--tag-exit-mode", is_flag=True,
              help="always append __<exit_mode> to OpenAlgo strategy name even in single-mode runs")
@click.option("--breakeven-pct", type=float, default=0.35, show_default=True,
              help="dynamic mode: option gain fraction to move SL to breakeven (+2% buffer)")
@click.option("--trail-pct", type=float, default=0.20, show_default=True,
              help="dynamic mode: trailing stop drawdown fraction off peak option LTP (after +50%)")
@click.option("--entry-timeout-min", type=float, default=10.0, show_default=True,
              help="cancel unfilled LIMIT entry orders after N minutes (0 disables)")
@click.option("--protect-broker-sl", is_flag=True,
              help="single-arm live/paper safety: place & ratchet resting SELL SL-M child order on OpenAlgo")
@click.option("--no-spark", is_flag=True, help="disable batch Spark/Fyers Stage-1 pre-filter")
@click.option("--no-sector", is_flag=True, help="skip Sector RS lookup")
@click.option("--no-news", is_flag=True, help="skip Google News RSS check")
@click.option("--log", "log_to", type=click.Path(path_type=Path),
              default=DEFAULT_SCAN_LOG, show_default=False,
              help="append scanned setups by tier to this JSONL forward log")
@click.option("--no-log", is_flag=True, help="do not write to scan_log.jsonl during watch cycles")
@click.option("--max-cycles", type=int, default=0, show_default=True,
              help="stop after N cycles (0 = run until 15:15/15:30 IST or Ctrl+C)")
@click.option("--once", is_flag=True, help="run exactly 1 cycle and exit (same as --max-cycles 1)")
@click.option("--fyers-creds", type=click.Path(path_type=Path),
              default=Path("data/cache/creds.env"), show_default=True)
@click.option("--host", default=None)
@click.option("--api-key", default=None)
@click.option("--strategy", default=None)
@click.option("--env-file", type=click.Path(path_type=Path), default=None)
@click.option("--json", "as_json", is_flag=True, help="emit one JSON line per cycle")
@_catch_data_error
def paper_watch(interval, top_fo, tier, product, market_order, chain_source,
                max_orders_day, max_orders_cycle, capital, execute, enable_analyzer,
                no_eod_close, force_global_close, exit_mode, tag_exit_mode, breakeven_pct, trail_pct,
                entry_timeout_min, protect_broker_sl, no_spark, no_sector, no_news, log_to, no_log, max_cycles, once,
                fyers_creds, host, api_key, strategy, env_file, as_json) -> None:
    """Continuously scan every ``--interval`` seconds with daily/batch caching.

    Uses Fyers batch quotes or Yahoo ``spark`` (20 symbols/call) for Stage-1
    checks and caches ``1d`` bars & Sector RS in memory so all-day 1-min
    polling (09:15-15:30 IST) avoids Yahoo/NSE rate-limit blocks.
    """
    import json as _json
    from .execution.exit_manager import ExitPolicyConfig, parse_exit_modes
    from .execution.watch import WatchConfig

    try:
        parsed_modes = parse_exit_modes(exit_mode)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--exit-mode") from exc

    cfg_intra = _cfg("indian_equities", "intraday", None, ())
    if tier == "scalp":
        from .screener.scalp_scan import exit_policy_from_scalp_preset

        watch_ep = exit_policy_from_scalp_preset(mode_override=parsed_modes[0])
    else:
        watch_ep = ExitPolicyConfig(
            mode=parsed_modes[0],
            breakeven_at_gain_pct=breakeven_pct,
            trail_drawdown_pct=trail_pct,
            entry_timeout_min=entry_timeout_min,
            protect_broker_sl=bool(protect_broker_sl and len(parsed_modes) == 1),
        )

    wcfg = WatchConfig(
        interval_sec=max(15, int(interval)),
        top_fo=top_fo,
        tier=tier,
        product=product,
        pricetype="MARKET" if market_order else "LIMIT",
        capital=capital,
        max_orders_per_day=max_orders_day,
        max_orders_per_cycle=max_orders_cycle,
        chain_source=chain_source,
        auto_execute=execute,
        auto_close_eod=not no_eod_close,
        force_global_squareoff=force_global_close,
        enable_analyzer=enable_analyzer,
        include_sector_rs=not no_sector,
        include_news=not no_news,
        use_batch_prefilter=not no_spark,
        scan_log_path=None if no_log else log_to,
        exit_mode=exit_mode,
        tag_exit_mode=True if (tag_exit_mode or len(parsed_modes) > 1) else None,
        exit_policy=watch_ep,
        exit_state_path=Path("data/cache/paper_open_positions.json"),
        live_trades_path=Path("data/cache/live_trades.jsonl"),
    )
    client = _openalgo_client(host, api_key, strategy, env_file) if execute else None
    if client is not None and execute:
        client.ensure_analyzer_mode(auto_enable=enable_analyzer)
    http = _chain_client()

    quote_feed = None
    if not no_spark:
        try:
            from .data.fyers import load_quote_feed

            f = load_quote_feed(creds_file=fyers_creds)
            if f.credentials is not None and (f.tokens.access_token and not f.tokens.access_token_expired()):
                quote_feed = f
        except Exception:  # noqa: BLE001
            quote_feed = None

    sess = _make_watch_session(cfg_intra, wcfg, client=client, http=http, quote_feed=quote_feed)
    limit_cycles = 1 if once else max_cycles

    if not as_json:
        mode_lbl = "[bold green]AUTO-EXECUTE (Analyzer)[/bold green]" if execute else "[cyan]SUGGESTIONS ONLY (dry-run)[/cyan]"
        exit_lbl = ",".join(parsed_modes) + (" (A/B tagged)" if wcfg.tag_exit_mode else "")
        console.print(
            f"[bold]tvlab paper watch[/bold] | Mode: {mode_lbl} | Tier: {tier} | "
            f"Exit: {exit_lbl} | Interval: {wcfg.interval_sec}s | Top-FO: {top_fo} | Max/day: {max_orders_day}"
        )

    def _on_cycle(res) -> None:
        if as_json:
            click.echo(_json.dumps(res.to_dict(), default=str))
            return
        src_txt = f" prefilter={res.prefilter_source}" if res.prefilter_source else ""
        console.print(
            f"[{res.timestamp_ist}] state={res.state}{src_txt} | "
            f"probed={len(res.triggered_symbols)} | approved={len(res.approved_symbols)} | "
            f"orders_today={res.orders_submitted_today}"
        )
        for o in res.orders:
            st = o.get("execution_status")
            if st == "SL_UPDATED":
                console.print(
                    f"  -> {st} | {o.get('symbol')} SL ₹{o.get('prev_stop')} -> ₹{o.get('active_stop')} "
                    f"(LTP ₹{o.get('ltp')}, Peak ₹{o.get('best_opt_ltp')})"
                )
            elif st in ("BROKER_SL_PLACED", "BROKER_SL_MODIFIED", "EXIT_FILLED_BY_BROKER_SL"):
                console.print(
                    f"  -> {st} | {o.get('symbol')} trig=₹{o.get('active_stop') or o.get('trigger_price') or o.get('price', '-')}"
                    + (f" #{o['orderid']}" if o.get("orderid") else "")
                )
            elif st in ("ENTRY_CANCELLED", "ENTRY_REJECTED", "CANCEL_SUGGESTION"):
                console.print(
                    f"  -> {st} ({o.get('reason')}) | {o.get('symbol')} #{o.get('orderid', '-')}"
                )
            elif st in ("EXIT_EXECUTED", "EXIT_SUGGESTION", "EXIT_ERROR"):
                console.print(
                    f"  -> {st} ({o.get('reason')}) | {o.get('symbol')} qty={o.get('quantity', '-')} "
                    f"@ LTP ₹{o.get('ltp', '-')} (Gain {o.get('gain_pct', '-')}%, Peak ₹{o.get('best_opt_ltp', '-')})"
                    + (f" #{o['orderid']}" if o.get("orderid") else "")
                )
            else:
                console.print(
                    f"  -> {st} | {o.get('symbol') or o.get('action')} "
                    f"qty={o.get('quantity', '-')} @ ₹{o.get('price', '-')} "
                    f"(SL ₹{o.get('option_stop', '-')}/TGT ₹{o.get('option_target', '-')})"
                    + (f" #{o['orderid']}" if o.get("orderid") else "")
                )
        if res.errors:
            console.print(f"  [dim]errors ({len(res.errors)}): {list(res.errors.items())[:3]}[/dim]")

    try:
        sess.run_loop(max_cycles=limit_cycles, on_cycle=_on_cycle)
    except KeyboardInterrupt:
        if not as_json:
            console.print("\n[yellow]Watcher stopped by user.[/yellow]")


@paper_cmd.command("report")
@click.option("--db", "db_path", type=click.Path(path_type=Path), default=None,
              help="path to OpenAlgo sandbox.db (default: vendor/openalgo/db/sandbox.db)")
@click.option("--live-trades", "live_trades_path", type=click.Path(path_type=Path), default=None,
              help="path to archived live trades JSONL (default: data/cache/live_trades.jsonl)")
@click.option("--source", type=click.Choice(["auto", "sandbox", "live", "both"]),
              default="auto", show_default=True,
              help="evaluate Analyzer sandbox.db, archived live_trades.jsonl, or both")
@click.option("--sync-live", is_flag=True,
              help="pull today's OpenAlgo /api/v1/tradebook into live_trades.jsonl before scoring")
@click.option("--host", default=None)
@click.option("--api-key", default=None)
@click.option("--env-file", type=click.Path(path_type=Path), default=None)
@click.option("--days", type=int, default=None,
              help="evaluate last N days (omit for all available history)")
@click.option("--strategy", default="tvlab", show_default=True,
              help="strategy prefix to group (<prefix>_strong, _weak, _high, _delivery, _swing_opt)")
@click.option("--all-strategies", is_flag=True,
              help="include all strategies in sandbox.db regardless of prefix")
@click.option("--scan-log", "scan_log_path", type=click.Path(path_type=Path),
              default=DEFAULT_SCAN_LOG, show_default=False,
              help="optional scan_log.jsonl for per-tier signal approval stats")
@click.option("--no-scan-log", is_flag=True, help="skip reading scan_log.jsonl")
@click.option("--all-tiers", is_flag=True,
              help="include canonical tiers even when they have zero trades")
@click.option("--json", "as_json", is_flag=True, help="emit machine-readable JSON")
@_catch_data_error
def paper_report(db_path, live_trades_path, source, sync_live, host, api_key, env_file,
                 days, strategy, all_strategies, scan_log_path,
                 no_scan_log, all_tiers, as_json) -> None:
    """Compare paper/live performance across all scanners from OpenAlgo history."""
    import json as _json
    from .execution.report import (
        DEFAULT_LIVE_TRADES_PATH,
        archive_live_trades,
        build_scanner_report,
    )

    lt_path = live_trades_path if live_trades_path is not None else DEFAULT_LIVE_TRADES_PATH
    if sync_live:
        client = _openalgo_client(host, api_key, strategy, env_file)
        archive_live_trades(client, archive_path=lt_path, default_strategy=strategy or "tvlab")

    card = build_scanner_report(
        db_path=db_path,
        live_trades_path=lt_path,
        source=source,
        days=days,
        strategy_prefix=None if all_strategies else strategy,
        scan_log_path=None if no_scan_log else scan_log_path,
        include_empty_tiers=all_tiers,
    )
    if as_json:
        click.echo(_json.dumps(card.to_dict(), indent=2, default=str))
        return

    win_lbl = f"Last {days}d" if days else "All History"
    src_lbl = card.totals.get("source") or source
    console.print(
        f"\n[bold cyan]TVLAB PAPER SCORECARD[/bold cyan] | Source: {src_lbl} | Window: {win_lbl} | "
        f"DB: {card.db_path} ({'found' if card.db_exists else 'not created yet'})"
    )
    if card.best_scanner:
        console.print(f"[bold green]Best Scanner[/bold green]: {card.best_scanner}")
    if getattr(card, "best_exit_mode", None):
        console.print(f"[bold green]Best Exit Mode (A/B)[/bold green]: {card.best_exit_mode}")

    if card.scanners:
        t = Table(title="Per-Scanner Comparison (FIFO Realized Trades & Costs)")
        for col, justify in (
            ("Tier", "left"), ("ExitMode", "center"), ("Strategy", "left"), ("Orders", "right"), ("RT Trades", "right"),
            ("Open", "right"), ("W/L", "center"), ("Win%", "right"),
            ("Gross PnL", "right"), ("Charges", "right"), ("Net PnL", "right"),
            ("PF", "right"), ("Expectancy", "right"), ("Max DD", "right"),
        ):
            t.add_column(col, justify=justify)
        for s in card.scanners:
            net_style = "green" if s.net_pnl > 0 else ("red" if s.net_pnl < 0 else "dim")
            t.add_row(
                s.tier,
                s.exit_mode,
                s.strategy,
                str(s.orders_total),
                str(s.round_trips),
                str(s.open_positions),
                f"{s.wins}/{s.losses}",
                f"{s.win_rate_pct:.1f}%" if s.win_rate_pct is not None else "-",
                f"{s.gross_pnl:+,.2f}",
                f"{s.charges:,.2f}",
                f"[{net_style}]{s.net_pnl:+,.2f}[/{net_style}]",
                f"{s.profit_factor:.2f}" if s.profit_factor is not None else "-",
                f"{s.expectancy:+,.2f}" if s.expectancy is not None else "-",
                f"{s.max_drawdown:,.2f}",
            )
        console.print(t)
        tot = card.totals
        console.print(
            f"[dim]Totals: orders={tot.get('orders_total', 0)} | round_trips={tot.get('round_trips', 0)} | "
            f"net_pnl={tot.get('net_pnl', 0.0):+,.2f} | open_db_pos={tot.get('open_positions_db', 0)}[/dim]"
        )
    else:
        console.print(
            "[yellow]No paper trades/orders recorded yet for this filter. "
            "Run `tvlab paper scan-trade --tier all --execute` or `tvlab paper watch --tier all --execute`.[/yellow]"
        )

    ab_rows = [r for r in (getattr(card, "exit_mode_summary", []) or []) if r.get("exit_mode") != "DEFAULT"]
    if ab_rows:
        et = Table(title="A/B Exit Mode Comparison (DYNAMIC vs STATIC vs OFF)")
        for col, justify in (
            ("Exit Mode", "left"), ("Orders", "right"), ("RT Trades", "right"), ("Open", "right"),
            ("W/L", "center"), ("Win%", "right"), ("Net PnL", "right"),
            ("PF", "right"), ("Expectancy", "right"), ("Max DD", "right"),
        ):
            et.add_column(col, justify=justify)
        for r in ab_rows:
            net_v = float(r.get("net_pnl") or 0.0)
            nst = "green" if net_v > 0 else ("red" if net_v < 0 else "dim")
            et.add_row(
                str(r["exit_mode"]),
                str(r.get("orders_total", 0)),
                str(r.get("round_trips", 0)),
                str(r.get("open_positions", 0)),
                f"{r.get('wins', 0)}/{r.get('losses', 0)}",
                f"{r['win_rate_pct']:.1f}%" if r.get("win_rate_pct") is not None else "-",
                f"[{nst}]{net_v:+,.2f}[/{nst}]",
                f"{r['profit_factor']:.2f}" if r.get("profit_factor") is not None else "-",
                f"{r['expectancy']:+,.2f}" if r.get("expectancy") is not None else "-",
                f"{float(r.get('max_drawdown') or 0.0):,.2f}",
            )
        console.print(et)

    if card.scan_log_summary:
        lt = Table(title="Signal Funnel by Scanner Tier (scan_log.jsonl)")
        for col, justify in (("Tier", "left"), ("Logged", "right"), ("Approved", "right"), ("Approval%", "right")):
            lt.add_column(col, justify=justify)
        for row in card.scan_log_summary:
            lt.add_row(
                str(row["tier"]),
                str(row["signals_logged"]),
                str(row["signals_approved"]),
                f"{row['approval_rate_pct']:.1f}%" if row.get("approval_rate_pct") is not None else "-",
            )
        console.print(lt)


def main() -> None:
    cli(prog_name="tvlab")


if __name__ == "__main__":
    main()
