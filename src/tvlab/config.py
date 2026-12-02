"""Typed configuration for tvlab.

Configs are layered: ``config/default.yaml`` -> ``config/markets/<market>.yaml``
-> ``config/styles/<style>.yaml`` -> CLI overrides. Later layers win.

Everything is a frozen dataclass so a backtest can record exactly what it ran
with, and so nothing downstream can silently mutate the risk parameters.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"


@dataclass(frozen=True)
class RiskConfig:
    """Position sizing and drawdown governance.

    ``risk_per_trade`` is the fraction of *current* equity placed at risk on a
    single trade (i.e. the loss realised if the stop is hit), not the notional.
    """

    risk_per_trade: float = 0.005          # 0.5% - conservative default
    max_position_pct: float = 0.25         # cap notional at 25% of equity
    max_drawdown_pct: float = 0.10         # halt trading if equity DD exceeds 10%
    daily_loss_limit_pct: float = 0.02     # stop opening new trades for the day at -2%
    max_open_positions: int = 5
    max_correlated_positions: int = 2
    #: pairwise return correlation at or above which two symbols count as ONE bet
    #: for ``max_correlated_positions``. Calibrated per market: crypto alts sit
    #: around 0.6-0.8, FX majors around 0.1-0.3. A single global threshold is
    #: wrong in both directions - too high for crypto (the cap never fires, so
    #: ten alts are treated as ten independent bets) and too low for FX (it
    #: fires on pairs that really are diversifying).
    correlation_threshold: float = 0.60
    max_leverage: float = 1.0
    allow_short: bool = True
    #: scale exposure down linearly once DD passes this fraction of the hard limit
    dd_throttle_start: float = 0.5
    min_stop_distance_pct: float = 0.0015  # ignore absurdly tight stops
    max_stop_distance_pct: float = 0.25    # ignore absurdly wide stops


@dataclass(frozen=True)
class CostConfig:
    """Execution costs. Under-modelling these is the #1 source of fake edges."""

    fee_bps: float = 5.0        # per side, as basis points of notional
    slippage_bps: float = 2.0   # per side, adverse price move on fill
    min_commission: float = 0.0 # absolute floor per order (quote currency)


@dataclass(frozen=True)
class UniverseConfig:
    symbols: tuple = ()
    market: str = "crypto"
    exchange: str = "binance"
    quote_currency: str = "USDT"
    min_quote_volume: float = 1_000_000.0
    #: Cap on a universe built *from the data source* (an index listing or the
    #: screener). ``0`` or negative means no cap - which is what the Indian market
    #: config sets, because "NIFTY 500 + F&O" is the universe, not 12 names. The
    #: hand-typed ``symbols`` list is never truncated by this.
    max_symbols: int = 20
    #: Which NSE index ``--data-source nse`` pulls its universe and market-watch
    #: snapshot from. One market-watch call returns every member with price,
    #: volume and traded value, so this replaces a hand-typed symbol list with
    #: whatever NSE says the index contains today. Also accepts the special name
    #: "SECURITIES IN F&O". Ignored by every other data source.
    nse_index: str = "NIFTY 500"
    #: Causal cross-sectional relative-strength filter: keep only the top/bottom
    #: fraction of symbols ranked by prior-session returns (None = disabled).
    rs_top_pct: Optional[float] = None
    rs_lookback_sessions: int = 20


@dataclass(frozen=True)
class TimeframeConfig:
    #: bar size signals are generated and executed on
    execution: str = "4h"
    #: higher timeframe used for the trend/regime filter (None = disable)
    bias: Optional[str] = "1d"
    #: lower timeframe for entry refinement (None = same as execution)
    entry: Optional[str] = None


@dataclass(frozen=True)
class StrategyConfig:
    name: str = "smc_trend"
    params: Dict[str, Any] = field(default_factory=dict)
    #: which strategy ``params`` were written for. A style config sets both name
    #: and params together; if you then switch ``strategy.name`` the stale params
    #: must NOT follow, or e.g. buy-and-hold inherits a 90-bar time exit.
    #: Defaults to ``name`` at load time when not given explicitly.
    params_for: str = ""


@dataclass(frozen=True)
class BacktestConfig:
    start: Optional[str] = None
    end: Optional[str] = None
    initial_capital: float = 100_000.0
    #: how to resolve a bar that touches both stop and target
    #: "pessimistic" (default) assumes the stop is hit first
    intrabar_fill: str = "pessimistic"
    #: enter at the open of the bar *after* the signal bar (no lookahead)
    entry_on_next_open: bool = True
    max_bars_in_trade: Optional[int] = None
    seed: int = 42
    #: trail the stop this many ATRs behind the best price since entry.
    #: ``None`` (default) leaves the stop where the signal put it.
    trail_atr_mult: Optional[float] = None
    #: once the trade is this many R in profit, move the stop to the entry price.
    #: ``None`` (default) never moves it.
    breakeven_at_r: Optional[float] = None
    #: when True and the signal frame provides a finite ``entry_price``,
    #: execute entries as passive limit orders (filling only if the next bar
    #: trades through the limit level, without adverse market-order slippage).
    use_limit_entries: bool = False


@dataclass(frozen=True)
class WalkForwardConfig:
    enabled: bool = True
    n_splits: int = 5
    train_pct: float = 0.6
    rolling: bool = True
    min_train_bars: int = 500
    min_test_bars: int = 150
    #: optimisation objective: "deflated_sharpe" | "profit_factor" | "expectancy"
    objective: str = "deflated_sharpe"
    max_trials: int = 64


@dataclass(frozen=True)
class MonteCarloConfig:
    enabled: bool = True
    n_sims: int = 2_000
    confidence: float = 0.95
    #: resample whole blocks of trades to preserve short-term autocorrelation
    block_size: int = 20
    seed: int = 7


@dataclass(frozen=True)
class DataConfig:
    #: synthetic | csv | ccxt | yfinance | tvscreener | nse | yahoo_chart
    source: str = "synthetic"
    cache_dir: str = "data/cache"
    synthetic_bars: int = 4_000
    synthetic_seed: int = 20261123
    #: Where `--data-source csv` reads bars from. Relative paths resolve against
    #: the repo root. This is the directory `tvlab data --export PATH` writes to,
    #: so the export -> study round trip is one flag instead of a file move.
    #:
    #: It used to be hardcoded to `<cache_dir>/csv`, i.e. *inside the cache*, which
    #: meant it could not be pointed anywhere else, did not exist on a fresh clone,
    #: and was deleted whenever the cache was cleared.
    csv_root: str = "data/live"
    #: Optional benchmark/index symbol for causal market/ORB regime alignment
    #: (e.g. "^NSEI" for indian_equities, "SPY" for us_equities).
    regime_symbol: Optional[str] = None
    #: Optional ISO date (e.g. "2025-01-01"): exclude bars >= holdout_start
    #: during research/variant runs so a locked hold-out period stays untouched.
    holdout_start: Optional[str] = None


@dataclass(frozen=True)
class OutputConfig:
    dir: str = "output"
    plots: bool = True
    dpi: int = 130


@dataclass(frozen=True)
class FundamentalsConfig:
    """Fundamental gates, applied *on top of* the cost-aware technical ranking.

    Off by default. Three of the five markets have no meaningful fundamentals at all
    - crypto, forex and MCX commodities - so this is enabled per market in
    ``config/markets/*.yaml`` rather than globally, and a market that enables it
    must have a source that can actually serve it. A futures contract has no
    earnings date, no book value and no market cap; the gate that matters for it
    is the roll, which is a data problem, not a fundamental one.

    Every threshold is ``None`` = not applied. A filter that is not set must not
    silently become "anything passes" *and* must not become "everything fails"; it
    is simply not evaluated.

    **Missing data is a third outcome, not a pass.** If a symbol does not report a
    field that an *active* filter needs, it is neither approved nor rejected - it
    goes to an ``unrated`` bucket with the missing field named. Silently passing it
    would let an unfiltered name into a ranked shortlist; silently rejecting it
    would turn an endpoint gap into a market verdict, which is the same mistake the
    data-failure handling elsewhere in this repo exists to prevent.
    """

    enabled: bool = False

    # --- scale and liquidity -------------------------------------------------
    min_market_cap: Optional[float] = None

    # --- valuation -----------------------------------------------------------
    max_pe_ttm: Optional[float] = None
    max_price_to_book: Optional[float] = None
    max_price_to_sales: Optional[float] = None
    max_ev_to_ebitda: Optional[float] = None

    # --- quality -------------------------------------------------------------
    min_roe: Optional[float] = None
    min_operating_margin: Optional[float] = None
    min_net_margin: Optional[float] = None
    min_revenue_growth_yoy: Optional[float] = None
    min_eps_growth_yoy: Optional[float] = None

    # --- balance sheet -------------------------------------------------------
    max_debt_to_equity: Optional[float] = None
    min_current_ratio: Optional[float] = None
    require_positive_free_cash_flow: bool = False

    # --- income to the holder ------------------------------------------------
    min_dividend_yield: Optional[float] = None
    max_dividend_payout: Optional[float] = None

    # --- the street's own view -----------------------------------------------
    #: TradingView's analyst mark: 0 = strong sell ... 5 = strong buy.
    min_analyst_rating: Optional[float] = None

    #: Do not open a position this many calendar days before an earnings release.
    #: A swing trade held through a report is an unhedgeable overnight gap, and no
    #: stop survives it - the position opens at the new price. This is the single
    #: highest-value fundamental gate for a daily workflow, and it needs nothing
    #: but a date.
    earnings_blackout_days: int = 2

    #: Also skip names whose earnings date has already passed within this window,
    #: since the reaction to a print often runs several sessions.
    earnings_aftermath_days: int = 0

    #: Extra TradingView field names to pull alongside the defaults, for anyone
    #: extending the gates. Unknown names are dropped with a warning, not fatal.
    #: Bare `tuple`, not `Tuple[str, ...]`: `_coerce` converts a YAML list to a
    #: tuple by testing `"tuple" in str(f.type)`, which is case-sensitive and would
    #: miss the capitalised spelling, leaving a list inside a frozen dataclass.
    extra_fields: tuple = ()


@dataclass(frozen=True)
class AppConfig:
    risk: RiskConfig = field(default_factory=RiskConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    timeframe: TimeframeConfig = field(default_factory=TimeframeConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    monte_carlo: MonteCarloConfig = field(default_factory=MonteCarloConfig)
    data: DataConfig = field(default_factory=DataConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    fundamentals: FundamentalsConfig = field(default_factory=FundamentalsConfig)

    #: Provenance only: which ``config/styles/*.yaml`` layer produced this config.
    #: Not a behaviour switch - every field above is already resolved. Recorded so
    #: reports, artifacts and the dashboard can name the setup they came from.
    style: Optional[str] = None

    # ------------------------------------------------------------------ utils
    def to_dict(self) -> Dict[str, Any]:
        return _to_plain(asdict(self))

    def fingerprint(self) -> str:
        """Stable hash of the config, used to name and de-duplicate runs."""
        blob = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def merge(self, overrides: Dict[str, Any]) -> "AppConfig":
        """Return a new config with ``overrides`` applied (dotted keys allowed).

        A bare ``strategy.name`` change marks the existing params as belonging to
        the *old* strategy, so they are not reused. Params supplied *with* a name
        change say something different: they were written for the strategy now
        named, so ``params_for`` follows the new name. They also replace the old
        params instead of merging into them - a per-key dotted override would
        otherwise leave the old setup's values behind for every key the two
        strategies share (``r_multiple``, ``atr_period``), and ``build_strategy``
        would either discard the supplied values as stale or silently apply a mix
        of two strategies' parameters.
        """
        overrides = dict(overrides or {})
        raw = _to_plain(asdict(self))
        for key, value in overrides.items():
            _deep_set(raw, key, value)
        strat = raw.get("strategy") or {}
        prefix = "strategy.params."
        param_keys = [k for k in overrides if k.startswith(prefix)]
        touched_params = bool(param_keys) or "strategy.params" in overrides
        renamed = strat.get("name") != self.strategy.name
        # params that were written for a strategy this config no longer runs
        stale = (self.strategy.params_for or self.strategy.name) != self.strategy.name
        if "strategy.params_for" not in overrides:
            if touched_params:
                if param_keys and (renamed or stale):
                    # the supplied keys are the whole payload for the new strategy
                    strat["params"] = {k[len(prefix):]: overrides[k] for k in param_keys}
                strat["params_for"] = strat.get("name")
            elif strat.get("name") != strat.get("params_for"):
                # keep params_for pointing at the strategy that declared them
                strat.setdefault("params_for", self.strategy.params_for or self.strategy.name)
            raw["strategy"] = strat
        cfg = AppConfig(
            style=raw.get("style", self.style),
            **{n: _coerce(c, raw.get(n) or {}) for n, c in _SECTION_TYPES.items()},
        )
        return cfg

    def periods_per_year(self) -> float:
        """Annualisation factor for this market and timeframe.

        Delegates to :func:`tvlab.data.base.bars_per_year`, the one table that
        knows a 5m NSE bar occurs 18,900 times a year, a 5m MCX bar 43,848 and a
        5m crypto bar 105,120. This method used to hold its own 24/7 table, so
        every non-crypto intraday run that reached `portfolio.allocate` was
        annualised as if the exchange never closed - 5.6x too high for an
        Indian equity and 2.4x too high for MCX.
        """
        from .data.base import bars_per_year

        return bars_per_year(self.timeframe.execution, self.universe.market)


def _to_plain(obj: Any) -> Any:
    if is_dataclass(obj):
        obj = asdict(obj)
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def _deep_set(raw: Dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = raw
    for p in parts[:-1]:
        nxt = cur.get(p)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[p] = nxt
        cur = nxt
    cur[parts[-1]] = value


_SECTION_TYPES = {
    "risk": RiskConfig,
    "costs": CostConfig,
    "universe": UniverseConfig,
    "timeframe": TimeframeConfig,
    "strategy": StrategyConfig,
    "backtest": BacktestConfig,
    "walk_forward": WalkForwardConfig,
    "monte_carlo": MonteCarloConfig,
    "data": DataConfig,
    "output": OutputConfig,
    "fundamentals": FundamentalsConfig,
}


_SCALAR_CASTS = {"int": int, "float": float, "str": str}
_TRUTHY = {"true", "yes", "y", "1", "on"}
_FALSY = {"false", "no", "n", "0", "off"}
_NULLISH = {"", "none", "null", "~", "nan"}


def _coerce_value(annotation: Any, value: Any) -> Any:
    """Coerce a scalar to its declared field type.

    Overrides arrive as strings from two very different places: the CLI's
    ``--set`` flag and the dashboard's JSON POST body (a browser ``<input>``
    yields ``"777"``, not ``777``). Without coercion a string silently lands in
    an ``int`` field and explodes deep inside pandas - far from the typo that
    caused it. Coercing here makes the failure immediate and legible, and lets
    ``None`` be expressed as ``"null"`` for Optional fields.
    """
    name = str(annotation).replace("typing.", "")
    optional = name.startswith("Optional[")
    inner = name[len("Optional["):-1] if optional else name

    if isinstance(value, str):
        if value.strip().lower() in _NULLISH:
            return None if optional else value
        target = inner if optional else name
        if target == "bool":
            low = value.strip().lower()
            if low in _TRUTHY:
                return True
            if low in _FALSY:
                return False
            raise ValueError(f"cannot interpret {value!r} as a boolean")
        cast = _SCALAR_CASTS.get(target)
        if cast is not None:
            try:
                return cast(value.strip())
            except (TypeError, ValueError):
                raise ValueError(f"cannot interpret {value!r} as {target}") from None
    if name == "bool" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    if inner == "float" and isinstance(value, int):
        return float(value)
    return value


def _coerce(cls, payload: Dict[str, Any]):
    """Build a dataclass, ignoring unknown keys and converting sequences."""
    if payload is None:
        return cls()
    valid = {f.name for f in fields(cls)}
    clean = {k: v for k, v in payload.items() if k in valid}
    for f in fields(cls):
        if f.name not in clean:
            continue
        # tuples declared in dataclasses arrive as lists from YAML
        if "tuple" in str(f.type) and isinstance(clean[f.name], list):
            clean[f.name] = tuple(clean[f.name])
        else:
            clean[f.name] = _coerce_value(f.type, clean[f.name])
    unknown = set(payload) - valid
    if unknown:
        import warnings

        warnings.warn(f"{cls.__name__}: ignoring unknown keys {sorted(unknown)}", stacklevel=2)
    return cls(**clean)


def from_dict(raw: Dict[str, Any]) -> AppConfig:
    kwargs = {}
    for name, cls in _SECTION_TYPES.items():
        kwargs[name] = _coerce(cls, raw.get(name) or {})
    strat = kwargs.get("strategy")
    if strat is not None and not strat.params_for:
        # params declared alongside a name belong to that name
        kwargs["strategy"] = StrategyConfig(
            name=strat.name, params=dict(strat.params), params_for=strat.name
        )
    return AppConfig(**kwargs)


def load_yaml(path: Path) -> Dict[str, Any]:
    if not Path(path).exists():
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_config(
    market: Optional[str] = None,
    style: Optional[str] = None,
    config_path: Optional[Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> AppConfig:
    """Layer default -> market -> style -> explicit file -> overrides."""
    merged: Dict[str, Any] = {}
    layers = [CONFIG_DIR / "default.yaml"]
    if market:
        layers.append(CONFIG_DIR / "markets" / f"{market}.yaml")
    if style:
        layers.append(CONFIG_DIR / "styles" / f"{style}.yaml")
    if config_path:
        layers.append(Path(config_path))

    #: which strategy the merged ``strategy.params`` map belongs to
    params_owner = ""
    for layer in layers:
        data = load_yaml(layer)
        if not data and layer not in (CONFIG_DIR / "default.yaml",):
            # a market/style that does not exist is a user typo, not a soft default
            if market and layer.name == f"{market}.yaml":
                raise FileNotFoundError(
                    f"No market config '{market}'. Available: "
                    f"{sorted(p.stem for p in (CONFIG_DIR / 'markets').glob('*.yaml'))}"
                )
            if style and layer.name == f"{style}.yaml":
                raise FileNotFoundError(
                    f"No style config '{style}'. Available: "
                    f"{sorted(p.stem for p in (CONFIG_DIR / 'styles').glob('*.yaml'))}"
                )
        incoming = (data or {}).get("strategy") or {}
        merged = _deep_merge(merged, data)
        if not data:
            continue
        name = incoming.get("name") or params_owner
        declared = incoming.get("params_for")
        params = incoming.get("params") or {}
        if incoming.get("name") and declared and declared != incoming["name"]:
            # the layer says "this map is another strategy's": leave it alone, and
            # ``build_strategy`` will ignore it for the name we now run
            continue
        if not incoming.get("name"):
            owner = declared or params_owner
            if owner == name or not owner:
                if params:
                    params_owner = owner or name
                continue
            # a bare ``strategy.name`` switch: the old map is stale
            merged["strategy"] = dict(merged["strategy"], name=name,
                                      params={}, params_for=name)
            params_owner = name
            continue
        if params and params_owner and params_owner != name:
            # A strategy switch is a whole new payload, not a patch. Deep-merging
            # the maps left ``smc_trend``'s eleven parameters underneath the BTST
            # preset's nine, so the preset looked like its own strategy (name,
            # params_for) while ``build_strategy`` ran it with the style's noise -
            # and the log only said "ignoring unknown params".
            merged["strategy"] = dict(merged["strategy"],
                                      params=copy.deepcopy(params))
        merged["strategy"] = dict(merged["strategy"],
                                  params_for=(declared or name))
        if params:
            params_owner = name

    cfg = from_dict(merged)
    if style:
        cfg = replace(cfg, style=style)
    if overrides:
        cfg = cfg.merge(overrides)
    return cfg


def _deep_merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
