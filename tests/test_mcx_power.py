"""Power test: can the MCX backtest find an edge that is known to be there?

The fixture in ``tests/fixtures/mcx`` is a random walk, so the near-zero gross
result it produces is only evidence about the MCX rule if the pipeline is capable
of reporting an edge when one exists. This test builds that world instead of
hoping for one:

* bars are shaped like MCX - 09:00-23:25 IST, 5m, 174 bars a session;
* the opening range (first three bars) sets the session's direction;
* the remaining 171 bars drift that way by a fixed number of basis points,
  with ordinary noise on top.

That is a world where a breakout-following rule has a *known* expectancy. The
test then asks two separate questions, because a pipeline can fail either:

1. **Does the edge appear?** Per-seed, a stronger plant must produce a better
   per-trade result than a weaker one, and the unplanted arm must lose to costs.
   Using the same seed across all three levels matches the noise, so the only
   thing that differs is the drift - the comparison cannot be seed luck.
2. **Is it the right size?** Arithmetic says a trade held for ``bars`` through a
   drift of ``d`` per bar captures ``d * bars`` of price, which in R is
   ``d * bars / stop_distance``. Measured recovery must land inside a band around
   that, not merely above zero. Recovering *more* than was planted would mean a
   lookahead leak, which is why the band has an upper edge too.

Recovery is below the planted figure by construction: a stop takes some trades
out before the drift accumulates and a 1.5R target caps the winners, so the
measured value should be a sizeable fraction of the planted one rather than equal
to it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tvlab.config import CONFIG_DIR, load_config
from tvlab.pipeline import run_study

IST = "Asia/Kolkata"
OPEN_TOD = (9, 0)
BARS_PER_SESSION = 174       # 09:00 .. 23:25 inclusive
RANGE_BARS = 3
LEVEL = 115_000.0
SYMBOL = "GOLD27JAN"
SEEDS = (11, 22, 33)

#: basis points per bar of planted drift; 0 is the control, 2.0 is ~0.45R of
#: expected edge per trade at this stop distance
DRIFTS = (0.0, 1.0, 2.0)


def _session_starts(n: int) -> list[pd.Timestamp]:
    days = pd.bdate_range("2026-11-02", periods=n)
    return [d + pd.Timedelta(hours=OPEN_TOD[0]) for d in days]


def _bars(opens: np.ndarray, closes: np.ndarray, rng: np.random.Generator):
    """OHLC with wicks that always contain the body."""
    wick = (np.abs(closes - opens) * 0.5 + LEVEL * 2e-5) * (0.5 + rng.random(len(opens)))
    return (opens, np.maximum(opens, closes) + wick,
            np.minimum(opens, closes) - wick, closes)


def planted_frame(*, drift_bps: float, seed: int, sessions: int = 20,
                  sigma_bps: float = 7.0) -> pd.DataFrame:
    """MCX-shaped bars whose post-breakout path drifts in the breakout direction."""
    rng = np.random.default_rng(seed)
    idx, rows = [], []
    prev = LEVEL
    for day in _session_starts(sessions):
        idx.extend(day + pd.Timedelta(minutes=5 * b) for b in range(BARS_PER_SESSION))

        px = [prev]
        for _ in range(RANGE_BARS):
            px.append(px[-1] * (1.0 + sigma_bps / 1e4 * rng.standard_normal()))
        direction = 1.0 if px[-1] >= px[0] else -1.0

        for _ in range(BARS_PER_SESSION - RANGE_BARS):
            step = direction * drift_bps / 1e4 + sigma_bps / 1e4 * rng.standard_normal()
            px.append(px[-1] * (1.0 + step))

        px = np.asarray(px)
        o, h, l, c = _bars(px[:-1], px[1:], rng)
        rows.extend({"open": float(o[i]), "high": float(h[i]), "low": float(l[i]),
                     "close": float(c[i]), "volume": 1000.0}
                    for i in range(BARS_PER_SESSION))
        prev = float(px[-1])

    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx, tz=IST))


class _StubStore:
    """Serve one in-memory frame, so no file or network is involved."""

    def __init__(self, frames: dict[str, pd.DataFrame]):
        self.frames = frames

    def ohlcv(self, symbol, timeframe=None, source=None, **kwargs):
        return self.frames[str(symbol)]

    def bias_frame(self, symbol, source=None):
        return None


def _run(frame: pd.DataFrame) -> dict:
    cfg = load_config(market="mcx_commodities", style="intraday",
                      config_path=CONFIG_DIR / "presets" / "mcx_orb.yaml")
    # No logging.disable() here: it is process-global and would blind every later
    # caplog assertion in the suite. The strategy's "ignoring unknown params"
    # warning is captured per-test by pytest and never shown on a pass.
    st = run_study(cfg.merge({"data.source": "csv"}), symbols=[SYMBOL],
                   store=_StubStore({SYMBOL: frame}), with_benchmark=False, n_trials=1)
    m = st.portfolio_metrics or {}
    trades = pd.concat([s.trades for s in st.symbols if not s.trades.empty])
    stop_pct = float(((trades["entry_price"] - trades["stop"]).abs()
                      / trades["entry_price"]).mean())
    return {
        "n": int(m.get("n_trades") or 0),
        "avg_r": float(m.get("avg_r")),
        "pf": float(m.get("profit_factor")),
        "ret_pct": float(m.get("total_return_pct")),
        "bars_held": float(m.get("avg_bars_held")),
        "stop_pct": stop_pct,
        "win_rate": float(m.get("win_rate")),
    }


@pytest.fixture(scope="module")
def arms() -> dict[tuple[int, float], dict]:
    """seed -> drift -> metrics, built once for the module."""
    return {(seed, drift): _run(planted_frame(drift_bps=drift, seed=seed))
            for seed in SEEDS for drift in DRIFTS}


def test_the_unplanted_arm_loses_to_costs(arms):
    """The control: no drift means no edge, and costs make it negative.

    Without this arm the planted result could be an artefact of the generator
    rather than of the drift.
    """
    for seed in SEEDS:
        m = arms[(seed, 0.0)]
        assert m["n"] >= 8, (seed, m)
        # The claim is about a book, not about every seed's average R. A seed can
        # hold one 1.5R target and thirteen stopped trades: avg_r is then pulled
        # up by an outlier (≈ +0.18R in seed 11) while the book still loses. The
        # money after costs is what "no edge" has to mean - and tests 2 and 3
        # already pin avg_r's sign once a drift is planted.
        assert m["ret_pct"] < 0.0, f"zero drift must not pay: seed {seed} {m}"
        assert m["pf"] < 1.0, f"seed {seed}: profit factor {m['pf']:.2f}"


def test_a_planted_edge_is_recovered_with_the_right_sign(arms):
    """The power claim: the same pipeline that reports ~0 on the fixture finds
    a known edge when one is planted, and reports it as a profit."""
    for seed in SEEDS:
        m = arms[(seed, 2.0)]
        assert m["n"] >= 8, (seed, m)
        assert m["avg_r"] > 0.30, f"seed {seed}: recovered only {m['avg_r']:.3f}R"
        assert m["pf"] > 1.5, f"seed {seed}: profit factor {m['pf']:.2f}"
        assert m["ret_pct"] > 1.0, f"seed {seed}: return {m['ret_pct']:.2f}%"
        assert m["win_rate"] > 0.5, f"seed {seed}: win rate {m['win_rate']:.0%}"


def test_recovery_is_monotone_in_the_planted_drift(arms):
    """Same noise, three drift levels: the only thing that changes is the edge.

    This is what makes the result causal rather than lucky - a seed that loses
    money without drift must earn more with 1 bp and more again with 2 bp.
    """
    for seed in SEEDS:
        quiet = arms[(seed, 0.0)]["avg_r"]
        half = arms[(seed, 1.0)]["avg_r"]
        full = arms[(seed, 2.0)]["avg_r"]
        assert quiet < half < full, (
            f"seed {seed}: drift did not raise per-trade return "
            f"({quiet:.3f} -> {half:.3f} -> {full:.3f})")


def test_the_recovered_edge_matches_the_planted_arithmetic(arms):
    """Not just positive - the right size.

    A trade held for B bars through a drift of d per bar captures d*B of price,
    i.e. d*B/stop of risk. Measured R must land inside a band around that: a
    fraction of it (the stop truncates losers, the target caps winners) but not
    more than it, which would be a lookahead leak.
    """
    ratios = []
    for seed in SEEDS:
        m = arms[(seed, 2.0)]
        planted_r = (2.0 / 1e4) * m["bars_held"] / m["stop_pct"]
        assert planted_r > 0.5, f"seed {seed}: the plant was too small to test: {planted_r:.2f}R"
        ratios.append(m["avg_r"] / planted_r)

    mean_ratio = float(np.mean(ratios))
    assert 0.30 <= mean_ratio <= 1.30, (
        f"recovered {mean_ratio:.0%} of the planted edge; outside 30-130% means the "
        f"pipeline is either missing the edge or inventing one (per-seed "
        f"{[round(r, 2) for r in ratios]})")


def test_the_generator_actually_plants_the_drift_it_claims():
    """Guard the guard: if the generator stopped drifting, every test above
    would compare three identical worlds and still pass the monotone check."""
    up = planted_frame(drift_bps=2.0, seed=11, sessions=3)
    flat = planted_frame(drift_bps=0.0, seed=11, sessions=3)
    up_close = up["close"].to_numpy().reshape(3, BARS_PER_SESSION)
    flat_close = flat["close"].to_numpy().reshape(3, BARS_PER_SESSION)

    def net_move(block: np.ndarray) -> float:
        # signed by the session's own breakout direction
        direction = np.sign(block[:, RANGE_BARS - 1] - block[:, 0])
        return float(np.mean(direction * (block[:, -1] / block[:, RANGE_BARS] - 1.0)))

    planted = net_move(up_close)
    unplanted = net_move(flat_close)
    assert planted > 0.01, f"planted sessions barely moved: {planted:.4f}"
    assert planted > 3 * abs(unplanted), (planted, unplanted)
