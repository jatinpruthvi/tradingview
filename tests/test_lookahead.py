"""The single most important test file in the project.

A strategy with lookahead bias produces beautiful backtests and losing accounts.
These tests fail loudly if any calculation in the trading path uses future bars.
"""
import numpy as np
import pandas as pd
import pytest

from tvlab.data.base import resample
from tvlab.data.synthetic import basket
from tvlab.indicators.smc import smc_features
from tvlab.strategy import available, get
from tvlab.strategy.base import Strategy, blank_signals
from tvlab.validation import lookahead as LA


@pytest.fixture(scope="module")
def df():
    return basket(["BTC/USDT"], n_bars=900, timeframe="4h")["BTC/USDT"]


@pytest.fixture(scope="module")
def bias(df):
    # native daily bars - exactly what DataStore.bias_frame returns in production
    return resample(df, "1d")


CUTS = (400, 550, 700)


def test_smc_has_no_lookahead(df):
    r = LA.check_smc(df, cuts=CUTS, swing_length=12)
    assert r.ok, f"SMC leak: {r.leaks}"
    assert r.columns_checked >= 20


def test_technicals_have_no_lookahead(df):
    r = LA.check_technicals(df, cuts=CUTS)
    assert r.ok, f"technical indicator leak: {r.leaks}"


@pytest.mark.parametrize("name", available())
def test_every_registered_strategy_is_causal(df, bias, name):
    strat = get(name)({})
    r = LA.check_strategy(strat, df, bias, cuts=CUTS)
    assert r.ok, f"{name} leaks future information: {r.leaks}"


def test_naive_swing_detection_would_leak(df):
    """Proves the test can actually detect a leak.

    Publishing a fractal pivot at the pivot bar (the reference convention) is
    non-causal, and this test must catch it - otherwise the suite is theatre.
    """
    def leaky(d):
        s = smc_features(d, swing_length=12)
        # shift confirmed pivots BACK to the pivot bar, i.e. undo the lag
        out = s.copy()
        out["swing_high"] = np.roll(s["swing_high"].to_numpy(), -12)
        out["swing_low"] = np.roll(s["swing_low"].to_numpy(), -12)
        return out

    r = LA.check_function(leaky, df, target="deliberately_leaky", cuts=CUTS,
                          columns=["swing_high", "swing_low"])
    assert not r.ok, "the lookahead detector failed to catch a known leak"
    assert r.n_leaks > 0


def test_full_sample_normalisation_would_leak(df):
    """Second positive control: normalising by the full-sample max is a classic
    silent leak (it uses the future to scale the past).

    Note ``bfill`` is NOT a valid control here - the synthetic close series has
    no NaN, so backward-filling changes nothing and the test would pass for the
    wrong reason.
    """
    r = LA.check_function(lambda d: (d[["close"]] / d["close"].max()).rename(columns={"close": "norm"}),
                          df, target="fullsample_norm_control", cuts=CUTS, columns=["norm"])
    assert not r.ok, "detector missed full-sample normalisation"


def test_centred_rolling_window_would_leak(df):
    """Third positive control: a centred rolling mean peeks forward."""
    r = LA.check_function(
        lambda d: d["close"].rolling(20, center=True, min_periods=1).mean().to_frame("cma"),
        df, target="centred_ma_control", cuts=CUTS, columns=["cma"])
    assert not r.ok, "detector missed a centred rolling window"


def test_bias_frame_alignment_is_causal(df, bias):
    a = LA.check_alignment(df, bias)
    assert a["ok"], a
    assert a["exec_rows"] == len(df)


def test_bias_alignment_detector_catches_an_unshifted_leak(df):
    """Positive control: the alignment audit must fail on the classic leak.

    Forward-filling the in-progress daily bar onto the 4h index (without the
    one-bar shift) hands every intraday bar the day's not-yet-formed close. A
    detector that cannot see that is theatre, so this asserts it can.
    """
    from tvlab.data.base import detect_timeframe, timeframe_seconds

    native = resample(df, "1d")
    period = pd.Timedelta(seconds=timeframe_seconds(detect_timeframe(native)))
    leaky = (native["close"].reindex(df.index.union(native.index))
             .ffill().reindex(df.index))
    leaks = LA._alignment_violations(native["close"], leaky, df.index, period)
    assert leaks, "detector missed an unshifted (in-progress) bias alignment"


def test_bias_prefix_contains_only_completed_bars_plus_a_carrier(df):
    """Completed bars stay; the still-forming bar is kept as a NaN carrier.

    The carrier exists only so ``align_indicator``'s row-shift can publish the
    last completed bar at its close timestamp - its prices must never be
    visible, or the cut would still contain the in-progress bar.
    """
    from tvlab.data.base import detect_timeframe, timeframe_seconds

    native = resample(df, "1d")
    cut_ts = df.index[399]
    period = pd.Timedelta(seconds=timeframe_seconds(detect_timeframe(native)))
    prefix = LA._bias_prefix_completed_by(native, cut_ts)
    complete = prefix.index + period <= cut_ts
    assert complete[:-1].all()
    assert not complete[-1], "expected an in-progress carrier row last"
    assert prefix.iloc[-1].isna().all(), "the carrier row leaked future prices"
    assert len(prefix) < len(native)


def test_strategy_check_hands_the_strategy_native_bias(df):
    """The audit must pass native HTF rows, not a frame reindexed onto exec bars.

    Reindexing a daily frame onto a 4h index keeps one row in six and leaves NaNs
    between - a shape production never produces - so the old check tested a
    trend filter computed on a series the strategy will never see.
    """
    from tvlab.data.base import detect_timeframe, timeframe_seconds

    native = resample(df, "1d")
    cut = 450
    seen = []

    class Recorder(Strategy):
        name = "recorder"

        def signals(self, d, bias=None):
            if bias is not None:
                seen.append(bias)
            return blank_signals(d)

    out = LA.check_strategy(Recorder({}), df, native, cuts=(cut,))
    assert out.ok
    assert len(seen) >= 2, "the strategy never received a bias frame"
    full_bias, prefix_bias = seen[0], seen[1]
    assert prefix_bias.index.isin(native.index).all(), "bias was reindexed onto the execution index"
    period = pd.Timedelta(seconds=timeframe_seconds(detect_timeframe(native)))
    complete = prefix_bias.index + period <= df.index[cut - 1]
    assert complete[:-1].all()
    assert prefix_bias.iloc[-1].isna().all(), "the carrier row leaked future prices"
    assert len(prefix_bias) < len(full_bias)
    assert "native" in out.detail


def test_strategy_check_catches_an_unshifted_bias_alignment(df):
    """Positive control: the classic multi-timeframe leak must be flagged.

    Forward-filling the in-progress daily close onto the 4h index hands every
    intraday bar the day's not-yet-formed close. With the prefix's carrier row
    NaN, the unshifted path can only see the previous day there, so prefix and
    full run disagree and the audit fails - as it must.
    """
    class Unshifted(Strategy):
        name = "unshifted_bias"

        def signals(self, d, bias=None):
            out = blank_signals(d)
            if bias is not None and len(bias):
                aligned = (bias["close"].reindex(d.index.union(bias.index))
                           .ffill().reindex(d.index))
                out["signal"] = np.sign(aligned.diff().fillna(0.0)).to_numpy()
            return out

    out = LA.check_strategy(Unshifted({}), df, resample(df, "1d"))
    assert not out.ok, "audit missed an unshifted multi-timeframe alignment"


def test_strategy_check_catches_reading_the_newest_bias_bar(df):
    """Positive control: using the last bias row for every row leaks.

    The full run gets the production frame, so its last row is real; a prefix
    ends on a NaN carrier, so the values disagree and the audit fails.
    """
    class Peek(Strategy):
        name = "peek_bias"

        def signals(self, d, bias=None):
            out = blank_signals(d)
            if bias is not None and len(bias):
                out["signal"] = float(bias["close"].iloc[-1])
            return out

    out = LA.check_strategy(Peek({}), df, resample(df, "1d"))
    assert not out.ok, "audit missed a strategy reading the newest bias bar"


def test_flat_strategy_audit_is_reported_as_vacuous(df):
    """A green tick from a strategy that never trades is misleading, so it is named."""
    class Flat(Strategy):
        name = "flat"

        def signals(self, d, bias=None):
            return blank_signals(d)

    out = LA.check_strategy(Flat({}), df)
    assert out.ok
    assert "nothing to check" in out.detail


def test_active_strategy_audit_is_not_reported_as_vacuous(df):
    class Momentum(Strategy):
        name = "momentum"

        def signals(self, d, bias=None):
            out = blank_signals(d)
            out["signal"] = np.sign(d["close"].diff().fillna(0.0)).to_numpy()
            return out

    out = LA.check_strategy(Momentum({}), df)
    assert out.ok
    assert "nothing to check" not in out.detail


def test_strategy_using_the_real_trend_filter_is_causal(df):
    """The truncation itself must not manufacture a false leak at the cut.

    A prefix ends on a bar whose completed-day state is only just visible; if
    the bias were sliced on ``index <= cut`` instead, or reindexed, the prefix
    would disagree with the full run here.
    """
    from tvlab.strategy.base import trend_filter

    class Trend(Strategy):
        name = "trend_only"

        def signals(self, d, bias=None):
            out = blank_signals(d)
            out["signal"] = trend_filter(d, bias, 20, 14, 0.0, mode="ema_slope",
                                         slope_lookback=3).to_numpy()
            return out

    out = LA.check_strategy(Trend({}), df, resample(df, "1d"))
    assert out.ok, out.leaks
    assert "nothing to check" not in out.detail
