"""Walk-forward validation for the synthetic option-buying sweep.

S6 deep-check: the option study used to score every hypothesis
(``default_option_sweep`` / ``premium_exit_grid`` cells) on the full in-sample
sample via ``run_option_study``'s in-sample ``full_report``. Nothing ever ran the
out-of-sample windows against those configs, so no option ROI number was ever
trusted. The wiring added here lets ``run_walk_forward`` search an explicit set of
``OptionSimConfig`` per window and score the winner out-of-sample, stitching the
OOS curve exactly like the spot-strategy path does.
"""
from __future__ import annotations

import pandas as pd
import pytest

from tvlab.backtest.options_sim import OptionSimConfig
from tvlab.backtest.walkforward import run_option_walk_forward, run_walk_forward
from tvlab.config import AppConfig, load_config
from tvlab.data.synthetic import basket


def _cfg() -> AppConfig:
    return (
        load_config(market="crypto", style="swing")
        .merge({
            "walk_forward.n_splits": 2,
            "walk_forward.max_trials": 4,
            "walk_forward.objective": "expectancy",
            "walk_forward.min_train_bars": 100,
            "walk_forward.min_test_bars": 40,
        })
    )


def _btc_df() -> pd.DataFrame:
    return basket(["BTC/USDT"], n_bars=1600, timeframe="4h")["BTC/USDT"]


def _configs() -> list[OptionSimConfig]:
    return [
        OptionSimConfig("atm_7dte", target_delta=0.50, dte_days=7.0, max_hold_bars=12),
        OptionSimConfig("itm65_7dte", target_delta=0.65, dte_days=7.0, max_hold_bars=12),
    ]


def test_option_walk_forward_fits_and_scores_out_of_sample():
    res = run_walk_forward(
        _cfg(), "BTC/USDT", _btc_df(), bias=None, strategy_name="ema_pullback",
        option_configs=_configs(),
    )
    assert res.n_windows > 0, "option walk-forward produced no out-of-sample windows"
    assert len(res.windows) == res.n_windows
    assert res.oos_equity is not None and len(res.oos_equity) > 0
    assert res.oos_metrics is not None
    assert "total_return_pct" in res.oos_metrics


def test_option_walk_forward_charges_the_option_trial_count():
    res = run_walk_forward(
        _cfg(), "BTC/USDT", _btc_df(), bias=None, strategy_name="ema_pullback",
        option_configs=_configs(),
    )
    # one option trial-set per window -> trial count scales with windows, not configs
    assert res.total_trials == len(_configs()) * res.n_windows


def test_option_walk_forward_records_option_params_as_best():
    res = run_walk_forward(
        _cfg(), "BTC/USDT", _btc_df(), bias=None, strategy_name="ema_pullback",
        option_configs=_configs(),
    )
    for w in res.windows:
        bp = w.best_params or {}
        assert "name" in bp, "option-mode windows must record the fitted option config"
        assert bp.get("name") in {"atm_7dte", "itm65_7dte"}
        assert (w.test_metrics.get("n_trades") or 0) >= 0


def test_run_option_walk_forward_defaults_to_the_option_sweep():
    res = run_option_walk_forward(
        _cfg(), "BTC/USDT", _btc_df(), bias=None,
        configs=_configs(), max_trials=2,
    )
    assert res.strategy == _cfg().strategy.name
    assert res.n_windows > 0
    assert len(res.windows) == res.n_windows


def test_option_walk_forward_is_not_run_when_no_config_trades():
    """A dataset where nothing trades anywhere: honest failure, not a fake curve."""
    empty = _btc_df().iloc[:120].copy()  # far too few bars for any window to be scoreable
    with pytest.raises((RuntimeError, ValueError)):
        run_walk_forward(
            _cfg(), "BTC/USDT", empty, bias=None, strategy_name="ema_pullback",
            option_configs=_configs(),
        )


def test_cli_options_walk_forward_and_config_name(monkeypatch, tmp_path):
    from click.testing import CliRunner
    import tvlab.backtest.walkforward as wf_mod
    from tvlab.cli import cli

    captured = {}

    def _fake_wf_study(cfg, symbols=None, source=None, configs=None, store=None,
                       lot_map=None, include_delivery=False):
        captured["symbols"] = symbols
        captured["configs"] = [c.name for c in (configs or [])]
        return pd.DataFrame([{
            "config": configs[0].name if configs else "none",
            "delta": 0.65,
            "dte": 7.0,
            "hold_bars": "EOD",
            "iv_markup": 1.05,
            "return_pct": 2.98,
            "cagr_pct": 18.0,
            "sharpe": 1.4,
            "dsr": 0.923,
            "profit_factor": 1.62,
            "max_dd_pct": 1.20,
            "trades": 130,
            "win_rate": 0.5,
            "avg_r": 0.23,
            "fees": 1200.0,
            "symbols": 1,
            "windows": 5,
        }])

    monkeypatch.setattr(wf_mod, "run_option_walk_forward_study", _fake_wf_study)
    out_csv = tmp_path / "wf.csv"
    runner = CliRunner()
    res = runner.invoke(cli, [
        "options", "--market", "indian_equities", "--style", "intraday",
        "--symbols", "RELIANCE.NS", "--walk-forward",
        "--config-name", "itm65_rv_pctile_eod", "--out", str(out_csv),
    ])
    assert res.exit_code == 0, res.output
    assert captured["symbols"] == ["RELIANCE.NS"]
    assert captured["configs"] == ["itm65_rv_pctile_eod"]
    assert "walk-forward OOS" in res.output
    assert out_csv.exists()
    written = pd.read_csv(out_csv)
    assert list(written["config"]) == ["itm65_rv_pctile_eod"]

    bad = runner.invoke(cli, [
        "options", "--market", "indian_equities", "--style", "intraday",
        "--walk-forward", "--config-name", "does_not_exist",
    ])
    assert bad.exit_code != 0
    assert "no option config named" in bad.output


def test_run_option_walk_forward_study_pools_fixed_configs():
    from tvlab.backtest.walkforward import run_option_walk_forward_study

    class _StubStore:
        def __init__(self, frames):
            self._frames = frames

        def ohlcv(self, sym, tf, source=None):
            return self._frames[sym]

        def bias_frame(self, sym, source=None):
            return None

    frames = basket(["BTC/USDT", "ETH/USDT"], n_bars=1600, timeframe="4h")
    cfg = _cfg().merge({"strategy.name": "ema_pullback"})
    df = run_option_walk_forward_study(
        cfg, symbols=["BTC/USDT", "ETH/USDT"], configs=_configs(), store=_StubStore(frames),
    )
    assert list(df["config"]) == ["atm_7dte", "itm65_7dte"]
    assert set(["return_pct", "dsr", "profit_factor", "max_dd_pct", "trades", "symbols", "windows"]).issubset(df.columns)
    assert (df["symbols"] == 2).all()
    assert (df["windows"] > 0).all()
