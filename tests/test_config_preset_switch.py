"""Pins the config-layer fix that lets a preset switch strategy at all.

A preset inherits ``style: intraday`` (``smc_trend`` + eleven parameters) and
names its own strategy. ``load_config`` deep-merges the layers, so without the
fix the preset ran its own rule with the *style's* payload merged underneath -
visible here as ``entry: 1m`` surviving a ``bias: null`` preset, which is why
the BTST preset produced zero trades from the CLI while working in-process.
"""
import logging

import pytest
import yaml

from tvlab.config import CONFIG_DIR, load_config
from tvlab.pipeline import build_strategy

ONLY_FOR_STYLE = {"swing_length", "atr_stop_mult", "require_fvg",
                  "liquidity_sweep_lookback", "entry_mode"}
BTST_PRESETS = ["indian_btst_delivery.yaml", "indian_btst_futures.yaml"]


@pytest.mark.parametrize("preset", BTST_PRESETS)
def test_a_preset_that_switches_strategy_gets_only_its_own_params(preset, caplog):
    path = CONFIG_DIR / "presets" / preset
    expected = yaml.safe_load(path.read_text())["strategy"]
    with caplog.at_level(logging.WARNING):
        cfg = load_config(market="indian_equities", style="intraday",
                          config_path=path)
        strat = build_strategy(cfg)
    assert cfg.strategy.name == expected["name"]
    assert cfg.strategy.params_for == expected["name"]
    assert set(strat.params) == set(expected["params"])
    unknown = [r for r in caplog.records if "unknown params" in r.getMessage()]
    assert not unknown, "the style's parameters leaked into the preset"


@pytest.mark.parametrize("preset", BTST_PRESETS)
def test_the_preset_also_replaces_the_style_timeframe(preset):
    """The leak that mattered: ``entry: 1m`` is not on disk in the preset."""
    cfg = load_config(market="indian_equities", style="intraday",
                      config_path=CONFIG_DIR / "presets" / preset)
    assert cfg.timeframe.bias is None, "preset says bias: null, style says 1h"
    assert cfg.strategy.params.get("signal_tod") == "15:15"


def test_a_preset_still_inherits_the_style_where_it_does_not_switch():
    """ORB presets keep the style's non-conflicting defaults - the fix is narrow."""
    cfg = load_config(market="indian_equities", style="intraday",
                      config_path=CONFIG_DIR / "presets" / "indian_orb_mis.yaml")
    strat = build_strategy(cfg)
    assert cfg.strategy.name == "orb"
    # explicit in the preset
    assert strat.params["range_bars"] == 3
    assert strat.params["max_entry_tod"] == "11:30"
    # supplied by the style and compatible with orb: still there
    assert strat.params["bias_mode"] == "ema_slope"
    # supplied by the style but not an orb parameter: dropped, not carried
    assert not (ONLY_FOR_STYLE & set(strat.params))


def test_a_preset_with_a_reduced_map_still_gets_the_strategy_defaults():
    """mcx_orb names six keys; the other twenty-one come from the strategy."""
    cfg = load_config(market="mcx_commodities", style="intraday",
                      config_path=CONFIG_DIR / "presets" / "mcx_orb.yaml")
    strat = build_strategy(cfg)
    assert strat.name == "orb"
    assert strat.params["range_bars"] == 3
    assert strat.params["exit_tod"] == "23:25"
    # orb's own defaults, not smc_trend's leftovers
    assert strat.params["bias_mode"] == "ema_slope"
    assert "swing_length" not in strat.params


def test_a_style_layer_is_untouched():
    cfg = load_config(market="indian_equities", style="intraday")
    assert cfg.strategy.name == "smc_trend"
    assert cfg.strategy.params_for == "smc_trend"
    assert "entry_mode" in cfg.strategy.params
